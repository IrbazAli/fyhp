"""
server.py
=============================================================================
Aasaan Khata - Production Flask Server (Qwen2.5-VL-7B Offline Backend)
=============================================================================
Connects the dark-mode web frontend directly to the local 4-bit Qwen2.5-VL-7B
model running on NVIDIA RTX 3080.
Outputs dynamic tabular data with Urdu headings and original data languages.
"""

import torch_patch
import os
import sys
import json
import re
import uuid
import hashlib
import contextlib
from typing import Optional, Tuple
from datetime import datetime, timezone
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)
from qwen_vl_utils import process_vision_info

from math_engine import validate_ledger_table, clean_numeric_string, solve_block_with_beams, is_hallucinated_number_str
from ledger_page_preprocessor import (
    deskew_ledger_image,
    mask_margin_scratchpad,
    stitch_synthetic_header_if_missing,
    split_tall_ledger_image,
    extract_full_row_crop_for_row,
    extract_folio_crop_for_row,
    compute_active_row_bands,
    detect_vertical_columns,
    load_canonical_rgb,
    detect_horizontal_rulings,
)
from qwen_row_pipeline.engine import get_shared_vlm, GPU_GENERATION_LOCK, parse_json_from_model_output
from qwen_row_pipeline.routes import pipeline_bp

app = Flask(__name__, static_folder='frontend', static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max upload
app.register_blueprint(pipeline_bp)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "qwen2.5-vl-7b")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
UPLOADS_DIR = os.path.join(BASE_DIR, "temp_uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Global model state
vlm_model = None
vlm_processor = None


@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response


@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": str(getattr(e, 'description', e))}), 400


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Resource not found (404)"}), 404


@app.errorhandler(413)
def request_entity_too_large(e):
    return jsonify({"error": "File size exceeds 50MB limit"}), 413


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error occurred during processing"}), 500


def get_vlm():
    """
    Lazy loader for Qwen2.5-VL-7B 4-bit model via shared engine.
    If a dedicated ./ledger_page_adapter exists, loads it alongside ./combined_adapter
    as a named PEFT adapter ('ledger_page') for clean task separation.
    """
    m, p, _ = get_shared_vlm(MODEL_PATH)
    page_adapter_dir = os.path.join(BASE_DIR, "ledger_page_adapter")
    if (
        hasattr(m, "load_adapter")
        and hasattr(m, "peft_config")
        and "ledger_page" not in m.peft_config
        and os.path.exists(os.path.join(page_adapter_dir, "adapter_model.safetensors"))
    ):
        try:
            m.load_adapter(page_adapter_dir, adapter_name="ledger_page")
            print(f"[QwenEngine] Loaded dedicated Full-Page Ledger adapter from {page_adapter_dir}.")
        except Exception as e:
            print(f"[QwenEngine] Warning: Could not load ledger_page_adapter: {e}")
    return m, p



STANDARD_COLUMNS = [
    "تاریخ (Date)",
    "تفصیل آمدن (Description / Particulars)",
    "صفحہ (Folio)",
    "رقم روپیہ (Amount Rs)"
]


def _build_ledger_prompt(context_date: str = "", reflexion_hint: str = "", use_think: bool = False) -> str:
    """Builds a concise, Amount-anchored Urdu ledger extraction prompt without real data anchors."""
    date_ctx = (
        f"\nCONTEXT FROM TOP HALF: Last active date above was '{context_date}'. "
        "Inherit it if opening rows have no new date.\n"
        if context_date else ""
    )
    reflex_ctx = (
        f"\nCRITICAL RE-EXAMINATION (Pass-1 Audit Mismatch):\n{reflexion_hint}\n"
        "Re-read the entire image carefully from top to bottom. Anchor strictly on the leftmost 'رقم روپیہ' column, "
        "verify row-by-row additions and subtractions, and completely ignore right-margin scratchpad calculations.\n"
        if reflexion_hint else ""
    )
    think_ctx = (
        "\nFirst write a brief <think>...</think> spatial & arithmetic verification block checking column walls (L->R: Amount | Folio | Description | Date), "
        "ignoring any right-margin scratchpad blocks, and verifying subtotal additions and balance subtractions. Then output valid JSON.\n"
        if use_think else
        "\nOutput valid JSON only without markdown explanation."
    )
    return (
        "Transcribe EVERY ruled row that has an amount under the leftmost 'رقم روپیہ' (Amount) column into valid JSON, "
        "one horizontal line at a time from top to bottom (including total/خرچ/کیش rows below horizontal lines).\n"
        f"{date_ctx}{reflex_ctx}\n"
        "RULES:\n"
        "1. Anchor every object on its leftmost 'رقم روپیہ' (Amount) first, then align 'صفحہ', 'تفصیل آمدن', and 'تاریخ' on that exact same ruled line.\n"
        "2. LONG CLOSING DASH (— / -): A long horizontal dash at the end of any cell marks the end of that entry — ignore it (never read it as a digit, dot, or minus sign).\n"
        "3. STRICT URDU & DITTO MARKS (//): Transcribe 'تفصیل آمدن' strictly in original handwritten Urdu Nastaliq (never translate to English). Whenever faint double-slash '//' or quote ',,' ditto marks appear under a name, MUST output \"//\" (never output \"\" if ditto marks are visible). Output \"\" ONLY on truly blank total/summary rows.\n"
        "4. FOLIO ('صفحہ'): Narrow middle column strictly inside the two vertical red borders (page number, 'Nil', or \"\"). Never pick numbers written inside 'تفصیل آمدن' (right of the Folio border) or rupees from 'رقم روپیہ'.\n"
        "5. IGNORE MARGIN SCRATCHPAD: Rough vertical calculations inside the right 'تاریخ' margin are NOT table rows.\n\n"
        "Output format with this exact key order:\n"
        "{\n"
        "  \"entries\": [\n"
        "    {\n"
        "      \"رقم روپیہ (Amount Rs)\": \"<digits_on_this_line>\",\n"
        "      \"صفحہ (Folio)\": \"<folio_or_Nil_or_empty>\",\n"
        "      \"تفصیل آمدن (Description / Particulars)\": \"<urdu_text_or_ditto_//_or_empty>\",\n"
        "      \"تاریخ (Date)\": \"<date_or_ditto_//_or_empty>\"\n"
        "    }\n"
        "  ]\n"
        "}\n"
        f"{think_ctx}"
    )


def _trim_cyclic_entry_loops(entries: list) -> list:
    """Truncates verbatim repeating entry cycles (length 2..10) emitted by long-page decoding."""
    n = len(entries)
    if n < 6:
        return entries
    sigs = [json.dumps(e, ensure_ascii=False, sort_keys=True) for e in entries]
    for period in range(2, min(11, n // 2 + 1)):
        for start in range(0, n - 2 * period + 1):
            if sigs[start:start + period] == sigs[start + period:start + 2 * period]:
                return entries[:start + period]
    return entries


def _parse_ledger_json(raw_output: str) -> dict:
    """
    Parses JSON from VLM output supporting optional <think>...</think> CoT traces,
    object {"entries": [...]} and top-level array [...], with loop trimming.
    """
    thinking_trace = ""
    json_payload = raw_output
    m_think = re.search(r'<think>([\s\S]*?)</think>', raw_output)
    if m_think:
        thinking_trace = m_think.group(1).strip()
        json_payload = raw_output[m_think.end():].strip()
    elif "<think>" in raw_output and "{" in raw_output:
        # Handle unclosed <think> followed by JSON
        first_brace = raw_output.find("{")
        thinking_trace = raw_output[:first_brace].replace("<think>", "").strip()
        json_payload = raw_output[first_brace:].strip()

    parsed = parse_json_from_model_output(json_payload)
    if isinstance(parsed, list):
        entries = _trim_cyclic_entry_loops([e for e in parsed if isinstance(e, (dict, list))])
        out = {"detected_fields": STANDARD_COLUMNS, "entries": entries}
        if thinking_trace:
            out["thinking_trace"] = thinking_trace
        return out
    if isinstance(parsed, dict):
        if "entries" in parsed and isinstance(parsed["entries"], list):
            parsed["entries"] = _trim_cyclic_entry_loops(parsed["entries"])
            if thinking_trace:
                parsed["thinking_trace"] = thinking_trace
            return parsed
        if "rows" in parsed and isinstance(parsed["rows"], list):
            out = {"detected_fields": STANDARD_COLUMNS, "entries": _trim_cyclic_entry_loops(parsed["rows"])}
            if thinking_trace:
                out["thinking_trace"] = thinking_trace
            return out
    out = {"detected_fields": STANDARD_COLUMNS, "entries": []}
    if thinking_trace:
        out["thinking_trace"] = thinking_trace
    return out


def _disable_adapter_ctx(model):
    """Context manager to temporarily run Base Qwen without LoRA weights."""
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return contextlib.nullcontext()


@contextlib.contextmanager
def _use_adapter_ctx(model, adapter_name: str = "default"):
    """Temporarily switches PEFT adapter (e.g. 'ledger_page' vs 'default') and restores 'default'."""
    if not hasattr(model, "set_adapter") or not hasattr(model, "peft_config") or adapter_name not in model.peft_config:
        yield
        return
    prev_active = getattr(model, "active_adapter", "default")
    if isinstance(prev_active, list):
        prev_active = prev_active[0] if prev_active else "default"
    try:
        if prev_active != adapter_name:
            model.set_adapter(adapter_name)
        yield
    finally:
        if prev_active != adapter_name and prev_active in model.peft_config:
            model.set_adapter(prev_active)


_COLUMN_DISALLOWED_MASK_CACHE = {}


def _get_column_allowed_masks(tokenizer) -> dict:
    """Builds and caches per-column allowed token ID sets for LM-level constrained decoding."""
    cache_key = id(tokenizer)
    if cache_key in _COLUMN_DISALLOWED_MASK_CACHE:
        return _COLUMN_DISALLOWED_MASK_CACHE[cache_key]

    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
    total_vocab = max(vocab_size, len(tokenizer))
    masks = {
        "amount": torch.zeros(total_vocab, dtype=torch.bool),
        "folio": torch.zeros(total_vocab, dtype=torch.bool),
        "date": torch.zeros(total_vocab, dtype=torch.bool),
        "desc": torch.zeros(total_vocab, dtype=torch.bool),
        "close_str": torch.zeros(total_vocab, dtype=torch.bool),
    }

    delim_re = re.compile(r'^[\s,}\]]*$')
    amt_re = re.compile(r'^[0-9۰-۹٠-٩+,./=\-\s]*$')
    date_re = re.compile(r'^[0-9۰-۹٠-٩/\-.\s]*$')
    fol_re = re.compile(r'^(?:[0-9۰-۹٠-٩/\s]|Nil|NIL|nil|N/L|N/A|Ni|il|N)*$')
    desc_re = re.compile(r'^[\u0600-\u06FF0-9۰-۹٠-٩/\s\-+().،۔]*$')
    bs = chr(92)

    for tid in range(len(tokenizer)):
        s = tokenizer.decode([tid], skip_special_tokens=False)
        if not s or "<|" in s:
            continue
        if '"' in s:
            val_part, rest = s.split('"', 1)
            if not delim_re.match(rest):
                continue
        else:
            val_part = s
        if "\n" in val_part or "\r" in val_part or "{" in val_part or "}" in val_part or bs in val_part:
            continue
        if amt_re.match(val_part):
            masks["amount"][tid] = True
        if date_re.match(val_part):
            masks["date"][tid] = True
        if fol_re.match(val_part):
            masks["folio"][tid] = True
        if desc_re.match(val_part):
            masks["desc"][tid] = True

    # Ensure bare closing quote '"' is always unmasked in every column (and is the ONLY token in close_str)
    for q_tid in tokenizer.encode('"', add_special_tokens=False):
        for m in masks.values():
            m[q_tid] = True

    _COLUMN_DISALLOWED_MASK_CACHE[cache_key] = masks
    return masks


def _detect_active_json_field_and_val(gen_text: str) -> Tuple[str, str]:
    """
    Lightweight <think>-aware JSON string scanner:
    Returns ('', '') inside <think>...</think> reasoning so CoT stays unconstrained, else
    returns (field_key, partial_value_so_far) for the currently open JSON value string.
    """
    if "<think>" in gen_text:
        if "</think>" not in gen_text:
            return "", ""
        gen_text = gen_text.split("</think>", 1)[1]

    first_brace = gen_text.find("{")
    if first_brace == -1:
        return "", ""
    gen_text = gen_text[first_brace:]

    in_str = False
    escape = False
    expect_val = False
    last_key = ""
    buf = []

    for ch in gen_text:
        if escape:
            if in_str:
                buf.append(ch)
            escape = False
            continue
        if ch == "\\":
            escape = True
            if in_str:
                buf.append(ch)
            continue
        if ch == '"':
            if not in_str:
                in_str = True
                buf = []
            else:
                in_str = False
                token = "".join(buf)
                if expect_val:
                    expect_val = False
                else:
                    last_key = token
        elif in_str:
            buf.append(ch)
        else:
            if ch == ":":
                expect_val = True
            elif ch in (",", "{", "}", "[", "]"):
                expect_val = False

    if not in_str or not expect_val:
        return "", ""

    cur_val = "".join(buf)
    mapped = _map_key_to_standard(last_key)
    if mapped == "رقم روپیہ (Amount Rs)":
        return "amount", cur_val
    if mapped == "صفحہ (Folio)":
        return "folio", cur_val
    if mapped == "تاریخ (Date)":
        return "date", cur_val
    if mapped == "تفصیل آمدن (Description / Particulars)":
        return "desc", cur_val
    return "", ""


def _detect_active_json_field(gen_text: str) -> str:
    """Returns 'amount' | 'folio' | 'desc' | 'date' if inside that JSON value, else ''."""
    return _detect_active_json_field_and_val(gen_text)[0]


class LedgerColumnLogitsProcessor(LogitsProcessor):
    """
    LM-side token constraint (ViT untouched): restricts generated value tokens per
    JSON column and enforces per-cell length/word bounds so stutter loops close cleanly.
    """

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.cpu_masks = _get_column_allowed_masks(tokenizer)
        self.device_masks = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for b in range(input_ids.shape[0]):
            gen_ids = input_ids[b, self.prompt_len:]
            if gen_ids.numel() == 0:
                continue
            gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            field, cur_val = _detect_active_json_field_and_val(gen_text)
            if not field:
                continue

            # Emergency runaway-cell closure only if a single field exceeds generous char caps
            mask_name = field
            if field == "desc" and len(cur_val) >= 96:
                mask_name = "close_str"
            elif field == "amount" and len(cur_val) >= 24:
                mask_name = "close_str"
            elif field == "folio" and len(cur_val) >= 12:
                mask_name = "close_str"
            elif field == "date" and len(cur_val) >= 14:
                mask_name = "close_str"

            key = (mask_name, scores.device, scores.shape[-1])
            disallowed = self.device_masks.get(key)
            if disallowed is None:
                m = self.cpu_masks[mask_name]
                if m.numel() < scores.shape[-1]:
                    padded = torch.zeros(scores.shape[-1], dtype=torch.bool)
                    padded[:m.numel()] = m
                    m = padded
                elif m.numel() > scores.shape[-1]:
                    m = m[:scores.shape[-1]]
                disallowed = (~m).to(scores.device)
                self.device_masks[key] = disallowed
            scores[b] = scores[b].masked_fill(disallowed, float("-inf"))
        return scores


def _ledger_adapter_uses_think(model_dir: str) -> bool:
    """Returns True if trained ledger_page_adapter was built with <think> CoT traces."""
    cfg_path = os.path.join(model_dir, "ledger_cot_config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return bool(json.load(f).get("use_think"))
        except Exception:
            return False
    return False


def _run_single_page_vlm(
    image_path: str,
    context_date: str = "",
    use_base_model: bool = False,
    max_pixels: int = 1605632,
    reflexion_hint: str = "",
) -> dict:
    """Runs a deterministic Qwen2.5-VL pass on a deskewed/masked ledger page image."""
    model, processor = get_vlm()
    has_page_adapter = hasattr(model, "peft_config") and "ledger_page" in model.peft_config
    use_think = (not use_base_model) and has_page_adapter and _ledger_adapter_uses_think(
        os.path.join(BASE_DIR, "ledger_page_adapter")
    )
    prompt = _build_ledger_prompt(
        context_date=context_date,
        reflexion_hint=reflexion_hint,
        use_think=use_think,
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                    "max_pixels": max_pixels
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    if use_base_model:
        ctx = _disable_adapter_ctx(model)
    elif has_page_adapter:
        ctx = _use_adapter_ctx(model, "ledger_page")
    else:
        ctx = contextlib.nullcontext()

    prompt_len = inputs["input_ids"].shape[1]
    logits_processors = LogitsProcessorList([LedgerColumnLogitsProcessor(processor.tokenizer, prompt_len)])
    max_new = 2560 if use_think else 2048

    with GPU_GENERATION_LOCK:
        with ctx:
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    repetition_penalty=1.05,
                    logits_processor=logits_processors,
                )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    raw_output = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    parsed = _parse_ledger_json(raw_output)
    parsed["adapter_used"] = (
        "base" if use_base_model
        else ("ledger_page" if has_page_adapter else "combined_adapter")
    )
    return parsed


def _map_key_to_standard(k: str) -> str:
    k_lower = str(k).lower()
    if "تاریخ" in k or "date" in k_lower:
        return "تاریخ (Date)"
    if any(w in k for w in ("آمدن", "تفصیل", "تفاصیل", "تفاصيل", "توضیحات", "تخصیص")) or any(w in k_lower for w in ("desc", "particular", "name")):
        return "تفصیل آمدن (Description / Particulars)"
    if "صفحہ" in k or "صفحه" in k or "folio" in k_lower or "page" in k_lower:
        return "صفحہ (Folio)"
    if "رقم" in k or "amount" in k_lower or "price" in k_lower or "total" in k_lower:
        return "رقم روپیہ (Amount Rs)"
    return k


def _normalize_entry_dict(entry) -> dict:
    if isinstance(entry, dict):
        mapped = {}
        for k, v in entry.items():
            mapped[_map_key_to_standard(k)] = "" if v is None else str(v).strip()
        return {col: mapped.get(col, "") for col in STANDARD_COLUMNS}
    if isinstance(entry, list):
        vals = [("" if c is None else str(c).strip()) for c in entry]
        return {
            STANDARD_COLUMNS[i]: (vals[i] if i < len(vals) else "")
            for i in range(len(STANDARD_COLUMNS))
        }
    return {col: "" for col in STANDARD_COLUMNS}


def _merge_split_entries(p1_entries: list, p2_entries: list) -> list:
    """
    Merges Part 1 and Part 2 entries and deduplicates boundary overlap rows.
    Matches seam rows across the 2-row overlap by Amount (even if Part 1's bottom
    cut edge had a blank or misread Description) and merges into one complete row.
    """
    if not p1_entries:
        return list(p2_entries)
    if not p2_entries:
        return list(p1_entries)

    merged_p1 = [_normalize_entry_dict(e) for e in p1_entries]
    norm_p2 = [_normalize_entry_dict(e) for e in p2_entries]

    tail_start = max(0, len(merged_p1) - 3)
    used_tail_indices = set()
    drop_prefix = 0

    for idx in range(min(3, len(norm_p2))):
        e2 = norm_p2[idx]
        amt2 = clean_numeric_string(e2["رقم روپیہ (Amount Rs)"])
        if amt2 is None:
            if drop_prefix > 0:
                break
            continue

        matched_t_idx = None
        for t_idx in range(tail_start, len(merged_p1)):
            if t_idx in used_tail_indices:
                continue
            amt1 = clean_numeric_string(merged_p1[t_idx]["رقم روپیہ (Amount Rs)"])
            if amt1 is not None and amt1 == amt2:
                matched_t_idx = t_idx
                break

        if matched_t_idx is not None:
            used_tail_indices.add(matched_t_idx)
            e1 = merged_p1[matched_t_idx]
            # Prefer Part 2's Description when non-empty (Part 1's bottom edge is prone to clipping)
            if e2["تفصیل آمدن (Description / Particulars)"]:
                e1["تفصیل آمدن (Description / Particulars)"] = e2["تفصیل آمدن (Description / Particulars)"]
            if not e1["تاریخ (Date)"] and e2["تاریخ (Date)"]:
                e1["تاریخ (Date)"] = e2["تاریخ (Date)"]
            if not e1["صفحہ (Folio)"] and e2["صفحہ (Folio)"]:
                e1["صفحہ (Folio)"] = e2["صفحہ (Folio)"]
            drop_prefix = idx + 1
        elif drop_prefix > 0:
            break

    return merged_p1 + norm_p2[drop_prefix:]


def _resolve_and_format_rows(raw_entries: list) -> list:
    """
    Resolves literal '//' ditto marks deterministically from the row above and
    truncates 'تفصیل آمدن' to the first 2 words for clean sheet/table display.
    Raw JSON remains unmodified.
    """
    def first_two_words(text: str) -> str:
        words = str(text or "").strip().split()
        return " ".join(words[:2])

    def is_ditto_only(val: str) -> bool:
        s = val.strip()
        if not s:
            return False
        # Matches '//', '// //', "''", '""', '،،', or ditto tokens paired only with short reference dates like '17-2 // //'
        tokens = [t for t in s.split() if not re.fullmatch(r'\d{1,2}[-/\.]\d{1,2}(?:[-/\.]\d{2,4})?', t)]
        return bool(tokens) and all(re.fullmatch(r'(?:/+|[\'"،،,]+)', t) for t in tokens)

    def _strip_closing_dash(val: str) -> str:
        s = str(val or "").strip()
        if not s:
            return ""
        # Strip currency endings (/-, /=, single trailing /) and trailing closing dashes/dots while preserving // dittos
        s = re.sub(r'(?<!/)/\s*[-—_=]*$', '', s)
        s = re.sub(r'[\s\-—_=.,]+$', '', s)
        return s.strip()

    formatted_items = []
    prev_date = ""
    prev_desc = ""
    prev_folio = ""

    # Layer 2: Strict per-column deterministic sanitizers (raw_json stays unmodified)
    _num_trans = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

    def _to_ascii_digits(s: str) -> str:
        return str(s or "").translate(_num_trans)

    def _is_date_pattern(s: str) -> Optional[str]:
        s_ascii = _to_ascii_digits(s).strip()
        m = re.fullmatch(r'(\d{1,2})\s*[-/]\s*(\d{1,2})(?:\s*[-/]\s*(\d{2,4}))?', s_ascii)
        if not m:
            return None
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return re.sub(r'\s+', '', s_ascii)
        return None

    def _sanitize_amount_cell(raw_s: str) -> str:
        s = _to_ascii_digits(_strip_closing_dash(raw_s)).replace(",", "").strip()
        if not s or is_hallucinated_number_str(s):
            return ""
        # Date strings (e.g. 1/2/18 or 1-12) do not belong in Amount
        if _is_date_pattern(s) is not None and "+" not in s and "=" not in s:
            return ""
        # Accept pure numbers or arithmetic expressions (e.g., 50+50, 70+, 40+80=120)
        if re.fullmatch(r'\d+(?:\.\d+)?(?:\s*\+\s*\d+(?:\.\d+)?)*(?:\s*\+?|\s*=\s*\d+(?:\.\d+)?)?', s):
            return re.sub(r'\s+', '', s)
        return ""

    for entry in raw_entries:
        norm = _normalize_entry_dict(entry)
        date_val = _strip_closing_dash(norm["تاریخ (Date)"])
        desc_val = _strip_closing_dash(norm["تفصیل آمدن (Description / Particulars)"])
        folio_val = _strip_closing_dash(norm["صفحہ (Folio)"])
        amt_val = _strip_closing_dash(norm["رقم روپیہ (Amount Rs)"])
        repaired_bleed = False

        # Rescue Urdu text bleeding into Date column if Description is empty
        if date_val and re.search(r'[\u0600-\u06FF]', date_val):
            if not desc_val or is_ditto_only(desc_val):
                desc_val = date_val
                repaired_bleed = True
            date_val = ""

        # Strict Date sanitizer: only valid dates (e.g. 1/2/18, 1-2-12, 1-12, 1/12) or ditto '//'
        if is_ditto_only(date_val):
            date_val = prev_date if prev_date else ""
        elif date_val:
            date_cand = re.sub(r'(?://|،،)+\s*$', '', date_val).strip()
            valid_d = _is_date_pattern(date_cand)
            if valid_d:
                date_val = valid_d
                prev_date = valid_d
            else:
                date_val = ""

        # Repair Folio/Amount column swaps before strict Folio & Amount sanitization
        f_num = clean_numeric_string(folio_val) if folio_val else None
        a_num = clean_numeric_string(amt_val) if amt_val else None
        if f_num is not None and not amt_val and f_num >= 300:
            amt_val = folio_val
            folio_val = ""
        elif f_num is not None and f_num >= 1000 and a_num is not None and a_num <= 300:
            folio_val, amt_val = amt_val, folio_val

        # Strict Folio sanitizer: only 'Nil', '-', numeric page (< 1000), or ditto '//'
        folio_val, prev_folio = _sanitize_folio_value(folio_val, prev_folio)

        # Strict Name/Description sanitizer + Ditto Rules (first 2 words only)
        if is_ditto_only(desc_val) or re.match(r'^[\s"\']*(?://|،،|\'\'|""|,,)', desc_val):
            desc_val = prev_desc if prev_desc else ""
        elif re.search(r'(?://|،،)', desc_val):
            desc_val = _strip_closing_dash(re.sub(r'(?://|،،)+', ' ', desc_val))
            if desc_val and re.search(r'[\u0600-\u06FFa-zA-Z]', desc_val):
                prev_desc = desc_val
            elif prev_desc:
                desc_val = prev_desc
        elif re.fullmatch(r'\d{1,2}[-/\.]\d{1,2}(?:[-/\.]\d{2,4})?', desc_val.strip()) and prev_desc:
            desc_val = prev_desc
        elif desc_val and not re.search(r'[\u0600-\u06FFa-zA-Z]', desc_val):
            desc_val = ""
        elif desc_val and desc_val not in ("—", "-"):
            prev_desc = desc_val

        # Strict Amount sanitizer: pure numbers or arithmetic sums only
        amt_val = _sanitize_amount_cell(amt_val)

        # Skip completely empty phantom rows (no description and no amount)
        if not desc_val and not amt_val:
            continue

        row_list = [
            date_val,
            first_two_words(desc_val),
            folio_val,
            amt_val
        ]

        # Merge split-duplicate caused by Urdu-in-Date bleed or missing Folio split (e.g. آڈھت+2759 emitted twice)
        if formatted_items:
            prev_row, prev_bleed = formatted_items[-1]
            p_amt = clean_numeric_string(prev_row[3])
            c_amt = clean_numeric_string(row_list[3])
            same_desc = (prev_row[1] == row_list[1] and row_list[1] != "")
            same_amt = (p_amt is not None and c_amt is not None and p_amt == c_amt)
            no_date_conflict = (not prev_row[0] or not row_list[0] or prev_row[0] == row_list[0])
            complement_folio = (bool(prev_row[2]) != bool(row_list[2]))
            if same_desc and same_amt and no_date_conflict and (prev_bleed or repaired_bleed or complement_folio):
                if not prev_row[0] and row_list[0]:
                    prev_row[0] = row_list[0]
                if not prev_row[2] and row_list[2]:
                    prev_row[2] = row_list[2]
                formatted_items[-1] = (prev_row, False)
                continue

        formatted_items.append((row_list, repaired_bleed))

    table_rows = [r for r, _ in formatted_items]

    # Guard against trailing VLM repetition loops (e.g. a 3-8 row block repeating at the end of a half-page)
    for cycle_len in range(2, 9):
        if len(table_rows) >= cycle_len * 2:
            tail1 = [(r[1], r[3]) for r in table_rows[-cycle_len:]]
            tail2 = [(r[1], r[3]) for r in table_rows[-2 * cycle_len:-cycle_len]]
            if tail1 == tail2 and any(a for _, a in tail1):
                # Walk back to remove all repeated copies after the first occurrence
                while len(table_rows) >= cycle_len * 2:
                    t1 = [(r[1], r[3]) for r in table_rows[-cycle_len:]]
                    t2 = [(r[1], r[3]) for r in table_rows[-2 * cycle_len:-cycle_len]]
                    if t1 == t2:
                        table_rows = table_rows[:-cycle_len]
                    else:
                        break
                break
    return table_rows


def _validation_penalty_tuple(validation: dict) -> tuple:
    """Lower tuple is strictly better: prioritizes valid math, fewer flagged rows, and smaller residual diff."""
    if not validation:
        return (1, 999, 1e9, 0)
    flagged = validation.get("flagged_rows") or []
    row_results = validation.get("row_results") or []
    total_diff = 0.0
    valid_rows = 0
    for rr in row_results:
        if rr.get("is_valid"):
            valid_rows += 1
        exp_v = rr.get("expected_value")
        act_v = rr.get("actual_value")
        if isinstance(exp_v, (int, float)) and isinstance(act_v, (int, float)):
            total_diff += abs(float(exp_v) - float(act_v))
    return (
        0 if validation.get("is_valid") else 1,
        len(flagged),
        round(total_diff, 2),
        -valid_rows,
    )


def _sanitize_folio_value(raw_folio: str, prev_folio: str = "") -> Tuple[str, str]:
    """
    Shared strict Folio sanitizer ('Nil', 1-3 digit page, ditto '//', or '').
    Returns (cleaned_folio, updated_prev_folio).
    """
    _trans = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    s = re.sub(r'(?<!/)/\s*[-—_=]*$', '', str(raw_folio or "").strip())
    s = re.sub(r'[\s\-—_=.,]+$', '', s).strip()
    if not s or s.upper() in ("EMPTY", "NONE", "N/A", "NULL") or s in ("—", "-"):
        return "", prev_folio
    if re.fullmatch(r'(?:/+|[\'"،،,]+)', s):
        return (prev_folio if prev_folio else ""), prev_folio
    if re.search(r'(?:\bN/?[ILil2Aa]\b|\bnil\b|نل|N/ا)', s, re.IGNORECASE):
        return "Nil", "Nil"
    # Ignore trailing diagonal slash inside folio cell (e.g. '20/' -> '20', '40/' -> '40')
    s_ascii = s.translate(_trans).strip().rstrip("/\\").strip()
    if re.fullmatch(r'\d{1,3}', s_ascii):
        return s_ascii, s_ascii
    return "", prev_folio


def _reread_suspicious_folios(image_path: str, raw_entries: list, table_rows: list) -> dict:
    """
    Pillar 4b — Red-Walled Folio Strip Verification:
    On 4-column Roznamcha ledgers, crops ONLY [amount_right - 6 .. folio_right + 6] for rows where:
      (a) Folio came back blank on a named transaction row that visibly has pen ink in Folio, OR
      (b) Raw Description contains digits near the border (e.g. 'مونگ پھلی - 87' risking cross-border swap).
    """
    summary = {"checked_rows": [], "updated_rows": {}}
    if not raw_entries or not table_rows:
        return summary

    import cv2
    import numpy as np
    canonical = load_canonical_rgb(image_path)
    img_np = np.array(canonical)
    col_bounds = detect_vertical_columns(img_np)
    if not col_bounds.get("is_4col_roznamcha"):
        return summary

    rulings, header_bounds = detect_horizontal_rulings(img_np)
    active_bands = compute_active_row_bands(canonical, rulings, header_bounds, col_bounds=col_bounds)
    # Require near-1:1 ruling alignment; never blindly interpolate Folio crops across misaligned pages
    if not active_bands or abs(len(active_bands) - len(table_rows)) > 3:
        return summary

    # Measure ink inside the narrow Folio walls to avoid querying genuinely blank cells
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 31)
    pen = cv2.subtract(bg, gray) > 45
    fx1 = min(canonical.width - 2, int(col_bounds["amount_right"]) + 4)
    fx2 = min(canonical.width - 1, int(col_bounds["folio_right"]) - 4)

    summary_keywords = ("کیش", "خرچ", "کل", "میزان", "بقایا", "ٹوٹل", "حاضر")
    _trans = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

    temp_strips = []
    batch_pairs = []
    batch_idxs = []
    folio_prompt = (
        "This cropped ledger cell shows ONLY the narrow 'صفحہ' (Folio) column between two vertical red borders. "
        "Ignore horizontal blue lines. A single digit or number (like 1, 20, 40, 81, 200) written above or across "
        "a diagonal slash '/' is a page number — NEVER output 'Nil' unless the 3 English letters N-i-l are explicitly written. "
        "If no handwritten number or 'Nil' is inside the red borders, output EMPTY. "
        "Otherwise output ONLY the single page number (1 to 3 digits) or 'Nil'."
    )

    try:
        n_rows = min(len(table_rows), len(raw_entries))
        for idx in range(n_rows):
            if len(batch_idxs) >= 8:
                break
            row = table_rows[idx]
            desc = str(row[1] or "").strip()
            folio = str(row[2] or "").strip()
            if not desc or any(k in desc for k in summary_keywords):
                continue

            raw_norm = _normalize_entry_dict(raw_entries[idx])
            raw_desc = raw_norm["تفصیل آمدن (Description / Particulars)"].translate(_trans)
            has_border_digits = bool(re.search(r'\d', raw_desc))

            need_check = False
            if folio == "":
                if idx < len(active_bands):
                    y1, y2 = active_bands[idx]
                    rh = max(8, y2 - y1)
                    iy1, iy2 = int(y1 + rh * 0.15), int(y2 - rh * 0.15)
                    if fx2 > fx1 + 4 and iy2 > iy1 + 2:
                        dens = float(pen[iy1:iy2, fx1:fx2].mean())
                        if dens >= 0.025:
                            need_check = True
            elif folio.lower() == "nil" and idx < len(active_bands):
                # Width gate: English "Nil" spans wide across the cell; slashed single digit (e.g. "1/", "20/") is narrow
                y1, y2 = active_bands[idx]
                rh = max(8, y2 - y1)
                iy1, iy2 = int(y1 + rh * 0.16), int(y2 - rh * 0.14)
                if fx2 > fx1 + 8 and iy2 > iy1 + 2:
                    col_counts = pen[iy1:iy2, fx1:fx2].sum(axis=0)
                    active_cols = np.where(col_counts >= max(1, int((iy2 - iy1) * 0.08)))[0]
                    if len(active_cols) > 0:
                        ink_span_w = int(active_cols[-1] - active_cols[0] + 1)
                        if (ink_span_w / float(max(1, fx2 - fx1))) < 0.45:
                            need_check = True
            elif has_border_digits and re.search(r'\b' + re.escape(folio) + r'\b', raw_desc):
                # High-likelihood cross-border leak (e.g. '87' inside 'مونگ پھلی - 87' grabbed as Folio)
                need_check = True

            if not need_check:
                continue

            sp = extract_folio_crop_for_row(
                canonical, rulings, header_bounds, col_bounds, idx, len(table_rows), UPLOADS_DIR, active_bands=active_bands
            )
            if sp:
                temp_strips.append(sp)
                batch_pairs.append((sp, folio_prompt))
                batch_idxs.append(idx)

        if not batch_pairs:
            return summary

        model, processor = get_vlm()
        outs = _batched_vlm_generate(
            model, processor, batch_pairs, disable_adapter=True, batch_size=8, max_new_tokens=10, max_pixels=120000
        )
        summary["checked_rows"] = list(batch_idxs)
        for idx, raw_fol in zip(batch_idxs, outs):
            cleaned, _ = _sanitize_folio_value(raw_fol)
            old_fol = str(table_rows[idx][2] or "").strip()
            if old_fol.lower() == "nil" and not cleaned.isdigit():
                continue
            if cleaned and cleaned != old_fol:
                table_rows[idx][2] = cleaned
                summary["updated_rows"][str(idx)] = {"from": old_fol, "to": cleaned, "raw": raw_fol}
    finally:
        for sp in temp_strips:
            try:
                if os.path.exists(sp):
                    os.remove(sp)
            except OSError:
                pass
    return summary


def _build_reflexion_hint(table_rows: list, validation: dict) -> str:
    """Summarizes FSM math discrepancies concisely for a single targeted Reflexion re-read."""
    hints = []
    audit_sum = str(validation.get("audit_summary") or "").strip()
    if audit_sum:
        hints.append(f"Summary: {audit_sum}")
    for idx in (validation.get("flagged_rows") or [])[:4]:
        if idx < len(validation.get("row_results", [])) and idx < len(table_rows):
            rr = validation["row_results"][idx]
            msg = rr.get("warning_message") or rr.get("status")
            hints.append(f"- Row {idx + 1} ({table_rows[idx][1] or 'blank'} | {table_rows[idx][3]}): {msg}")
    return "\n".join(hints)


def _apply_faint_ditto_rescue(image_path: str, table_rows: list, validation: dict) -> dict:
    """
    On rows flagged FOLIO_WITHOUT_DESC, measures pen-ink density inside the
    4-column Description cell. If sparse diagonal strokes (faint '//' ditto) are
    present above a valid prior row name, attaches a 1-click suggested_correction
    instead of blaming cropping alone.
    """
    row_results = validation.get("row_results") or []
    if not row_results or not table_rows or not os.path.exists(image_path):
        return validation

    target_idxs = [
        i for i, rr in enumerate(row_results)
        if rr.get("status") == "FOLIO_WITHOUT_DESC" and i > 0 and i < len(table_rows)
    ]
    if not target_idxs:
        return validation

    import cv2
    import numpy as np
    canonical = load_canonical_rgb(image_path)
    img_np = np.array(canonical)
    col_bounds = detect_vertical_columns(img_np)
    if not col_bounds.get("is_4col_roznamcha"):
        return validation

    rulings, header_bounds = detect_horizontal_rulings(img_np)
    active_bands = compute_active_row_bands(canonical, rulings, header_bounds, col_bounds=col_bounds)
    if not active_bands or abs(len(active_bands) - len(table_rows)) > 1:
        return validation

    w, h = canonical.size
    dx1 = min(w - 4, int(col_bounds["folio_right"]) + 10)
    dx2 = min(w - 2, int(col_bounds["desc_right"]) - 10)
    if dx2 <= dx1 + 20:
        return validation

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 31)
    raw_ink = (cv2.subtract(bg, gray) > 42).astype(np.uint8) * 255
    h_rules = cv2.morphologyEx(
        raw_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 12), 1))
    )
    pen = (raw_ink > 0) & (cv2.dilate(h_rules, np.ones((3, 1), np.uint8), iterations=1) == 0)

    resolved_names = {}
    for i, row in enumerate(table_rows):
        d = str(row[1] or "").strip() if len(row) > 1 else ""
        if d and d not in ("—", "-"):
            resolved_names[i] = d

    for idx in target_idxs:
        if idx >= len(active_bands):
            continue
        prev_desc = resolved_names.get(idx - 1, "")
        if not prev_desc:
            continue
        y1, y2 = active_bands[idx]
        rh = max(8, y2 - y1)
        iy1 = min(h - 2, int(round(y1 + rh * 0.20)))
        iy2 = max(iy1 + 2, int(round(y2 - rh * 0.16)))
        if iy2 <= iy1:
            continue
        dens = float(pen[iy1:iy2, dx1:dx2].mean())
        if 0.003 <= dens <= 0.045:
            lr = row_results[idx]
            lr["faint_ditto_detected"] = True
            lr["suggested_correction"] = {
                "row_idx": idx,
                "column_idx": 1,
                "suggested_value": prev_desc,
            }
            lr["warning_message"] = (
                f"{lr.get('warning_message', '')} [Likely faint ditto // -> {prev_desc}]"
            ).strip()
            resolved_names[idx] = prev_desc
    return validation


def run_vlm_on_image(image_path: str, validate_and_reread: bool = False):
    """
    Deskewed Full/Half-Page VLM Pipeline with Pre-ViT Spatial Filtering,
    Synthetic Header Stitching, Targeted Folio Zoom & FSM Reflexion:
    1. Masks multi-line right-margin scratchpad calculations on 4-column Roznamcha pages.
    2. Stitches a pixel-aligned Urdu header bar onto cropped/headerless 4-column pages.
    3. Auto-deskews tilted photos via Hough ruling estimation.
    4. Runs full-page or overlapping 2-strip half-page inference + Folio zoom + FSM Reflexion.
    """
    mask_info = mask_margin_scratchpad(image_path, UPLOADS_DIR)
    masked_path = mask_info["masked_path"]
    stitch_info = stitch_synthetic_header_if_missing(masked_path, UPLOADS_DIR)
    stitched_path = stitch_info["stitched_path"]
    deskew_info = deskew_ledger_image(stitched_path, UPLOADS_DIR)
    work_path = deskew_info["deskewed_path"]
    split_info = split_tall_ledger_image(work_path, UPLOADS_DIR)
    temp_paths = (
        list(mask_info.get("temp_paths", []))
        + list(stitch_info.get("temp_paths", []))
        + list(deskew_info.get("temp_paths", []))
        + list(split_info.get("temp_paths", []))
    )
    try:
        if split_info.get("is_split"):
            p1_path, p2_path = split_info["part_paths"]
            p1_json = _run_single_page_vlm(p1_path, max_pixels=1605632)
            p1_entries = p1_json.get("entries", [])

            last_date = ""
            for e in reversed(p1_entries):
                d = _normalize_entry_dict(e)["تاریخ (Date)"]
                if d and d not in ("//", "—", "-"):
                    last_date = d
                    break

            p2_json = _run_single_page_vlm(p2_path, context_date=last_date, max_pixels=1605632)
            p2_entries = p2_json.get("entries", [])
            merged_entries = _merge_split_entries(p1_entries, p2_entries)

            parsed_json = {
                "pipeline_mode": "deskewed_half_page_split",
                "adapter_used": p1_json.get("adapter_used", "combined_adapter"),
                "deskew_angle": deskew_info.get("angle_deg", 0.0),
                "masked_margin_regions": len(mask_info.get("masked_regions", [])),
                "synthetic_header_stitched": bool(stitch_info.get("was_stitched", False)),
                "auto_split": True,
                "split_y": split_info.get("split_y"),
                "part1_count": len(p1_entries),
                "part2_count": len(p2_entries),
                "entries": merged_entries,
            }
        else:
            parsed_json = _run_single_page_vlm(work_path, max_pixels=1605632)
            parsed_json["pipeline_mode"] = "deskewed_full_page"
            parsed_json["deskew_angle"] = deskew_info.get("angle_deg", 0.0)
            parsed_json["masked_margin_regions"] = len(mask_info.get("masked_regions", []))
            parsed_json["synthetic_header_stitched"] = bool(stitch_info.get("was_stitched", False))
            parsed_json["auto_split"] = False

        table_rows = _resolve_and_format_rows(parsed_json.get("entries", []))
        folio_source_path = stitched_path if stitch_info.get("col_bounds", {}).get("is_4col_roznamcha") else work_path
        if validate_and_reread:
            folio_audit = _reread_suspicious_folios(folio_source_path, parsed_json.get("entries", []), table_rows)
            if folio_audit.get("checked_rows"):
                parsed_json["folio_strip_audit"] = folio_audit

            validation = validate_ledger_table(STANDARD_COLUMNS, table_rows)

            # Pillar 1b: 1-pass FSM Reflexion on flagged OR severely incomplete single-page extractions
            work_canon = load_canonical_rgb(work_path)
            n_active_bands = len(compute_active_row_bands(
                work_canon,
                split_info.get("rulings") or [],
                split_info.get("header_bounds"),
                col_bounds=detect_vertical_columns(np.array(work_canon)),
            ))
            coverage_incomplete = (
                not split_info.get("is_split")
                and n_active_bands >= 12
                and len(table_rows) <= int(n_active_bands * 0.45)
            )
            if not split_info.get("is_split") and table_rows and (not validation.get("is_valid") or coverage_incomplete):
                hint = _build_reflexion_hint(table_rows, validation)
                if coverage_incomplete:
                    hint = (
                        f"Only {len(table_rows)} rows were extracted, but ~{n_active_bands} inked rows are ruled down the page. "
                        "Extract ALL rows down to the final balance row!\n" + hint
                    ).strip()
                if hint:
                    ref_json = _run_single_page_vlm(work_path, max_pixels=1605632, reflexion_hint=hint)
                    ref_rows = _resolve_and_format_rows(ref_json.get("entries", []))
                    if ref_rows:
                        _reread_suspicious_folios(folio_source_path, ref_json.get("entries", []), ref_rows)
                        ref_val = validate_ledger_table(STANDARD_COLUMNS, ref_rows)
                        take_ref = (
                            (_validation_penalty_tuple(ref_val) < _validation_penalty_tuple(validation))
                            or (coverage_incomplete and len(ref_rows) > len(table_rows) + 2 and (ref_val.get("is_valid") or validation.get("is_valid")))
                        )
                        if take_ref:
                            parsed_json["pass1_entries"] = parsed_json.get("entries", [])
                            parsed_json["entries"] = ref_json.get("entries", [])
                            if ref_json.get("thinking_trace"):
                                parsed_json["thinking_trace"] = ref_json["thinking_trace"]
                            parsed_json["reflexion_applied"] = True
                            table_rows = ref_rows
                            validation = ref_val
                        else:
                            parsed_json["reflexion_attempted"] = True
                            parsed_json["reflexion_applied"] = False

            validation = _reread_flagged_rows_with_beams(work_path, STANDARD_COLUMNS, table_rows, validation)
            validation = _apply_faint_ditto_rescue(work_path, table_rows, validation)
            return STANDARD_COLUMNS, table_rows, parsed_json, validation
        return STANDARD_COLUMNS, table_rows, parsed_json
    finally:
        for tp in temp_paths:
            try:
                if os.path.exists(tp):
                    os.remove(tp)
            except OSError:
                pass


def run_vlm_on_word_crop(image_path: str):
    """
    Runs Qwen2.5-VL forward pass for single line / word Urdu handwriting transcription.
    Uses the exact training prompt format from dataset/train_words.json.
    """
    model, processor = get_vlm()

    prompt = "اس تصویر میں لکھا ہوا اردو ہاتھ کا لکھا لفظ یا عدد پڑھ کر بتائیں۔"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                    "max_pixels": 200704
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    with GPU_GENERATION_LOCK:
        with _use_adapter_ctx(model, "default"):
            with torch.inference_mode():
                generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    raw_output = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    # Clean any surrounding markdown fences or quotes
    cleaned_output = re.sub(r'^```[\w]*\s*', '', raw_output)
    cleaned_output = re.sub(r'\s*```$', '', cleaned_output).strip()
    if (cleaned_output.startswith('"') and cleaned_output.endswith('"')) or (cleaned_output.startswith("'") and cleaned_output.endswith("'")):
        cleaned_output = cleaned_output[1:-1].strip()

    return cleaned_output


@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')


@app.route('/temp_uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route('/dataset/<path:filename>')
def serve_dataset(filename):
    return send_from_directory(DATASET_DIR, filename)


def _beam_search_full_row_amounts(model, processor, strip_path: str, num_beams: int = 3) -> list:
    """
    Runs fast beam search on a FULL horizontal row strip (all 4 columns visible) to read
    the leftmost 'رقم روپیہ' (Amount) digits with full row alignment context.
    """
    prompt = (
        "Look at this full handwritten Urdu ledger row strip. "
        "Focus ONLY on the leftmost 'رقم روپیہ' (Amount) column on the far left side, and transcribe ONLY the exact "
        "digits/amount (including trailing zeros even if circled, or '=' / '+' equation if written). "
        "NEVER output the date from the right side or folio from the middle. Output ONLY the amount number."
    )
    msgs = [{
        "role": "user",
        "content": [
            {"type": "image", "image": strip_path, "max_pixels": 200704, "min_pixels": 3136},
            {"type": "text", "text": prompt},
        ]
    }]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, vid_in = process_vision_info(msgs)
    inputs = processor(text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to("cuda")

    seen = []
    contexts = [_disable_adapter_ctx(model)]
    if hasattr(model, "peft_config") and "ledger_page" in model.peft_config:
        contexts.append(_use_adapter_ctx(model, "ledger_page"))

    for ctx in contexts:
        with GPU_GENERATION_LOCK:
            with ctx:
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=18,
                        do_sample=False,
                        num_beams=num_beams,
                        num_return_sequences=num_beams,
                        early_stopping=True,
                    )
        prompt_len = inputs["input_ids"].shape[1]
        cands = processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for c in cands:
            c = re.sub(r'[\/\\\-—]+$', '', c.strip()).strip()
            if (
                c
                and not re.fullmatch(r'\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?', c)
                and not is_hallucinated_number_str(c)
                and clean_numeric_string(c) is not None
                and c not in seen
            ):
                seen.append(c)
    return seen


def _reread_flagged_rows_with_beams(image_path: str, columns: list, table_rows: list, validation: dict) -> dict:
    """
    Flag-Only Full-Row Zoom:
    1. Fast batched greedy pass on FULL horizontal row strips for any missing/flagged rows.
    2. Top-3 beam search on remaining mismatched block rows to suggest the exact balancing fix.
    Clean rows are never modified or re-read.
    """
    flagged = validation.get("flagged_rows") or []
    if validation.get("is_valid") or not flagged or not table_rows:
        return validation

    import numpy as np
    model, processor = get_vlm()
    canonical = load_canonical_rgb(image_path)
    img_np = np.array(canonical)
    rulings, header_bounds = detect_horizontal_rulings(img_np)
    col_bounds = detect_vertical_columns(img_np)
    active_bands = compute_active_row_bands(canonical, rulings, header_bounds, col_bounds=col_bounds)
    amt_idx = validation.get("amount_col_idx", len(columns) - 1)
    row_results = validation.get("row_results", [])

    # Fast batched greedy read on flagged rows (skip rows whose issue is only Description/Phantom, not amount)
    row_strip_prompt = (
        "Look at this full handwritten Urdu ledger row strip. "
        "Focus ONLY on the leftmost 'رقم روپیہ' (Amount) column on the far left side, and transcribe ONLY the exact "
        "digits/amount (including trailing zeros even if circled, or '=' / '+' equation if written). "
        "NEVER output the date from the right side or folio from the middle. Output ONLY the amount number."
    )
    temp_strips = []
    strip_by_idx = {}
    try:
        batch_pairs = []
        batch_idxs = []
        for idx in sorted(set(flagged)):
            if idx >= len(table_rows) or idx >= len(row_results):
                continue
            r_status = row_results[idx].get("status", "")
            if r_status in ("FOLIO_WITHOUT_DESC", "PHANTOM_ROW_SUSPECT"):
                continue
            sp = extract_full_row_crop_for_row(
                canonical, rulings, header_bounds, idx, len(table_rows), UPLOADS_DIR,
                active_bands=active_bands, col_bounds=col_bounds, strict_align=True,
            )
            if sp:
                temp_strips.append(sp)
                strip_by_idx[idx] = sp
                batch_pairs.append((sp, row_strip_prompt))
                batch_idxs.append(idx)

        if batch_pairs:
            greedy_outs = _batched_vlm_generate(
                model, processor, batch_pairs, disable_adapter=True, batch_size=8, max_new_tokens=18, max_pixels=200704
            )
            for idx, top_raw in zip(batch_idxs, greedy_outs):
                top_clean = re.sub(r'[\/\\\-—]+$', '', top_raw.strip()).strip()
                if (
                    is_hallucinated_number_str(top_clean)
                    or re.fullmatch(r'\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?', top_clean)
                ):
                    continue
                top_num = clean_numeric_string(top_clean)
                if top_num is not None:
                    row_results[idx]["reread_crop_text"] = top_clean
                    row_results[idx]["reread_crop_amount"] = top_num
                    orig_num = clean_numeric_string(table_rows[idx][amt_idx]) if amt_idx < len(table_rows[idx]) else None
                    if orig_num != top_num:
                        row_results[idx]["warning_message"] = (
                            f"{row_results[idx].get('warning_message', '')} [2x Row-Strip Zoom read: {top_clean}]"
                        ).strip()
                        if not row_results[idx].get("suggested_correction"):
                            row_results[idx]["suggested_correction"] = {
                                "row_idx": idx,
                                "column_idx": amt_idx,
                                "suggested_value": f"{top_num:g}/-",
                            }

        # Run beam back-solver specifically on non-missing block mismatches (capped at 5 strips for speed)
        suspect_indices = set()
        for f_idx in flagged:
            if f_idx < len(row_results):
                status = row_results[f_idx].get("status", "")
                if "BLOCK" in status or "TOTAL" in status:
                    for back in range(max(0, f_idx - 6), f_idx + 1):
                        suspect_indices.add(back)

        beam_cands = {}
        for idx in sorted(suspect_indices)[:5]:
            if idx >= len(table_rows) or idx >= len(row_results):
                continue
            sp = strip_by_idx.get(idx)
            if not sp:
                sp = extract_full_row_crop_for_row(
                    canonical, rulings, header_bounds, idx, len(table_rows), UPLOADS_DIR,
                    active_bands=active_bands, col_bounds=col_bounds, strict_align=True,
                )
                if sp:
                    temp_strips.append(sp)
                    strip_by_idx[idx] = sp
            if not sp:
                continue
            cands = _beam_search_full_row_amounts(model, processor, sp, num_beams=3)
            if cands:
                beam_cands[idx] = cands

        if beam_cands:
            beam_patch = solve_block_with_beams(columns, table_rows, beam_cands)
            for b_idx, (win_val, rank) in beam_patch.items():
                if b_idx < len(row_results):
                    lr = row_results[b_idx]
                    lr["beam_candidates"] = beam_cands.get(b_idx, [])
                    lr["suggested_correction"] = {
                        "row_idx": b_idx,
                        "column_idx": amt_idx,
                        "suggested_value": f"{win_val}/-" if not str(win_val).endswith("/-") else str(win_val),
                    }
                    lr["requires_hitl"] = True
                    lr["is_valid"] = False
                    lr["warning_message"] = (
                        f"{lr.get('warning_message', '')} [Math-Guided Beam #{rank} balances block: {win_val}]"
                    ).strip()
                    if b_idx not in validation["flagged_rows"]:
                        validation["flagged_rows"].append(b_idx)
            validation["flagged_rows"].sort()
            if beam_patch:
                validation["audit_summary"] += " | Row-strip beam back-solver found exact balancing fix."
    finally:
        for sp in temp_strips:
            try:
                if os.path.exists(sp):
                    os.remove(sp)
            except OSError:
                pass

    return validation


def _batched_vlm_generate(
    model,
    processor,
    crop_prompt_pairs: list,
    disable_adapter: bool = False,
    batch_size: int = 8,
    max_new_tokens: int = 64,
    max_pixels: int = 100352,
) -> list:
    """Runs fast batched greedy inference on isolated cell crops."""
    if not crop_prompt_pairs:
        return []

    results = []
    ctx = _disable_adapter_ctx(model) if disable_adapter else contextlib.nullcontext()
    orig_padding_side = getattr(processor.tokenizer, "padding_side", "left")

    with GPU_GENERATION_LOCK:
        try:
            processor.tokenizer.padding_side = "left"
            with ctx:
                for start in range(0, len(crop_prompt_pairs), batch_size):
                    chunk = crop_prompt_pairs[start:start + batch_size]
                    texts = []
                    all_msgs = []
                    for img_path, prompt in chunk:
                        msgs = [{
                            "role": "user",
                            "content": [
                                {"type": "image", "image": img_path, "max_pixels": max_pixels, "min_pixels": 3136},
                                {"type": "text", "text": prompt}
                            ]
                        }]
                        all_msgs.append(msgs)
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

                    image_inputs, video_inputs = process_vision_info(all_msgs)
                    inputs = processor(
                        text=texts,
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    ).to("cuda")

                    with torch.inference_mode():
                        out_ids = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.05,
                        )
                    prompt_len = inputs["input_ids"].shape[1]
                    decoded = processor.batch_decode(
                        out_ids[:, prompt_len:],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False
                    )
                    results.extend([d.strip() for d in decoded])
        finally:
            processor.tokenizer.padding_side = orig_padding_side
    return results


def _beam_search_amount_candidates(model, processor, img_path: str, num_beams: int = 5) -> list:
    """
    Runs BOTH Base Qwen and LoRA adapter beam search on a suspect Amount crop
    to gather diverse top-K digit candidates for math-guided block solving.
    """
    prompt_base = (
        "Transcribe the exact handwritten number (every digit, including trailing zeros even if circled). "
        "Output ONLY the digits, or EMPTY."
    )
    prompt_lora = "اس تصویر میں لکھا ہوا اردو ہاتھ کا لکھا لفظ یا عدد پڑھ کر بتائیں۔"

    seen = []
    for disable, prompt in ((True, prompt_base), (False, prompt_lora)):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img_path, "max_pixels": 150528, "min_pixels": 3136},
                {"type": "text", "text": prompt}
            ]
        }]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img_in, vid_in = process_vision_info(msgs)
        inputs = processor(text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt").to("cuda")

        ctx = _disable_adapter_ctx(model) if disable else contextlib.nullcontext()
        with GPU_GENERATION_LOCK:
            with ctx:
                with torch.inference_mode():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=24,
                        do_sample=False,
                        num_beams=num_beams,
                        num_return_sequences=num_beams,
                        early_stopping=True,
                    )
        prompt_len = inputs["input_ids"].shape[1]
        cands = processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for c in cands:
            c = re.sub(r'[\/\\\-—=]+$', '', c.strip()).strip()
            if c and not is_hallucinated_number_str(c) and clean_numeric_string(c) is not None and c not in seen:
                seen.append(c)
    return seen


def _clean_cell_token(val: str) -> str:
    s = str(val or "").strip()
    if s.upper() in ("EMPTY", "NONE", "N/A", "NULL") or s in ("—", "-"):
        return ""
    return s


def _extract_date_token(val: str) -> str:
    s = _clean_cell_token(val)
    if not s:
        return ""
    if s in ("//", "''", '""', "،،"):
        return "//"
    m = re.search(r'(\d{1,2})\s*[-/]\s*(\d{1,2})(?:\s*[-/]\s*(\d{2,4}))?', s)
    if m:
        d1, d2 = int(m.group(1)), int(m.group(2))
        if 1 <= d1 <= 31 and 1 <= d2 <= 12:
            return re.sub(r'\s+', '', m.group(0))
    return ""


def _run_grid_dual_adapter_pipeline(image_path: str) -> dict:
    """
    Grid-Guided Dual-Adapter + Math Back-Solver Pipeline:
    1. OpenCV slices 4-column Roznamcha grid (Amount | Folio | Description | Date).
    2. Ink gate skips blank cells without calling VLM.
    3. Base Qwen (adapter disabled) reads Amount, Folio, Date & section headers in batches.
    4. Combined Urdu LoRA adapter reads Urdu Description crops in batches.
    5. Roznamcha block validator triggers top-5 Beam Search back-solving on mismatched blocks.
    Falls back to single-shot full-page mode if page is not a 4-column Roznamcha layout.
    """
    grid = slice_roznamcha_grid(image_path, UPLOADS_DIR)
    if not grid.get("is_grid"):
        columns, table_rows, raw_json = run_vlm_on_image(image_path)
        raw_json["pipeline_mode"] = "single_shot_fallback"
        validation = validate_ledger_table(columns, table_rows)
        validation = _reread_flagged_amounts(image_path, columns, table_rows, validation)
        return {
            "mode": "ledger",
            "columns": columns,
            "table": table_rows,
            "raw_json": raw_json,
            "validation": validation,
        }

    model, processor = get_vlm()
    amt_prompt = (
        "Transcribe the exact handwritten number (every digit, including trailing zeros even if circled). "
        "Output ONLY the digits (or '+' sum like 50+50), or EMPTY."
    )
    fol_prompt = (
        "Read ONLY the handwritten page/folio number or 'Nil' in this narrow box. "
        "Output ONLY that value, or 'EMPTY' if blank."
    )
    date_prompt = (
        "Read ONLY the handwritten date (like 12-2 or 19-03-018) or ditto mark '//' in this box. "
        "Output ONLY the date or '//', or 'EMPTY' if blank."
    )
    hdr_prompt = (
        "If this strip contains a handwritten date (like 08-02-2018, 25-02-018, 01-04-, 9-04-18), "
        "output ONLY that date; otherwise output 'NONE'."
    )
    desc_prompt = "اس تصویر میں لکھا ہوا اردو ہاتھ کا لکھا متن پڑھ کر بتائیں۔ اگر صرف // لکھا ہو تو // لکھیں۔"

    try:
        items = grid.get("items", [])

        # Queue Base-Qwen batch tasks (adapter OFF)
        base_tasks = []
        base_slots = []  # (kind, item_idx, field)

        if grid.get("header_date_crop"):
            base_tasks.append((grid["header_date_crop"], hdr_prompt))
            base_slots.append(("header_date", -1, "header_date"))

        for idx, it in enumerate(items):
            if it["kind"] == "section_header":
                base_tasks.append((it["header_crop"], hdr_prompt))
                base_slots.append(("section_header", idx, "date"))
            else:
                base_tasks.append((it["amount_crop"], amt_prompt))
                base_slots.append(("row", idx, "amount"))
                if it.get("folio_crop"):
                    base_tasks.append((it["folio_crop"], fol_prompt))
                    base_slots.append(("row", idx, "folio"))
                if it.get("date_crop"):
                    base_tasks.append((it["date_crop"], date_prompt))
                    base_slots.append(("row", idx, "date"))

        base_outputs = _batched_vlm_generate(
            model, processor, base_tasks, disable_adapter=True, batch_size=8, max_new_tokens=32, max_pixels=120400
        )

        # Queue LoRA-Adapter batch tasks for non-blank Urdu descriptions (adapter ON)
        desc_tasks = []
        desc_indices = []
        for idx, it in enumerate(items):
            if it["kind"] == "row" and it.get("desc_crop"):
                desc_tasks.append((it["desc_crop"], desc_prompt))
                desc_indices.append(idx)

        desc_outputs = _batched_vlm_generate(
            model, processor, desc_tasks, disable_adapter=False, batch_size=8, max_new_tokens=64, max_pixels=150528
        )

        # Map predictions back to items
        page_date = ""
        row_preds = {idx: {"date": "", "desc": "", "folio": "", "amount": "", "amount_crop": items[idx].get("amount_crop")}
                     for idx, it in enumerate(items) if it["kind"] == "row"}
        section_dates = {}

        for slot, out_text in zip(base_slots, base_outputs):
            kind, idx, field = slot
            if kind == "header_date":
                d = _extract_date_token(out_text)
                if d and d != "//":
                    page_date = d
            elif kind == "section_header":
                d = _extract_date_token(out_text)
                if d and d != "//":
                    section_dates[idx] = d
            elif kind == "row" and idx in row_preds:
                row_preds[idx][field] = _clean_cell_token(out_text)

        for idx, out_text in zip(desc_indices, desc_outputs):
            if idx in row_preds:
                row_preds[idx]["desc"] = _clean_cell_token(out_text)

        # Assemble valid entries (dropping false-positive ink rows where Amount has no digits)
        raw_entries = []
        kept_amount_crops = []
        active_date = page_date

        for idx, it in enumerate(items):
            if it["kind"] == "section_header":
                if idx in section_dates:
                    active_date = section_dates[idx]
                continue

            rp = row_preds[idx]
            amt_raw = rp["amount"].strip()
            # Preserve '= 170' equations while stripping trailing '/-' currency closers
            amt_clean = re.sub(r'[\/\\\-—]+$', '', amt_raw).strip()
            if is_hallucinated_number_str(amt_clean) or clean_numeric_string(amt_clean) is None:
                continue

            d_tok = _extract_date_token(rp["date"])
            if d_tok == "//":
                date_out = "//"
            elif d_tok:
                date_out = d_tok
                active_date = d_tok
            else:
                date_out = active_date

            raw_entries.append({
                "تاریخ (Date)": date_out,
                "تفصیل آمدن (Description / Particulars)": rp["desc"],
                "صفحہ (Folio)": rp["folio"],
                "رقم روپیہ (Amount Rs)": amt_clean,
            })
            kept_amount_crops.append(rp["amount_crop"])

        # Trim leading/trailing phantom bleed-through noise rows (blank/ditto desc + tiny <=15 digit read from ruled line)
        def _is_edge_noise(entry_dict: dict) -> bool:
            d = str(entry_dict.get("تفصیل آمدن (Description / Particulars)", "")).strip()
            val = clean_numeric_string(entry_dict.get("رقم روپیہ (Amount Rs)", ""))
            has_real_desc = bool(d and d not in ("//", "''", '""', "—", "-") and re.search(r'[\u0600-\u06FFa-zA-Z]', d))
            return (not has_real_desc) and (val is not None and val <= 15.0)

        while raw_entries and _is_edge_noise(raw_entries[0]):
            raw_entries.pop(0)
            kept_amount_crops.pop(0)
        while raw_entries and _is_edge_noise(raw_entries[-1]):
            raw_entries.pop()
            kept_amount_crops.pop()

        table_rows = _resolve_and_format_rows(raw_entries)
        validation = validate_ledger_table(STANDARD_COLUMNS, table_rows)

        # Stage 4: Math-Guided Beam Back-Solver on mismatched blocks
        if not validation.get("is_valid") and validation.get("flagged_rows"):
            flagged_set = set(validation["flagged_rows"])
            suspect_indices = set(flagged_set)
            # Also include neighbor rows inside any block leading up to a flagged subtotal/balance
            for f_idx in flagged_set:
                status = validation["row_results"][f_idx].get("status", "")
                if "BLOCK" in status or "TOTAL" in status:
                    for back in range(max(0, f_idx - 12), f_idx + 1):
                        suspect_indices.add(back)

            beam_cands = {}
            for s_idx in sorted(suspect_indices)[:10]:
                if s_idx < len(kept_amount_crops) and kept_amount_crops[s_idx]:
                    cands = _beam_search_amount_candidates(model, processor, kept_amount_crops[s_idx], num_beams=5)
                    if cands:
                        beam_cands[s_idx] = cands

            if beam_cands:
                beam_patch = solve_block_with_beams(STANDARD_COLUMNS, table_rows, beam_cands)
                amt_col = validation.get("amount_col_idx", 3)
                for b_idx, (win_val, rank) in beam_patch.items():
                    if b_idx < len(validation["row_results"]):
                        lr = validation["row_results"][b_idx]
                        lr["beam_candidates"] = beam_cands.get(b_idx, [])
                        lr["suggested_correction"] = {
                            "row_idx": b_idx,
                            "column_idx": amt_col,
                            "suggested_value": f"{win_val}/-" if not str(win_val).endswith("/-") else str(win_val),
                        }
                        lr["requires_hitl"] = True
                        lr["is_valid"] = False
                        lr["warning_message"] = (
                            f"{lr.get('warning_message', '')} [Math-Guided Beam #{rank} balances block: {win_val}]"
                        ).strip()
                        if b_idx not in validation["flagged_rows"]:
                            validation["flagged_rows"].append(b_idx)
                validation["flagged_rows"].sort()
                if beam_patch:
                    validation["audit_summary"] += " | Beam back-solver found exact balancing fix (click Apply Suggested Fix)."

        raw_json = {
            "pipeline_mode": "grid_dual_adapter",
            "page_header_date": page_date,
            "detected_columns_x": grid["col_bounds"],
            "entries": raw_entries,
        }
        return {
            "mode": "ledger",
            "columns": STANDARD_COLUMNS,
            "table": table_rows,
            "raw_json": raw_json,
            "validation": validation,
        }
    finally:
        for tp in grid.get("temp_paths", []):
            try:
                if os.path.exists(tp):
                    os.remove(tp)
            except OSError:
                pass


def _build_ledger_response(image_path: str, image_url: str) -> dict:
    """Shared handler for /upload and /api/sample ledger mode (Deskewed Full/Half-Page + Row-Strip Beam Audit)."""
    columns, table_rows, raw_json, validation = run_vlm_on_image(image_path, validate_and_reread=True)
    return {
        "mode": "ledger",
        "columns": columns,
        "table": table_rows,
        "raw_json": raw_json,
        "validation": validation,
        "image_url": image_url,
    }


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'image' not in request.files:
        return jsonify({"error": "No image attached"}), 400

    file = request.files['image']
    if not file or file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    mode = request.form.get('mode', 'ledger').strip().lower()

    ext = os.path.splitext(file.filename)[1].lower() or ".jpg"
    filename = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = os.path.join(UPLOADS_DIR, filename)
    file.save(dest_path)

    try:
        if mode in ('word', 'single_line', 'line'):
            recognized_text = run_vlm_on_word_crop(dest_path)
            return jsonify({
                "mode": "word",
                "text": recognized_text,
                "image_url": f"/temp_uploads/{filename}"
            })
        else:
            return jsonify(_build_ledger_response(dest_path, f"/temp_uploads/{filename}"))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/predict_word', methods=['POST'])
def predict_word():
    if 'image' not in request.files:
        return jsonify({"error": "No image attached"}), 400

    file = request.files['image']
    if not file or file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".png"
    filename = f"crop_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = os.path.join(UPLOADS_DIR, filename)
    file.save(dest_path)

    try:
        recognized_text = run_vlm_on_word_crop(dest_path)
        return jsonify({
            "mode": "word",
            "text": recognized_text,
            "image_url": f"/temp_uploads/{filename}"
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/sample', methods=['GET'])
def process_sample():
    mode = request.args.get('mode', 'ledger').strip().lower()

    if mode in ('word', 'single_line', 'line'):
        sample_name = request.args.get('name', '4_crop_010_ماما_طالب_حسین.png')
        safe_name = os.path.basename(sample_name).replace("..", "").strip()
        sample_path = os.path.join(DATASET_DIR, "word_crops", safe_name)
        image_url = f"/dataset/word_crops/{safe_name}"
        if not os.path.exists(sample_path):
            sample_path = os.path.join(DATASET_DIR, safe_name)
            image_url = f"/dataset/{safe_name}"

        if not os.path.exists(sample_path):
            return jsonify({"error": f"Sample not found: {sample_name}"}), 404

        try:
            recognized_text = run_vlm_on_word_crop(sample_path)
            return jsonify({
                "mode": "word",
                "text": recognized_text,
                "image_url": image_url
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

    sample_name = request.args.get('name', '2.jpeg')
    safe_name = secure_filename(sample_name)
    sample_path = os.path.join(DATASET_DIR, safe_name)

    if not os.path.exists(sample_path):
        return jsonify({"error": f"Sample not found: {sample_name}"}), 404

    try:
        return jsonify(_build_ledger_response(sample_path, f"/dataset/{safe_name}"))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/images', methods=['GET'])
def get_dataset_images():
    valid_exts = ('.jpeg', '.jpg', '.png', '.webp', '.bmp')
    def natural_key(text):
        return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]
    files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(valid_exts)]
    files.sort(key=natural_key)
    return jsonify({"images": files})



WORD_ANNOTATIONS_PATH = os.path.join(DATASET_DIR, "word_annotations.json")


@app.route('/api/annotations/words', methods=['GET'])
def get_word_annotations():
    image_name = request.args.get('image', '')
    safe_name = secure_filename(image_name) if image_name else ''
    if not os.path.exists(WORD_ANNOTATIONS_PATH):
        return jsonify({"image": safe_name, "boxes": []})
    try:
        with open(WORD_ANNOTATIONS_PATH, 'r', encoding='utf-8') as f:
            all_ann = json.load(f)
        return jsonify({
            "image": safe_name,
            "boxes": all_ann.get(safe_name, [])
        })
    except Exception as e:
        return jsonify({"error": str(e), "boxes": []}), 500


@app.route('/api/annotations/words', methods=['POST'])
def save_word_annotations():
    data = request.get_json(force=True)
    if not data or 'image' not in data:
        return jsonify({"error": "Missing image filename"}), 400
    safe_name = secure_filename(data['image'])
    boxes = data.get('boxes', [])

    all_ann = {}
    if os.path.exists(WORD_ANNOTATIONS_PATH):
        try:
            with open(WORD_ANNOTATIONS_PATH, 'r', encoding='utf-8') as f:
                all_ann = json.load(f)
        except Exception:
            all_ann = {}

    all_ann[safe_name] = boxes
    with open(WORD_ANNOTATIONS_PATH, 'w', encoding='utf-8') as f:
        json.dump(all_ann, f, ensure_ascii=False, indent=2)

    return jsonify({"status": "success", "saved_count": len(boxes), "image": safe_name})


HITL_CORRECTIONS_PATH = os.path.join(DATASET_DIR, "hitl_corrections.jsonl")


@app.route('/api/validate', methods=['POST'])
def validate_table_endpoint():
    """Instant deterministic math re-validation on edited table cells."""
    data = request.get_json(force=True) or {}
    columns = data.get("columns", [])
    table_rows = data.get("table", [])
    validation = validate_ledger_table(columns, table_rows)
    return jsonify({"validation": validation})


@app.route('/api/hitl/save', methods=['POST'])
def save_hitl_correction():
    """Validates and persists human-corrected ledger rows to dataset/hitl_corrections.jsonl."""
    data = request.get_json(force=True) or {}
    columns = data.get("columns", [])
    original_table = data.get("original_table", [])
    corrected_table = data.get("corrected_table", [])
    image_url = str(data.get("image_url", "")).split("?")[0]

    if not columns or not isinstance(corrected_table, list):
        return jsonify({"error": "Missing columns or corrected_table"}), 400

    validation = validate_ledger_table(columns, corrected_table)

    # Resolve image path and SHA-256 if available locally
    image_sha256 = None
    local_image_path = None
    if image_url.startswith("/temp_uploads/"):
        cand = os.path.join(UPLOADS_DIR, os.path.basename(image_url))
        if os.path.exists(cand):
            local_image_path = cand
    elif image_url.startswith("/dataset/"):
        rel = image_url[len("/dataset/"):]
        cand = os.path.abspath(os.path.join(DATASET_DIR, rel))
        if cand.startswith(os.path.abspath(DATASET_DIR)) and os.path.exists(cand):
            local_image_path = cand

    if local_image_path:
        h = hashlib.sha256()
        with open(local_image_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        image_sha256 = h.hexdigest()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_url": image_url,
        "local_image_path": local_image_path,
        "image_sha256": image_sha256,
        "columns": columns,
        "original_table": original_table,
        "corrected_table": corrected_table,
        "validation": validation,
    }

    with open(HITL_CORRECTIONS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return jsonify({
        "status": "saved",
        "validation": validation,
        "saved_path": "dataset/hitl_corrections.jsonl"
    })


@app.route('/api/hitl/stats', methods=['GET'])
def hitl_stats():
    """Reports unique verified HITL pages saved and dedicated ledger_page_adapter status."""
    unique_keys = set()
    if os.path.exists(HITL_CORRECTIONS_PATH):
        with open(HITL_CORRECTIONS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get("image_sha256") or rec.get("local_image_path") or rec.get("image_url")
                    if k:
                        unique_keys.add(k)
                except Exception:
                    continue
    page_adapter_ready = os.path.exists(os.path.join(BASE_DIR, "ledger_page_adapter", "adapter_model.safetensors"))
    return jsonify({
        "saved_pages": len(unique_keys),
        "recommended_min": 30,
        "page_adapter_ready": page_adapter_ready,
    })


if __name__ == '__main__':
    print("=" * 65)
    print("Aasaan Khata Web App running at http://localhost:5000")
    print("=" * 65)
    # Pre-warm model in memory so first user request is instant
    get_vlm()
    app.run(host='0.0.0.0', port=5000, debug=False)
