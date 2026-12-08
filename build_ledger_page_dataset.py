"""
build_ledger_page_dataset.py
=============================================================================
Aasaan Khata — Full/Half-Page Ledger CoT + Hard-Negative Dataset Builder
Builds training & validation datasets from verified HITL corrections in
dataset/hitl_corrections.jsonl (plus optional dataset/page_annotations/*.json):

1. Deduplicates by image SHA-256 / path (latest human edit wins).
2. EXIF-normalizes & Hough-deskews images (matching inference).
3. Aligns prompt + JSON key order 1-to-1 with server.py (_build_ledger_prompt).
4. Deterministically synthesizes structured <think>...</think> CoT verification
   traces from ground-truth rows + math_engine FSM block sums.
5. Generates Hard-Negative augmented copies on the TRAIN split ONLY (zero val
   leakage): right-margin scratchpad math blocks, Folio/Description border-trap
   digits, slashed Folio overlays, and mild camera tilt/shadow perturbations.
=============================================================================
"""

import os
import json
import glob
import hashlib
import random
import argparse
from typing import Dict, Any, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ledger_page_preprocessor import (
    deskew_ledger_image,
    load_canonical_rgb,
    detect_horizontal_rulings,
    detect_vertical_columns,
)
from math_engine import validate_ledger_table, clean_numeric_string

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
HITL_JSONL_PATH = os.path.join(DATASET_DIR, "hitl_corrections.jsonl")
PAGE_ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "page_annotations")
CLEAN_IMAGES_DIR = os.path.join(DATASET_DIR, "ledger_pages_clean")
AUG_IMAGES_DIR = os.path.join(DATASET_DIR, "ledger_pages_aug")
TRAIN_OUT_PATH = os.path.join(DATASET_DIR, "train_ledger_pages.json")
TRAIN_REAL_OUT_PATH = os.path.join(DATASET_DIR, "train_ledger_pages_real.json")
VAL_OUT_PATH = os.path.join(DATASET_DIR, "val_ledger_pages.json")

STANDARD_COLUMNS = [
    "تاریخ (Date)",
    "تفصیل آمدن (Description / Particulars)",
    "صفحہ (Folio)",
    "رقم روپیہ (Amount Rs)",
]

AMOUNT_FIRST_KEYS = [
    "رقم روپیہ (Amount Rs)",
    "صفحہ (Folio)",
    "تفصیل آمدن (Description / Particulars)",
    "تاریخ (Date)",
]


def build_training_prompt(use_think: bool = True) -> str:
    """Matches server.py _build_ledger_prompt() 1-to-1 with exact Amount-first schema."""
    think_ctx = (
        "\nFirst write a brief <think>...</think> spatial & arithmetic verification block checking column walls (L->R: Amount | Folio | Description | Date), "
        "ignoring any right-margin scratchpad blocks, and verifying subtotal additions and balance subtractions. Then output valid JSON.\n"
        if use_think else
        "\nOutput valid JSON only without markdown explanation."
    )
    return (
        "Transcribe EVERY ruled row that has an amount under the leftmost 'رقم روپیہ' (Amount) column into valid JSON, "
        "one horizontal line at a time from top to bottom (including total/خرچ/کیش rows below horizontal lines).\n\n"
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


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rows_to_entries(columns: List[str], table_rows: List[List[Any]]) -> List[Dict[str, str]]:
    """Builds entries in exact Amount -> Folio -> Description -> Date key order matching server decoding."""
    entries: List[Dict[str, str]] = []
    col_map = {str(c): idx for idx, c in enumerate(columns or STANDARD_COLUMNS)}
    for row in table_rows:
        if not isinstance(row, (list, tuple)):
            continue
        obj = {}
        for k in AMOUNT_FIRST_KEYS:
            i = col_map.get(k, STANDARD_COLUMNS.index(k))
            val = row[i] if i < len(row) else ""
            obj[k] = "" if val is None else str(val).strip()
        if any(obj.values()):
            entries.append(obj)
    return entries


def _normalize_entries_key_order(raw_entries: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for e in raw_entries:
        if not isinstance(e, dict):
            continue
        obj = {k: ("" if e.get(k) is None else str(e.get(k)).strip()) for k in AMOUNT_FIRST_KEYS}
        if any(obj.values()):
            out.append(obj)
    return out


def synthesize_ledger_cot(entries: List[Dict[str, str]], has_scratchpad_noise: bool = False) -> str:
    """
    Deterministically synthesizes a concise, ground-truth-verified <think>...</think>
    spatial & arithmetic reasoning trace from curated entries + math_engine FSM.
    """
    table_rows = [[e.get(c, "") for c in STANDARD_COLUMNS] for e in entries]
    val = validate_ledger_table(STANDARD_COLUMNS, table_rows)
    row_results = val.get("row_results") or []

    lines = [
        "Columns L->R: Amount (رقم روپیہ) | Folio (صفحہ) | Description (تفصیل آمدن) | Date (تاریخ).",
        "Ignore any right-margin scratchpad calculations; anchor every row on leftmost Amount."
        if has_scratchpad_noise
        else "Anchor every row on leftmost Amount and stay strictly inside vertical red column walls.",
    ]

    credit_terms = []
    folio_notes = []
    for idx, e in enumerate(entries):
        amt_s = e.get("رقم روپیہ (Amount Rs)", "").strip()
        fol_s = e.get("صفحہ (Folio)", "").strip()
        desc_s = e.get("تفصیل آمدن (Description / Particulars)", "").strip()
        role = f"{row_results[idx].get('row_role', '')} {row_results[idx].get('status', '')}" if idx < len(row_results) else ""
        amt_num = clean_numeric_string(amt_s)

        if fol_s:
            folio_notes.append(f"R{idx + 1}={fol_s}")

        is_subtotal = ("DAY_GROSS_CREDIT" in role or "BLOCK_SUBTOTAL" in role or "SUBTOTAL" in role) or (not desc_s and len(credit_terms) >= 1)
        if is_subtotal:
            lhs = "+".join(credit_terms) if credit_terms else "0"
            lines.append(f"Block credit sum: {lhs} = {int(amt_num) if amt_num is not None else amt_s} (subtotal row {idx + 1}).")
            credit_terms = []
        elif "DAY_PAID_DEDUCTION" in role:
            lines.append(f"Deduction/خرچ row {idx + 1}: -{amt_s}.")
        elif "DAY_NET_BALANCE" in role:
            lines.append(f"Net balance/کیش row {idx + 1}: ={amt_s}.")
            if amt_num is not None:
                credit_terms = [str(int(amt_num) if float(amt_num).is_integer() else amt_num)]
        elif desc_s == "//":
            lines.append(f"Row {idx + 1} has ditto marks '//'.")
            if amt_num is not None:
                credit_terms.append(str(int(amt_num) if float(amt_num).is_integer() else amt_num))
        else:
            if amt_num is not None:
                credit_terms.append(str(int(amt_num) if float(amt_num).is_integer() else amt_num))

    if folio_notes:
        lines.append("Folio cells verified inside red borders: " + ", ".join(folio_notes[:8]) + ".")
    lines.append(f"Total verified rows: {len(entries)}.")
    return "<think>\n" + "\n".join(lines) + "\n</think>"


def _load_ink_font(size: int = 20):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_hard_negative_variants(
    clean_img_path: str,
    sha_key: str,
    aug_count: int = 6,
    seed_offset: int = 0,
) -> List[Tuple[str, bool]]:
    """
    Creates Hard-Negative augmented copies of a clean deskewed training page:
      - Right-margin stacked scratchpad calculation blocks (to teach ViT to ignore margin math)
      - Decoy border-trap digits near the red Folio border inside Description
      - Diagonal pen slashes over Folio column cells
      - Realistic mild rotation (+-2 deg), illumination shadow gradient, & JPEG compression
    Returns list of (augmented_image_path, injected_scratchpad_bool).
    """
    os.makedirs(AUG_IMAGES_DIR, exist_ok=True)
    base_pil = load_canonical_rgb(clean_img_path)
    arr = np.array(base_pil)
    h, w = arr.shape[:2]
    rulings, hdr = detect_horizontal_rulings(arr)
    cols = detect_vertical_columns(arr)
    results: List[Tuple[str, bool]] = []

    body_y = (hdr[1] + 20) if hdr else int(h * 0.25)
    body_r = [y for y in rulings if y > body_y + 10]
    row_h = int(np.median([body_r[i + 1] - body_r[i] for i in range(len(body_r) - 1)])) if len(body_r) >= 2 else max(32, int(h * 0.045))

    for idx in range(aug_count):
        rng = random.Random(hash((sha_key, idx, seed_offset)))
        pil_copy = base_pil.copy()
        draw = ImageDraw.Draw(pil_copy)
        ink_col = (rng.randint(25, 55), rng.randint(35, 75), rng.randint(95, 145))
        injected_scratchpad = False

        # 1. Right-margin scratchpad calculation block (75% of hard negatives)
        if cols.get("is_4col_roznamcha") and rng.random() < 0.75:
            dx = int(cols["desc_right"]) + 14
            mw = max(40, w - dx - 8)
            y_start = rng.randint(int(h * 0.48), max(int(h * 0.50), int(h * 0.76)))
            font = _load_ink_font(max(14, int(row_h * 0.44)))
            nums = [rng.choice(["100000-", "50000-", "30000-", "20000-", "5000-", "3700", "2400-"]) for _ in range(rng.randint(3, 4))]
            cy = y_start
            step = max(16, int(row_h * 0.50))
            for ntxt in nums:
                if cy + step >= h - 30:
                    break
                draw.text((dx + rng.randint(2, max(3, mw // 5)), cy), ntxt, fill=ink_col, font=font)
                cy += step
            draw.line([(dx + 2, cy + 2), (dx + int(mw * 0.8), cy + 2)], fill=ink_col, width=2)
            total_txt = rng.choice(["133700", "177400", "83700", "57400"])
            if cy + 6 + step < h - 8:
                draw.text((dx + 2, cy + 5), total_txt, fill=ink_col, font=font)
            injected_scratchpad = True

        # 2. Decoy border-trap digits inside Description near red Folio line (50% of variants)
        if cols.get("is_4col_roznamcha") and len(body_r) >= 4 and rng.random() < 0.50:
            fx_r = int(cols["folio_right"])
            font_decoy = _load_ink_font(max(14, int(row_h * 0.45)))
            target_y = rng.choice(body_r[:-1]) + max(4, int(row_h * 0.2))
            decoy = rng.choice(["87 -", "133-8", "65 -", "92 -"])
            draw.text((fx_r + rng.randint(24, 65), target_y), decoy, fill=ink_col, font=font_decoy)

        # 3. Diagonal pen slashes across Folio column cells (50% of variants)
        if cols.get("is_4col_roznamcha") and len(body_r) >= 4 and rng.random() < 0.50:
            fx_l = int(cols["amount_right"]) + 4
            fx_r = int(cols["folio_right"]) - 4
            if fx_r > fx_l + 8:
                for ry in rng.sample(body_r[:-1], min(3, len(body_r) - 1)):
                    draw.line([(fx_l, ry + int(row_h * 0.8)), (fx_r, ry + int(row_h * 0.15))], fill=ink_col, width=2)

        # 4. Photometric shadow gradient & slight tilt
        aug_np = np.array(pil_copy).astype(np.float32)
        if rng.random() < 0.7:
            grad = np.linspace(rng.uniform(0.84, 0.96), rng.uniform(1.0, 1.06), w, dtype=np.float32)[None, :, None]
            aug_np = np.clip(aug_np * grad, 0, 255)
        aug_np = aug_np.astype(np.uint8)

        angle = rng.uniform(-1.8, 1.8)
        if abs(angle) >= 0.35:
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            aug_np = cv2.warpAffine(aug_np, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        out_path = os.path.join(AUG_IMAGES_DIR, f"aug_{sha_key[:10]}_{idx}.jpg")
        Image.fromarray(aug_np).save(out_path, format="JPEG", quality=rng.randint(82, 94))
        results.append((out_path, injected_scratchpad))

    return results


def build_dataset(val_ratio: float = 0.1, include_think: bool = True, augment_factor: int = 6) -> Dict[str, Any]:
    os.makedirs(CLEAN_IMAGES_DIR, exist_ok=True)
    latest_by_key: Dict[str, Dict[str, Any]] = {}

    if os.path.exists(HITL_JSONL_PATH):
        with open(HITL_JSONL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                img_path = rec.get("local_image_path") or ""
                if not img_path or not os.path.exists(img_path):
                    continue
                key = rec.get("image_sha256") or _sha256_file(img_path)
                latest_by_key[key] = rec

    if os.path.isdir(PAGE_ANNOTATIONS_DIR):
        for jp in sorted(glob.glob(os.path.join(PAGE_ANNOTATIONS_DIR, "*.json"))):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                img_path = rec.get("local_image_path") or rec.get("image") or ""
                if img_path and not os.path.isabs(img_path):
                    img_path = os.path.join(BASE_DIR, img_path)
                if not img_path or not os.path.exists(img_path):
                    continue
                rec["local_image_path"] = img_path
                key = rec.get("image_sha256") or _sha256_file(img_path)
                latest_by_key[key] = rec
            except Exception:
                continue

    prompt = build_training_prompt(use_think=include_think)
    clean_records: List[Dict[str, Any]] = []

    for key, rec in latest_by_key.items():
        img_path = rec["local_image_path"]
        table_rows = rec.get("corrected_table") or rec.get("table") or []
        entries = (
            _normalize_entries_key_order(rec["entries"])
            if rec.get("entries")
            else _rows_to_entries(rec.get("columns", STANDARD_COLUMNS), table_rows)
        )
        if not entries:
            continue

        deskew = deskew_ledger_image(img_path, CLEAN_IMAGES_DIR)
        clean_img_path = os.path.join(CLEAN_IMAGES_DIR, f"page_{key[:12]}.png")
        if deskew.get("was_deskewed") and os.path.exists(deskew["deskewed_path"]):
            os.replace(deskew["deskewed_path"], clean_img_path)
        else:
            load_canonical_rgb(img_path).save(clean_img_path, format="PNG")

        target_json = json.dumps({"entries": entries}, ensure_ascii=False)
        cot = synthesize_ledger_cot(entries, has_scratchpad_noise=False) if include_think else ""
        assistant_target = f"{cot}\n{target_json}" if cot else target_json

        clean_records.append({
            "image": os.path.relpath(clean_img_path, BASE_DIR),
            "abs_image": clean_img_path,
            "sha256": key,
            "num_rows": len(entries),
            "entries": entries,
            "is_augmented": False,
            "conversations": [
                {"from": "user", "content": f"<image>\n{prompt}"},
                {"from": "assistant", "content": assistant_target},
            ],
        })

    n_total = len(clean_records)
    n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 5 else 0
    val_real = clean_records[:n_val]
    train_real = clean_records[n_val:] if n_val else clean_records

    # Hard-negative augmentation strictly on TRAIN split only (zero leakage into val!)
    train_combined: List[Dict[str, Any]] = []
    for r in train_real:
        train_combined.append({k: v for k, v in r.items() if k not in ("abs_image", "entries")})
        if augment_factor > 0:
            aug_variants = generate_hard_negative_variants(r["abs_image"], r["sha256"], aug_count=augment_factor)
            target_json = json.dumps({"entries": r["entries"]}, ensure_ascii=False)
            for aug_path, has_sp in aug_variants:
                cot_aug = synthesize_ledger_cot(r["entries"], has_scratchpad_noise=has_sp) if include_think else ""
                ans_aug = f"{cot_aug}\n{target_json}" if cot_aug else target_json
                train_combined.append({
                    "image": os.path.relpath(aug_path, BASE_DIR),
                    "sha256": r["sha256"],
                    "num_rows": r["num_rows"],
                    "is_augmented": True,
                    "conversations": [
                        {"from": "user", "content": f"<image>\n{prompt}"},
                        {"from": "assistant", "content": ans_aug},
                    ],
                })

    train_real_out = [{k: v for k, v in r.items() if k not in ("abs_image", "entries")} for r in train_real]
    val_out = [{k: v for k, v in r.items() if k not in ("abs_image", "entries")} for r in val_real]

    with open(TRAIN_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(train_combined, f, ensure_ascii=False, indent=2)
    with open(TRAIN_REAL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(train_real_out, f, ensure_ascii=False, indent=2)
    with open(VAL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(val_out, f, ensure_ascii=False, indent=2)

    return {
        "total_verified_pages": n_total,
        "train_real_count": len(train_real_out),
        "train_augmented_total": len(train_combined),
        "val_count": len(val_out),
        "include_think": include_think,
        "augment_factor": augment_factor,
        "train_path": os.path.relpath(TRAIN_OUT_PATH, BASE_DIR),
        "train_real_path": os.path.relpath(TRAIN_REAL_OUT_PATH, BASE_DIR),
        "val_path": os.path.relpath(VAL_OUT_PATH, BASE_DIR),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Full-Page Ledger CoT + Hard-Negative dataset from HITL corrections.")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--no_think", action="store_true", help="Disable <think> CoT synthesis.")
    parser.add_argument("--augment_factor", type=int, default=6, help="Hard-negative copies per real training page.")
    args = parser.parse_args()
    summary = build_dataset(
        val_ratio=args.val_ratio,
        include_think=(not args.no_think),
        augment_factor=args.augment_factor,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
