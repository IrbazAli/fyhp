"""
build_ledger_page_dataset.py
=============================================================================
Builds a clean Full/Half-Page Ledger JSON fine-tuning dataset from HITL-verified
corrections saved in dataset/hitl_corrections.jsonl (and optional JSON files in
dataset/page_annotations/).

Automatically applies:
  - Deduplication by image SHA-256 / file path (keeping the latest edit per page)
  - EXIF orientation + Hough ruling deskewing (matching server inference)
  - Exact _build_ledger_prompt() prompt alignment for ./ledger_page_adapter
=============================================================================
"""

import os
import json
import glob
import hashlib
import argparse
from typing import Dict, Any, List
from PIL import Image

from ledger_page_preprocessor import deskew_ledger_image, load_canonical_rgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
HITL_JSONL_PATH = os.path.join(DATASET_DIR, "hitl_corrections.jsonl")
PAGE_ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "page_annotations")
CLEAN_IMAGES_DIR = os.path.join(DATASET_DIR, "ledger_pages_clean")
TRAIN_OUT_PATH = os.path.join(DATASET_DIR, "train_ledger_pages.json")
VAL_OUT_PATH = os.path.join(DATASET_DIR, "val_ledger_pages.json")

STANDARD_COLUMNS = [
    "تاریخ (Date)",
    "تفصیل آمدن (Description / Particulars)",
    "صفحہ (Folio)",
    "رقم روپیہ (Amount Rs)",
]

PROMPT_TEMPLATE = (
    "You are an expert handwritten Urdu ledger transcription system.\n"
    "Extract EVERY row that has an amount under the leftmost 'رقم روپیہ' (Amount) column into valid JSON.\n\n"
    "CRITICAL EXTRACTION RULES:\n"
    "1. Every row written under 'رقم روپیہ' (Amount) MUST be an INDEPENDENT object in 'entries'. DO NOT merge rows.\n"
    "2. BLANK-DESCRIPTION / SUBTOTAL ROWS: If a row has an amount under 'رقم روپیہ' (such as a horizontal-line subtotal or balance) with NOTHING written in 'تفصیل', output \"\" for Description — NEVER skip the row and NEVER copy 'خرچ' or the row above.\n"
    "3. DITTO MARKS (//): When '//' appears in Description or Date, output literal \"//\" (do NOT skip it and do NOT let 'صفحہ' numbers like 200 or Nil shift into Description).\n"
    "4. FOLIO ('صفحہ'): Keep 'Nil' or 'N/L' verbatim as 'Nil'; keep empty cells as \"\".\n"
    "5. IGNORE MARGIN SCRATCHPAD MATH: Multi-line vertical calculations scribbled inside the rightmost 'تاریخ' (Date) column are rough margin notes, NOT 'رقم روپیہ' transaction entries.\n"
    "6. DATE CARRY-FORWARD: If a date applies to consecutive rows below it, repeat that date for those rows.\n"
    "7. NEVER copy placeholder labels. Transcribe only the actual ink visible on the page.\n\n"
    "Output valid JSON only with this exact schema:\n"
    "{\n"
    "  \"entries\": [\n"
    "    {\n"
    "      \"تاریخ (Date)\": \"<date_from_right_col_or_empty>\",\n"
    "      \"تفصیل آمدن (Description / Particulars)\": \"<urdu_text_or_ditto_//_or_empty>\",\n"
    "      \"صفحہ (Folio)\": \"<folio_number_or_Nil_or_empty>\",\n"
    "      \"رقم روپیہ (Amount Rs)\": \"<digits_from_left_amount_col>\"\n"
    "    }\n"
    "  ]\n"
    "}\n"
    "Output valid JSON only without markdown explanation."
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rows_to_entries(columns: List[str], table_rows: List[List[Any]]) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for row in table_rows:
        if not isinstance(row, (list, tuple)):
            continue
        obj = {}
        for i, std_col in enumerate(STANDARD_COLUMNS):
            val = row[i] if i < len(row) else ""
            obj[std_col] = "" if val is None else str(val).strip()
        if any(obj.values()):
            entries.append(obj)
    return entries


def build_dataset(val_ratio: float = 0.1) -> Dict[str, Any]:
    os.makedirs(CLEAN_IMAGES_DIR, exist_ok=True)
    latest_by_key: Dict[str, Dict[str, Any]] = {}

    # 1. Load saved HITL corrections (JSONL — latest entry per image wins)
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

    # 2. Load any manually curated page_annotations/*.json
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

    records: List[Dict[str, Any]] = []
    for key, rec in latest_by_key.items():
        img_path = rec["local_image_path"]
        table_rows = rec.get("corrected_table") or rec.get("table") or []
        entries = rec.get("entries") or _rows_to_entries(rec.get("columns", STANDARD_COLUMNS), table_rows)
        if not entries:
            continue

        # Save canonical deskewed PNG for training consistency with inference
        deskew = deskew_ledger_image(img_path, CLEAN_IMAGES_DIR)
        clean_img_path = os.path.join(CLEAN_IMAGES_DIR, f"page_{key[:12]}.png")
        if deskew.get("was_deskewed") and os.path.exists(deskew["deskewed_path"]):
            os.replace(deskew["deskewed_path"], clean_img_path)
        else:
            load_canonical_rgb(img_path).save(clean_img_path, format="PNG")

        rel_img = os.path.relpath(clean_img_path, BASE_DIR)
        target_json = json.dumps({"entries": entries}, ensure_ascii=False)
        records.append({
            "image": rel_img,
            "sha256": key,
            "num_rows": len(entries),
            "conversations": [
                {"from": "user", "content": f"<image>\n{PROMPT_TEMPLATE}"},
                {"from": "assistant", "content": target_json},
            ],
        })

    n_total = len(records)
    n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 5 else 0
    val_records = records[:n_val]
    train_records = records[n_val:] if n_val else records

    with open(TRAIN_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(train_records, f, ensure_ascii=False, indent=2)
    with open(VAL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(val_records, f, ensure_ascii=False, indent=2)

    return {
        "total_verified_pages": n_total,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "train_path": os.path.relpath(TRAIN_OUT_PATH, BASE_DIR),
        "val_path": os.path.relpath(VAL_OUT_PATH, BASE_DIR),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Full-Page Ledger JSON dataset from HITL corrections.")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()
    summary = build_dataset(val_ratio=args.val_ratio)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
