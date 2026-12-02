"""
build_pucit_dataset.py
=============================================================================
Compiles the PUCIT-OHUL v2 dataset (train_labels_v2.xlsx / test_labels_v2.xlsx)
and blends training lines with 4x oversampled Aasaan Khata ledger word crops
(dataset/train_words.json) for Qwen2.5-VL-7B fine-tuning.
=============================================================================
"""

import os
import json
import random
import openpyxl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUCIT_DIR = os.path.join(BASE_DIR, "PUCIT_OHUL_Dataset")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_XLSX = os.path.join(BASE_DIR, "train_labels_v2.xlsx")
TEST_XLSX = os.path.join(BASE_DIR, "test_labels_v2.xlsx")
LEDGER_JSON = os.path.join(DATASET_DIR, "train_words.json")

OUTPUT_TRAIN_JSON = os.path.join(DATASET_DIR, "train_combined_pucit.json")
OUTPUT_VAL_JSON = os.path.join(DATASET_DIR, "val_pucit.json")

EXCLUDED_FLAGS = {"cutting", "cutting + overwritting", "cutting+overwritting", "cutting/ambiguous", "ambiguous", "removed"}


def load_pucit_split(xlsx_path: str, img_subdir: str):
    """Loads clean v2 Revised ground-truth pairs from PUCIT Excel manifest."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["Sheet1"]

    records = []
    skipped_markup = 0
    skipped_missing = 0

    for idx, row in enumerate(ws.iter_rows(values_only=True)):
        if idx == 0 or not row or not row[0]:
            continue
        num = str(row[0]).strip()
        rev = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
        flag = str(row[3]).strip().lower() if len(row) > 3 and row[3] is not None else ""

        # Skip crossed-out editorial markup (*...*) or flagged ambiguous/cut/removed lines
        if "*" in rev or flag in EXCLUDED_FLAGS or not rev:
            skipped_markup += 1
            continue

        rel_img = os.path.join("PUCIT_OHUL_Dataset", img_subdir, f"{num}.png")
        abs_img = os.path.join(BASE_DIR, rel_img)
        if not os.path.exists(abs_img):
            skipped_missing += 1
            continue

        records.append({
            "image": rel_img,
            "conversations": [
                {
                    "role": "user",
                    "content": "<image>\nاس تصویر میں لکھا ہوا اردو ہاتھ کا لکھا متن پڑھ کر بتائیں۔"
                },
                {
                    "role": "assistant",
                    "content": rev
                }
            ]
        })

    return records, skipped_markup, skipped_missing


def build():
    print("=" * 65)
    print("Building Combined PUCIT-OHUL v2 + Aasaan Khata Ledger Dataset")
    print("=" * 65)

    train_lines, tr_skip_m, tr_skip_f = load_pucit_split(TRAIN_XLSX, "train_lines")
    print(f"Loaded {len(train_lines)} clean PUCIT v2 train lines (skipped markup/flagged={tr_skip_m}, missing={tr_skip_f}).")

    val_lines, va_skip_m, va_skip_f = load_pucit_split(TEST_XLSX, "test_lines")
    print(f"Loaded {len(val_lines)} clean PUCIT v2 test/val lines (skipped markup/flagged={va_skip_m}, missing={va_skip_f}).")

    with open(LEDGER_JSON, "r", encoding="utf-8") as f:
        ledger_records = json.load(f)
    print(f"Loaded {len(ledger_records)} existing ledger word crops from Aasaan Khata.")

    combined_records = train_lines + (ledger_records * 4)
    random.seed(42)
    random.shuffle(combined_records)

    print(f"Total blended training records: {len(combined_records)}")

    with open(OUTPUT_TRAIN_JSON, "w", encoding="utf-8") as f:
        json.dump(combined_records, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUTPUT_TRAIN_JSON} ({len(combined_records)} samples)")

    with open(OUTPUT_VAL_JSON, "w", encoding="utf-8") as f:
        json.dump(val_lines, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUTPUT_VAL_JSON} ({len(val_lines)} samples)")
    print("=" * 65)


if __name__ == "__main__":
    build()
