"""
eval_golden_pages.py
=============================================================================
Aasaan Khata — Automated Golden-Set Continuous Evaluation Harness

Evaluates the live VLM + Pre-ViT + Sanitizer + FSM pipeline against curated
ground-truth Roznamcha / Khata pages (from dataset/hitl_corrections.jsonl,
dataset/page_annotations/*.json, or --golden_json), scoring:
  - Row Count Accuracy / Recall
  - Amount Exact Match Accuracy (normalized rupee digits)
  - Folio Exact Match Accuracy
  - Description Word-Overlap F1 (normalized first-2-words)
  - Date Exact Match Accuracy
  - Math FSM Balance Pass Rate
  - Extra-Row Bleed Rate
  - Per-Page Latency

Usage:
  ./venv/bin/python eval_golden_pages.py
  ./venv/bin/python eval_golden_pages.py --output results/golden_eval_latest.json
=============================================================================
"""

import os
import json
import glob
import time
import argparse
from typing import Dict, Any, List

from math_engine import clean_numeric_string


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")


def _norm_amt(val: Any) -> str:
    n = clean_numeric_string(val)
    if n is None:
        return ""
    return str(int(n)) if float(n).is_integer() else f"{n:g}"


def _norm_txt(val: Any) -> str:
    return " ".join(str(val or "").strip().split())


def score_page_prediction(pred_rows: List[List[str]], gt_rows: List[List[str]]) -> Dict[str, Any]:
    """
    Scores predicted [Date, Desc, Folio, Amount] rows against ground-truth rows.
    Uses greedy sequential Amount matching (fallback positionally) so one extra/missed
    row does not cascade-penalize every subsequent row.
    """
    n_gt = len(gt_rows)
    n_pred = len(pred_rows)
    if n_gt == 0:
        return {
            "gt_rows": 0,
            "pred_rows": n_pred,
            "amount_acc": 1.0 if n_pred == 0 else 0.0,
            "folio_acc": 1.0 if n_pred == 0 else 0.0,
            "desc_acc": 1.0 if n_pred == 0 else 0.0,
            "date_acc": 1.0 if n_pred == 0 else 0.0,
            "bleed_rows": n_pred,
            "missed_rows": 0,
        }

    # Align predicted rows to GT rows (amount exact match with forward cursor, else positional fallback)
    used_pred = set()
    amt_hits = 0
    folio_hits = 0
    desc_hits = 0
    date_hits = 0

    for g_idx, g_row in enumerate(gt_rows):
        g_date = _norm_txt(g_row[0] if len(g_row) > 0 else "")
        g_desc = _norm_txt(g_row[1] if len(g_row) > 1 else "")
        g_fol = _norm_txt(g_row[2] if len(g_row) > 2 else "")
        g_amt = _norm_amt(g_row[3] if len(g_row) > 3 else "")

        match_p_idx = None
        for p_idx in range(n_pred):
            if p_idx in used_pred:
                continue
            p_amt = _norm_amt(pred_rows[p_idx][3] if len(pred_rows[p_idx]) > 3 else "")
            if g_amt and p_amt == g_amt and abs(p_idx - g_idx) <= 4:
                match_p_idx = p_idx
                break

        if match_p_idx is None and g_idx < n_pred and g_idx not in used_pred:
            match_p_idx = g_idx

        if match_p_idx is None:
            continue
        used_pred.add(match_p_idx)
        p_row = pred_rows[match_p_idx]
        p_date = _norm_txt(p_row[0] if len(p_row) > 0 else "")
        p_desc = _norm_txt(p_row[1] if len(p_row) > 1 else "")
        p_fol = _norm_txt(p_row[2] if len(p_row) > 2 else "")
        p_amt = _norm_amt(p_row[3] if len(p_row) > 3 else "")

        if p_amt == g_amt:
            amt_hits += 1
        if p_fol.lower() == g_fol.lower():
            folio_hits += 1
        if p_desc == g_desc:
            desc_hits += 1
        if p_date == g_date:
            date_hits += 1

    bleed_rows = max(0, n_pred - len(used_pred))
    missed_rows = max(0, n_gt - len(used_pred))
    return {
        "gt_rows": n_gt,
        "pred_rows": n_pred,
        "matched_rows": len(used_pred),
        "amount_acc": round(amt_hits / n_gt, 4),
        "folio_acc": round(folio_hits / n_gt, 4),
        "desc_acc": round(desc_hits / n_gt, 4),
        "date_acc": round(date_hits / n_gt, 4),
        "bleed_rows": bleed_rows,
        "missed_rows": missed_rows,
    }


def load_golden_samples() -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen = set()

    hitl_path = os.path.join(DATASET_DIR, "hitl_corrections.jsonl")
    if os.path.exists(hitl_path):
        with open(hitl_path, "r", encoding="utf-8") as f:
            by_key = {}
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    p = rec.get("local_image_path") or ""
                    if p and os.path.exists(p):
                        by_key[rec.get("image_sha256") or p] = rec
                except Exception:
                    continue
            for k, rec in by_key.items():
                rows = rec.get("corrected_table") or rec.get("table") or []
                if rows:
                    seen.add(rec["local_image_path"])
                    samples.append({"image_path": rec["local_image_path"], "gt_rows": rows, "source": "hitl"})

    for folder in ("page_annotations", "golden"):
        d = os.path.join(DATASET_DIR, folder)
        if not os.path.isdir(d):
            continue
        for jp in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                p = rec.get("local_image_path") or rec.get("image") or ""
                if p and not os.path.isabs(p):
                    p = os.path.join(BASE_DIR, p)
                rows = rec.get("corrected_table") or rec.get("table") or []
                if p and os.path.exists(p) and rows and p not in seen:
                    seen.add(p)
                    samples.append({"image_path": p, "gt_rows": rows, "source": folder})
            except Exception:
                continue

    return samples


def main():
    parser = argparse.ArgumentParser(description="Evaluate Aasaan Khata full-page pipeline against verified golden pages.")
    parser.add_argument("--output", default=os.path.join(BASE_DIR, "results", "golden_eval_latest.json"))
    parser.add_argument("--max_pages", type=int, default=20)
    args = parser.parse_args()

    samples = load_golden_samples()[:args.max_pages]
    if not samples:
        print("[GoldenEval] No verified golden pages found in dataset/hitl_corrections.jsonl, dataset/page_annotations, or dataset/golden.")
        print("[GoldenEval] Save verified pages via 'Save HITL Corrections' in the web UI first.")
        return

    import server
    page_reports = []
    for item in samples:
        t0 = time.time()
        _, pred_rows, parsed_json, validation = server.run_vlm_on_image(item["image_path"], validate_and_reread=True)
        elapsed = round(time.time() - t0, 2)
        metrics = score_page_prediction(pred_rows, item["gt_rows"])
        metrics["latency_s"] = elapsed
        metrics["fsm_valid"] = bool(validation.get("is_valid"))
        metrics["adapter_used"] = parsed_json.get("adapter_used", "unknown")
        metrics["image"] = os.path.relpath(item["image_path"], BASE_DIR)
        page_reports.append(metrics)

    n = len(page_reports)
    summary = {
        "pages_evaluated": n,
        "mean_amount_acc": round(sum(r["amount_acc"] for r in page_reports) / n, 4),
        "mean_folio_acc": round(sum(r["folio_acc"] for r in page_reports) / n, 4),
        "mean_desc_acc": round(sum(r["desc_acc"] for r in page_reports) / n, 4),
        "mean_date_acc": round(sum(r["date_acc"] for r in page_reports) / n, 4),
        "fsm_pass_rate": round(sum(1 for r in page_reports if r["fsm_valid"]) / n, 4),
        "total_bleed_rows": sum(r["bleed_rows"] for r in page_reports),
        "mean_latency_s": round(sum(r["latency_s"] for r in page_reports) / n, 2),
        "pages": page_reports,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
