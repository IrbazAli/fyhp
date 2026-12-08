"""
Unit tests for Aasaan Khata 4-Pillar Upgrade & CI Golden Evaluator.
No GPU weights required; safe for local and GitHub Actions CI.
"""

import os
import json
import tempfile
import unittest
import numpy as np
from PIL import Image, ImageDraw

import ledger_page_preprocessor as lp
import server
import build_ledger_page_dataset as ds_builder
import eval_golden_pages as golden_eval


def _build_synthetic_roznamcha(width=800, height=1000, add_scratchpad=True, add_stacked_dates=False):
    """Creates a synthetic 4-column Roznamcha image with red vertical borders and blue rulings."""
    img = Image.new("RGB", (width, height), (235, 238, 244))
    draw = ImageDraw.Draw(img)

    # Top red printed header
    draw.rectangle([20, 120, width - 20, 210], outline=(185, 50, 50), width=3)
    draw.line([(20, 165), (width - 20, 165)], fill=(185, 50, 50), width=2)

    # Vertical red column dividers: amount_right=280, folio_right=350, desc_right=670
    for vx in (278, 282, 348, 352, 668, 672):
        draw.line([(vx, 120), (vx, height - 20)], fill=(185, 55, 55), width=2)

    # Horizontal blue rulings every 52px
    for y in range(260, height - 40, 52):
        draw.line([(20, y), (width - 20, y)], fill=(125, 140, 175), width=2)

    # Draw normal amounts on left
    for idx, y in enumerate(range(265, 620, 52)):
        draw.text((120, y + 12), f"{(idx + 1) * 1000}-", fill=(25, 35, 95))

    if add_stacked_dates:
        # Row-aligned genuine dates (1 per ruling band)
        for idx, y in enumerate([272, 324, 376, 428]):
            draw.text((685, y + 10), f"{18 + idx}-2-", fill=(25, 35, 95))

    if add_scratchpad:
        # Tightly stacked right-margin scratchpad math (< 0.55 * row pitch) + underline + total
        for sy, txt in [(590, "100000-"), (615, "30000-"), (640, "3700")]:
            draw.text((685, sy), txt, fill=(20, 30, 95))
        draw.line([(682, 658), (765, 658)], fill=(20, 30, 95), width=2)
        draw.text((685, 666), "133700", fill=(20, 30, 95))

    return img


class TestFourPillars(unittest.TestCase):
    def test_margin_scratchpad_masking_preserves_dates_and_masks_math(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_math = os.path.join(tmp, "math_page.png")
            _build_synthetic_roznamcha(add_scratchpad=True, add_stacked_dates=True).save(p_math)

            res = lp.mask_margin_scratchpad(p_math, tmp)
            self.assertTrue(res["col_bounds"]["is_4col_roznamcha"])
            self.assertTrue(res["was_masked"], "Dense right-margin scratchpad block should be masked")
            self.assertGreaterEqual(len(res["masked_regions"]), 1)

            # Verify masked region covers the scratchpad Y range (580..690), NOT upper genuine dates (265..450)
            for mx1, my1, mx2, my2 in res["masked_regions"]:
                self.assertGreater(my1, 460, f"Masked box {my1}..{my2} touched genuine upper date zone!")

    def test_clean_dates_only_never_masked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_dates = os.path.join(tmp, "dates_only.png")
            _build_synthetic_roznamcha(add_scratchpad=False, add_stacked_dates=True).save(p_dates)
            res = lp.mask_margin_scratchpad(p_dates, tmp)
            self.assertFalse(res["was_masked"], "Row-aligned dates without scratchpad stacks must not be masked")

    def test_folio_crop_physically_excludes_description_border(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = _build_synthetic_roznamcha(add_scratchpad=False)
            col_bounds = lp.detect_vertical_columns(np.array(img))
            rulings, hdr = lp.detect_horizontal_rulings(np.array(img))
            crop_path = lp.extract_folio_crop_for_row(img, rulings, hdr, col_bounds, row_idx=1, total_rows=7, temp_dir=tmp)
            self.assertIsNotNone(crop_path)
            self.assertTrue(os.path.exists(crop_path))
            with Image.open(crop_path) as cimg:
                # Width before upscale is bounded strictly near (folio_right - amount_right + 12)
                raw_span = (col_bounds["folio_right"] - col_bounds["amount_right"]) + 12
                self.assertGreater(cimg.width, raw_span)
                self.assertLessEqual(cimg.width, raw_span * 4)

    def test_cot_think_aware_field_detector_and_parser(self):
        # Inside <think>...</think>: LogitsProcessor field detector MUST return '' (unconstrained)
        in_think = '<think>\nColumns L->R: Amount | Folio | Desc. {"رقم روپیہ (Amount Rs)": "not_yet'
        self.assertEqual(server._detect_active_json_field(in_think), "")

        # After </think> inside Amount JSON field: returns 'amount'
        in_amt = '<think>10+20=30</think>\n{"entries": [{"رقم روپیہ (Amount Rs)": "12'
        self.assertEqual(server._detect_active_json_field(in_amt), "amount")

        # Inside Folio JSON field after </think>: returns 'folio'
        in_fol = '<think>ok</think>\n{"entries": [{"رقم روپیہ (Amount Rs)": "200", "صفحہ (Folio)": "2'
        self.assertEqual(server._detect_active_json_field(in_fol), "folio")

        # Partial desc value exposes word count for 4-word cell closure guard
        in_desc_4w = '{"entries": [{"تفصیل آمدن (Description / Particulars)": "ملک سلطان امیر امیر'
        f_k, f_v = server._detect_active_json_field_and_val(in_desc_4w)
        self.assertEqual(f_k, "desc")
        self.assertEqual(len(f_v.split()), 4)

        # Parser separates <think> cleanly into thinking_trace while returning clean entries
        raw = '<think>Block verified.</think>\n{"entries": [{"رقم روپیہ (Amount Rs)": "5000", "صفحہ (Folio)": "20", "تفصیل آمدن (Description / Particulars)": "آڑھت", "تاریخ (Date)": "26-3"}]}'
        parsed = server._parse_ledger_json(raw)
        self.assertEqual(parsed.get("thinking_trace"), "Block verified.")
        self.assertEqual(len(parsed["entries"]), 1)
        self.assertEqual(parsed["entries"][0]["صفحہ (Folio)"], "20")

    def test_reflexion_penalty_strict_ordering(self):
        bad_val = {"is_valid": False, "flagged_rows": [9, 10, 11], "row_results": [{"is_valid": False, "expected_value": 133652, "actual_value": 3000}]}
        better_val = {"is_valid": True, "flagged_rows": [], "row_results": [{"is_valid": True, "expected_value": 133652, "actual_value": 133652}]}
        self.assertLess(server._validation_penalty_tuple(better_val), server._validation_penalty_tuple(bad_val))

    def test_dataset_cot_synthesis_and_hard_negative_generator(self):
        entries = [
            {"رقم روپیہ (Amount Rs)": "100", "صفحہ (Folio)": "33", "تفصیل آمدن (Description / Particulars)": "کیش", "تاریخ (Date)": ""},
            {"رقم روپیہ (Amount Rs)": "200", "صفحہ (Folio)": "40", "تفصیل آمدن (Description / Particulars)": "آڑھت", "تاریخ (Date)": "26-3"},
            {"رقم روپیہ (Amount Rs)": "300", "صفحہ (Folio)": "", "تفصیل آمدن (Description / Particulars)": "", "تاریخ (Date)": ""},
        ]
        cot = ds_builder.synthesize_ledger_cot(entries, has_scratchpad_noise=True)
        self.assertTrue(cot.startswith("<think>") and cot.endswith("</think>"))
        self.assertIn("100+200 = 300", cot)

        with tempfile.TemporaryDirectory() as tmp:
            clean_p = os.path.join(tmp, "clean_page.png")
            _build_synthetic_roznamcha(add_scratchpad=False).save(clean_p)
            orig_aug_dir = ds_builder.AUG_IMAGES_DIR
            try:
                ds_builder.AUG_IMAGES_DIR = tmp
                variants = ds_builder.generate_hard_negative_variants(clean_p, "abcdef123456", aug_count=3)
                self.assertEqual(len(variants), 3)
                for vp, _ in variants:
                    self.assertTrue(os.path.exists(vp))
            finally:
                ds_builder.AUG_IMAGES_DIR = orig_aug_dir

    def test_golden_evaluator_scoring(self):
        gt = [
            ["", "کیش", "", "106723"],
            ["26-3", "آڑھت", "20", "200"],
            ["", "خرچ", "", "300"],
        ]
        pred = [
            ["", "کیش", "", "106723"],
            ["26-3", "آڑھت", "20", "200"],
            ["", "خرچ", "", "300"],
            ["", "", "", "133700"],
        ]
        m = golden_eval.score_page_prediction(pred, gt)
        self.assertEqual(m["amount_acc"], 1.0)
        self.assertEqual(m["folio_acc"], 1.0)
        self.assertEqual(m["bleed_rows"], 1)


if __name__ == "__main__":
    unittest.main()
