"""
segmentation_benchmark/layoutlm_engine.py
=============================================================================
Microsoft LayoutLMv3 Document Layout & Semantic Region Preprocessor Engine
Uses HuggingFace `nielsr/layoutlmv3-finetuned-funsd` (LayoutLMv3ForTokenClassification)
with OpenCV region proposals (`apply_ocr=False`) so handwritten Urdu ledgers
can be segmented without an external Tesseract dependency.
0 files saved to disk (in-memory Base64 data URLs).
=============================================================================
"""

import io
import time
import base64
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps

import torch_patch
import torch
from transformers import AutoProcessor, AutoModelForTokenClassification

MODEL_ID = "nielsr/layoutlmv3-finetuned-funsd"

_CACHED_LAYOUTLM_PROCESSOR: Optional[Any] = None
_CACHED_LAYOUTLM_MODEL: Optional[Any] = None
_CACHED_LAYOUTLM_DEVICE: Optional[str] = None


def get_cached_layoutlm(device: str = "cuda:0"):
    """Loads and caches LayoutLMv3 processor and token-classification model."""
    global _CACHED_LAYOUTLM_PROCESSOR, _CACHED_LAYOUTLM_MODEL, _CACHED_LAYOUTLM_DEVICE
    if (
        _CACHED_LAYOUTLM_PROCESSOR is None
        or _CACHED_LAYOUTLM_MODEL is None
        or _CACHED_LAYOUTLM_DEVICE != device
    ):
        _CACHED_LAYOUTLM_PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID, apply_ocr=False)
        _CACHED_LAYOUTLM_MODEL = AutoModelForTokenClassification.from_pretrained(MODEL_ID).to(device)
        _CACHED_LAYOUTLM_MODEL.eval()
        _CACHED_LAYOUTLM_DEVICE = device
    return _CACHED_LAYOUTLM_PROCESSOR, _CACHED_LAYOUTLM_MODEL


def _propose_text_regions(canonical: Image.Image) -> List[Tuple[int, int, int, int]]:
    """
    Lightweight OpenCV region proposal extracting text clusters while ignoring
    full-page notebook ruling lines (used as spatial box inputs for LayoutLMv3).
    """
    img_np = np.array(canonical)
    h, w = img_np.shape[:2]
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Local background subtraction isolates ink even under phone shadows
    bg = cv2.medianBlur(gray, 31)
    ink = (cv2.subtract(bg, gray) > 28).astype(np.uint8) * 255

    # Remove long horizontal and vertical notebook rulings before grouping text regions
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1)))
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 10))))
    ink_clean = cv2.subtract(ink, cv2.bitwise_or(h_lines, v_lines))

    # Dilate horizontally to group connected Nastaliq ligatures/digits into word/phrase regions
    kx = max(12, int(round(w * 0.016)))
    ky = max(3, int(round(h * 0.003)))
    dilated = cv2.dilate(ink_clean, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)), iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_w = max(14, int(round(w * 0.012)))
    min_h = max(10, int(round(h * 0.007)))
    max_h = int(round(h * 0.14))

    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_w or bh < min_h or bh > max_h:
            continue
        if bw > w * 0.90 and bh < int(h * 0.02):
            continue
        boxes.append((x, y, x + bw, y + bh))

    # Sort top-to-bottom, right-to-left (reading order for Urdu ledgers)
    row_bucket = max(16, int(round(h * 0.015)))
    boxes.sort(key=lambda b: (b[1] // row_bucket, -b[2]))
    return boxes[:120]


class LayoutLMPreprocessor:
    """
    LayoutLMv3 multimodal Transformer preprocessor.
    Combines ViT visual patches with 2D spatial layout embeddings to classify
    and segment document regions into HEADER, QUESTION (key), ANSWER (value), and OTHER.
    """

    def __init__(self, device: Optional[str] = None):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def segment_image(self, image_input: Any, source_filename: str = "") -> Dict[str, Any]:
        t0 = time.time()

        if isinstance(image_input, str):
            with Image.open(image_input) as raw_img:
                canonical = ImageOps.exif_transpose(raw_img)
                if canonical is None:
                    canonical = raw_img
                canonical = canonical.convert("RGB")
        else:
            canonical = ImageOps.exif_transpose(image_input)
            if canonical is None:
                canonical = image_input
            canonical = canonical.convert("RGB")

        orig_w, orig_h = canonical.size
        candidate_boxes = _propose_text_regions(canonical)
        if not candidate_boxes:
            candidate_boxes = [(0, 0, orig_w, orig_h)]

        processor, model = get_cached_layoutlm(self.device)

        # Normalize coordinates to LayoutLMv3 [0..1000] space
        norm_boxes = [
            [
                max(0, min(1000, int(round(x1 * 1000.0 / orig_w)))),
                max(0, min(1000, int(round(y1 * 1000.0 / orig_h)))),
                max(0, min(1000, int(round(x2 * 1000.0 / orig_w)))),
                max(0, min(1000, int(round(y2 * 1000.0 / orig_h)))),
            ]
            for (x1, y1, x2, y2) in candidate_boxes
        ]
        # Token placeholders paired 1:1 with bounding boxes (`apply_ocr=False`)
        region_tokens = [f"seg_{i}" for i in range(len(norm_boxes))]

        encoding = processor(
            canonical,
            region_tokens,
            boxes=norm_boxes,
            is_split_into_words=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)
        if "bbox" not in encoding or encoding["bbox"].ndim != 3:
            encoding["bbox"] = torch.tensor(
                [[[0, 0, 0, 0] if wid is None else norm_boxes[wid] for wid in word_ids]],
                dtype=torch.long,
            )
        inputs = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits[0], dim=-1)
            pred_ids = probs.argmax(dim=-1).tolist()
            pred_scores = probs.max(dim=-1).values.tolist()

        # Map subword predictions back to each proposed region box
        id2label = getattr(model.config, "id2label", {}) or {}
        region_preds: Dict[int, Tuple[str, float]] = {}
        for tok_idx, wid in enumerate(word_ids):
            if wid is None or wid in region_preds:
                continue
            raw_lbl = str(id2label.get(pred_ids[tok_idx], "O"))
            clean_lbl = raw_lbl.replace("B-", "").replace("I-", "").lower()
            if clean_lbl == "o":
                clean_lbl = "other"
            region_preds[wid] = (clean_lbl, float(pred_scores[tok_idx]))

        extracted_lines: List[Dict[str, Any]] = []
        category_counts: Dict[str, int] = {}

        for idx, (x1, y1, x2, y2) in enumerate(candidate_boxes):
            cat, conf = region_preds.get(idx, ("other", 0.0))
            category_counts[cat] = category_counts.get(cat, 0) + 1

            crop_b64 = ""
            try:
                crop_img = canonical.crop((x1, y1, x2, y2))
                crop_buf = io.BytesIO()
                crop_img.save(crop_buf, format="JPEG", quality=90)
                crop_b64 = "data:image/jpeg;base64," + base64.b64encode(crop_buf.getvalue()).decode("ascii")
            except Exception:
                crop_b64 = ""

            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            extracted_lines.append({
                "line_idx": idx,
                "id": f"layoutlm_reg_{idx}",
                "label": f"LayoutLM #{idx + 1} ({cat})",
                "category": cat,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
                "x": x1,
                "y": y1,
                "width": bw,
                "height": bh,
                "baseline": [[x1, y2], [x2, y2]],
                "baseline_points_count": 2,
                "boundary": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "boundary_points_count": 4,
                "tags": [cat, f"conf_{round(conf, 2)}"],
                "crop_data_url": crop_b64,
            })

        elapsed = time.time() - t0
        full_buf = io.BytesIO()
        canonical.save(full_buf, format="JPEG", quality=90)
        full_b64 = "data:image/jpeg;base64," + base64.b64encode(full_buf.getvalue()).decode("ascii")

        return {
            "status": "success",
            "mode": "layoutlm",
            "engine": "Microsoft LayoutLMv3",
            "model_name": MODEL_ID,
            "source_filename": source_filename,
            "dimensions": {"width": orig_w, "height": orig_h},
            "device": self.device,
            "latency_seconds": round(elapsed, 3),
            "total_lines": len(extracted_lines),
            "line_count": len(extracted_lines),
            "category_counts": category_counts,
            "lines": extracted_lines,
            "image_data_url": full_b64,
            "full_image_data_url": full_b64,
            "objective": "Classify and segment document regions via 2D spatial + ViT attention",
            "notes": (
                f"Detected {len(extracted_lines)} layout regions ({category_counts}) via LayoutLMv3 "
                f"on {self.device} in {elapsed:.2f}s (0 files saved to disk)."
            ),
        }
