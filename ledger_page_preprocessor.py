"""
ledger_page_preprocessor.py
=============================================================================
OpenCV-based structural preprocessor for handwritten Urdu ledger pages:
1. Horizontal ruling detection & top column-header strip localization.
2. Vertical red-line column boundary detection (Amount | Folio | Description | Date).
3. Ruling-aligned auto-splitting for tall/dense ledger pages (>26 rulings or tall aspect),
   stitching the column-header strip onto Part 2.
4. High-resolution Amount column crop extraction for targeted re-reading of
   flagged or oval-circled digits.
=============================================================================
"""

import os
import math
import uuid
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps


def load_canonical_rgb(image_path: str) -> Image.Image:
    """Loads image with EXIF orientation normalized to RGB."""
    with Image.open(image_path) as raw_img:
        transposed = ImageOps.exif_transpose(raw_img)
        if transposed is None:
            transposed = raw_img
        return transposed.convert("RGB")


def deskew_ledger_image(
    image_path: str,
    temp_dir: str,
    max_angle_deg: float = 6.0,
) -> Dict[str, Any]:
    """
    Estimates dominant horizontal ruling tilt via HoughLinesP on horizontal
    morphology and rotates the canonical page straight if |angle| >= 0.35 deg.
    Returns paths & metadata; caller cleans up temp_paths.
    """
    canonical = load_canonical_rgb(image_path)
    w, h = canonical.size
    img_np = np.array(canonical)

    work_w = 640
    work_h = max(64, int(round(h * (work_w / float(w)))))
    work_np = cv2.resize(img_np, (work_w, work_h), interpolation=cv2.INTER_AREA if w > work_w else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(work_np, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    bw_d = cv2.dilate(bw, np.ones((2, 1), np.uint8), iterations=1)
    h_morph = cv2.morphologyEx(
        bw_d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, work_w // 24), 1))
    )

    lines = cv2.HoughLinesP(
        h_morph, 1, np.pi / 720.0, threshold=max(40, work_w // 8),
        minLineLength=max(60, work_w // 4), maxLineGap=25
    )

    angle_deg = 0.0
    if lines is not None and lines.size >= 4:
        angles = []
        weights = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dx) < 1e-3:
                continue
            deg = math.degrees(math.atan2(dy, dx))
            if abs(deg) <= max_angle_deg:
                angles.append(deg)
                weights.append(math.hypot(dx, dy))
        if angles:
            order = np.argsort(angles)
            sorted_a = np.array(angles)[order]
            sorted_w = np.array(weights)[order]
            cum_w = np.cumsum(sorted_w)
            med_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
            angle_deg = float(sorted_a[min(med_idx, len(sorted_a) - 1)])

    if abs(angle_deg) < 0.35:
        return {
            "deskewed_path": image_path,
            "was_deskewed": False,
            "angle_deg": round(angle_deg, 3),
            "temp_paths": [],
        }

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img_np, mat, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out_path = os.path.join(temp_dir, f"deskew_{uuid.uuid4().hex[:8]}.png")
    Image.fromarray(rotated).save(out_path, format="PNG")
    return {
        "deskewed_path": out_path,
        "was_deskewed": True,
        "angle_deg": round(angle_deg, 3),
        "temp_paths": [out_path],
    }


def detect_horizontal_rulings(img_np: np.ndarray) -> Tuple[List[int], Optional[Tuple[int, int]]]:
    """
    Scale-invariant horizontal notebook ruling & printed header detector.
    Operates on a width=480 working copy so curved/tilted lines on high-res
    tall scans (e.g., 1400x3252) never break under 1px morphology, then maps
    coordinates back to native image resolution.
    """
    h, w = img_np.shape[:2]
    work_w = 480
    scale_y = 1.0
    if w != work_w:
        work_h = max(64, int(round(h * (work_w / float(w)))))
        work_np = cv2.resize(img_np, (work_w, work_h), interpolation=cv2.INTER_AREA if w > work_w else cv2.INTER_LINEAR)
        scale_y = h / float(work_h)
    else:
        work_h = h
        work_np = img_np

    gray = cv2.cvtColor(work_np, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    # 2px vertical dilation tolerates slight camera tilt/page curvature across width
    bw_d = cv2.dilate(bw, np.ones((2, 1), np.uint8), iterations=1)

    horiz_len = max(15, work_w // 18)
    h_morph = cv2.morphologyEx(bw_d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1)))
    h_conn = cv2.dilate(h_morph, cv2.getStructuringElement(cv2.MORPH_RECT, (12, 1)), iterations=1)

    contours, _ = cv2.findContours(h_conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_line_w = int(work_w * 0.30)
    raw_ys = []
    for c in contours:
        _, y, cw, ch = cv2.boundingRect(c)
        if cw >= min_line_w:
            raw_ys.append(y + ch // 2)

    raw_ys.sort()
    work_rulings: List[int] = []
    for y in raw_ys:
        if not work_rulings or abs(y - work_rulings[-1]) >= 10:
            work_rulings.append(int(y))

    rulings = [int(round(y * scale_y)) for y in work_rulings]

    # Detect printed red header band strictly near top of page (bounded by width, not panoramic height!)
    max_hdr_work_y = min(int(work_h * 0.25), int(work_w * 0.34))
    r, g, b = work_np[:, :, 0].astype(int), work_np[:, :, 1].astype(int), work_np[:, :, 2].astype(int)
    red_mask = ((r - g > 8) & (r - b > 8) & (r > 70)).astype(np.uint8) * 255
    rh_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, work_w // 8), 1))
    rh_morph = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, rh_kern)
    row_proj = (rh_morph > 0).sum(axis=1)
    red_ys = [int(y) for y in np.where(row_proj > work_w * 0.25)[0] if y < max_hdr_work_y]

    header_bounds: Optional[Tuple[int, int]] = None
    if len(red_ys) >= 2 and (red_ys[-1] - red_ys[0]) >= max(22, int(work_w * 0.06)):
        header_top = max(0, int(round((red_ys[0] - 5) * scale_y)))
        header_bottom = min(h, int(round((red_ys[-1] + 5) * scale_y)))
        header_bounds = (header_top, header_bottom)

    return rulings, header_bounds


def _subdivide_missing_rulings(body_r: List[int], h: int) -> List[int]:
    """Interpolates missed faint/curved rulings using the page's median row spacing."""
    if len(body_r) < 3:
        return body_r
    gaps = [body_r[i + 1] - body_r[i] for i in range(len(body_r) - 1) if 14 < (body_r[i + 1] - body_r[i]) < h * 0.12]
    if not gaps:
        return body_r
    med_gap = float(np.median(gaps))
    if med_gap < 14:
        return body_r

    refined: List[int] = [body_r[0]]
    for i in range(len(body_r) - 1):
        y1, y2 = body_r[i], body_r[i + 1]
        span = y2 - y1
        if span > 1.65 * med_gap:
            k = max(2, min(12, int(round(span / med_gap))))
            for step in range(1, k):
                refined.append(int(round(y1 + (span * step) / k)))
        refined.append(y2)
    return refined


def detect_vertical_columns(img_np: np.ndarray) -> Dict[str, Any]:
    """
    Detects the vertical dividers separating Amount | Folio | Description | Date.
    Combines grayscale vertical line morphology with strict red-line projection.
    """
    h, w = img_np.shape[:2]

    def cluster_xs(xs: List[int], max_gap: int = 12, max_span: int = 20) -> List[int]:
        if not xs:
            return []
        clusters: List[List[int]] = []
        for x in sorted(set(xs)):
            if not clusters or (x - clusters[-1][-1] > max_gap) or (x - clusters[-1][0] > max_span):
                clusters.append([x])
            else:
                clusters[-1].append(x)
        return [int(round(sum(c) / len(c))) for c in clusters]

    # 1. Grayscale vertical ruling projection (primary — require full-column height >= 28%)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    v_gray = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 8))))
    g_proj = (v_gray > 0).sum(axis=0)
    gray_xs = [int(x) for x in np.where(g_proj > h * 0.28)[0] if int(w * 0.12) < x < int(w * 0.94)]
    centers = cluster_xs(gray_xs)

    # 2. Supplement with strict red-line projection (catches faint red lines missed by grayscale)
    r, g, b = img_np[:, :, 0].astype(int), img_np[:, :, 1].astype(int), img_np[:, :, 2].astype(int)
    red_score = ((r - g > 14) & (r - b > 14) & (r > 80)).astype(np.uint8) * 255
    v_red = cv2.morphologyEx(red_score, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12))))
    col_proj = (v_red > 0).sum(axis=0)
    red_xs = [int(x) for x in np.where(col_proj > h * 0.20)[0] if int(w * 0.12) < x < int(w * 0.94)]
    for rx in cluster_xs(red_xs):
        if all(abs(rx - c) > 16 for c in centers):
            centers.append(rx)
    centers.sort()

    date_cands = [x for x in centers if int(w * 0.68) <= x <= int(w * 0.92)]
    folio_cands = [x for x in centers if int(w * 0.26) <= x <= int(w * 0.50)]

    # Look for a pair of lines ~3.5-14% width apart for the narrow Folio column (صفحہ)
    folio_pair = None
    for i in range(len(folio_cands)):
        for j in range(i + 1, len(folio_cands)):
            gap = folio_cands[j] - folio_cands[i]
            if int(w * 0.035) <= gap <= int(w * 0.14):
                folio_pair = (folio_cands[i], folio_cands[j])

    is_4col = bool(date_cands and folio_pair)
    amount_right = folio_pair[0] if folio_pair else int(w * 0.33)
    folio_right = folio_pair[1] if folio_pair else int(w * 0.42)
    desc_right = date_cands[-1] if date_cands else int(w * 0.82)

    return {
        "is_4col_roznamcha": is_4col,
        "amount_left": 0,
        "amount_right": amount_right,
        "folio_right": folio_right,
        "desc_right": desc_right,
        "detected_centers": centers,
        "page_width": w,
        "page_height": h,
    }


def split_tall_ledger_image(
    image_path: str,
    temp_dir: str,
    height_threshold: int = 1800,
    aspect_threshold: float = 1.75,
    ruling_threshold: int = 26,
) -> Dict[str, Any]:
    """
    Checks if a ledger image is tall/dense enough to benefit from ruling-aligned 2-part split.
    If triggered, cuts cleanly along a horizontal ruling near the middle (with 1-row overlap)
    and stitches the top column-header strip onto Part 2.
    """
    canonical = load_canonical_rgb(image_path)
    w, h = canonical.size
    img_np = np.array(canonical)
    rulings, header_bounds = detect_horizontal_rulings(img_np)
    col_bounds = detect_vertical_columns(img_np)

    should_split = (h > height_threshold) or ((h / max(w, 1)) >= aspect_threshold) or (len(rulings) >= ruling_threshold)
    if not should_split or len(rulings) < 6:
        return {
            "is_split": False,
            "width": w,
            "height": h,
            "rulings": rulings,
            "header_bounds": header_bounds,
            "col_bounds": col_bounds,
            "temp_paths": [],
        }

    # Find horizontal ruling closest to vertical midpoint (within 38%-62% of height)
    mid_target = h * 0.50
    mid_candidates = [y for y in rulings if int(h * 0.38) <= y <= int(h * 0.62)]
    if mid_candidates:
        split_y = min(mid_candidates, key=lambda y: abs(y - mid_target))
    else:
        split_y = int(mid_target)

    # Give 2-row overlap so boundary rows are never clipped and merge deduplication has strong anchors
    split_idx = rulings.index(split_y) if split_y in rulings else -1
    if split_idx != -1:
        p1_end_idx = min(len(rulings) - 1, split_idx + 1)
        p2_start_idx = max(0, split_idx - 2)
        part1_bottom = min(h, rulings[p1_end_idx] + 8)
        part2_top = max(0, rulings[p2_start_idx] - 8)
    else:
        part1_bottom = min(h, split_y + 40)
        part2_top = max(0, split_y - 60)

    part1_img = canonical.crop((0, 0, w, part1_bottom))
    part2_body = canonical.crop((0, part2_top, w, h))

    if header_bounds is not None:
        hdr_top, hdr_bot = header_bounds
        header_strip = canonical.crop((0, hdr_top, w, hdr_bot))
        stitched = Image.new("RGB", (w, header_strip.height + part2_body.height), (255, 255, 255))
        stitched.paste(header_strip, (0, 0))
        stitched.paste(part2_body, (0, header_strip.height))
        part2_img = stitched
    else:
        part2_img = part2_body

    uid = uuid.uuid4().hex[:8]
    p1_path = os.path.join(temp_dir, f"split_p1_{uid}.png")
    p2_path = os.path.join(temp_dir, f"split_p2_{uid}.png")
    part1_img.save(p1_path, format="PNG")
    part2_img.save(p2_path, format="PNG")

    return {
        "is_split": True,
        "width": w,
        "height": h,
        "split_y": split_y,
        "part1_bottom": part1_bottom,
        "part2_top": part2_top,
        "rulings": rulings,
        "header_bounds": header_bounds,
        "col_bounds": col_bounds,
        "part_paths": [p1_path, p2_path],
        "temp_paths": [p1_path, p2_path],
    }


def extract_amount_crop_for_row(
    canonical_img: Image.Image,
    rulings: List[int],
    header_bounds: Optional[Tuple[int, int]],
    col_bounds: Dict[str, int],
    row_idx: int,
    total_rows: int,
    temp_dir: str,
) -> Optional[str]:
    """
    Extracts a high-resolution crop of the Amount cell for a given row index
    using detected horizontal rulings and the Amount|Folio red-line boundary.
    """
    w, h = canonical_img.size
    body_top = header_bounds[1] if header_bounds else (rulings[0] if rulings else int(h * 0.12))
    body_rulings = [y for y in rulings if y > body_top + 8]

    if len(body_rulings) >= total_rows and row_idx < len(body_rulings):
        y1 = body_top if row_idx == 0 else body_rulings[row_idx - 1]
        y2 = body_rulings[row_idx]
    else:
        # Proportional fallback over body span
        body_bot = body_rulings[-1] if body_rulings else int(h * 0.96)
        step = (body_bot - body_top) / max(1, total_rows)
        y1 = int(body_top + row_idx * step)
        y2 = int(body_top + (row_idx + 1) * step)

    pad_y = 8
    crop_y1 = max(0, y1 - pad_y)
    crop_y2 = min(h, y2 + pad_y)
    crop_x2 = min(w, col_bounds["amount_right"] + 8)
    if crop_y2 <= crop_y1 + 6 or crop_x2 <= 20:
        return None

    crop = canonical_img.crop((0, crop_y1, crop_x2, crop_y2))
    # Upscale small crops 2x so circled digits are crisp for word-crop VLM
    if crop.height < 80:
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)

    out_path = os.path.join(temp_dir, f"amt_crop_{row_idx}_{uuid.uuid4().hex[:6]}.png")
    crop.save(out_path, format="PNG")
    return out_path


def extract_full_row_crop_for_row(
    canonical_img: Image.Image,
    rulings: List[int],
    header_bounds: Optional[Tuple[int, int]],
    row_idx: int,
    total_rows: int,
    temp_dir: str,
    active_bands: Optional[List[Tuple[int, int]]] = None,
) -> Optional[str]:
    """
    Extracts a high-resolution FULL-WIDTH horizontal row strip (0..W) for a flagged
    row index using ink-active ruling bands (skipping blank notebook lines at top/bottom)
    with proportional fallback.
    """
    w, h = canonical_img.size

    if active_bands is None:
        img_np = np.array(canonical_img)
        body_top = (header_bounds[1] - int(h * 0.005)) if header_bounds else 0
        body_rulings = [y for y in rulings if y >= body_top]
        if header_bounds and (not body_rulings or body_rulings[0] - header_bounds[1] > int(w * 0.025)):
            body_rulings = [max(0, header_bounds[1] - int(w * 0.008))] + body_rulings
        elif not header_bounds and body_rulings and body_rulings[0] > int(w * 0.06):
            body_rulings = [0] + body_rulings
        if not body_rulings or h - body_rulings[-1] > int(w * 0.025):
            body_rulings = body_rulings + [h]
        body_rulings = _subdivide_missing_rulings(body_rulings, h)

        # Shadow-immune ink mask across leftmost 42% (Amount/Folio zone) to skip empty ruled lines
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        bg = cv2.medianBlur(gray, 31)
        ink = cv2.subtract(bg, gray) > 36
        active_bands = []
        amt_x2 = int(w * 0.42)
        for i in range(len(body_rulings) - 1):
            ry1, ry2 = body_rulings[i], body_rulings[i + 1]
            rh = ry2 - ry1
            if rh < int(w * 0.018):
                continue
            iy1 = min(h - 2, int(round(ry1 + rh * 0.16)))
            iy2 = max(iy1 + 2, int(round(ry2 - rh * 0.14)))
            if float(ink[iy1:iy2, int(w * 0.04):amt_x2].mean()) > 0.014:
                active_bands.append((ry1, ry2))

    if len(active_bands) > 0 and row_idx < len(active_bands) and abs(len(active_bands) - total_rows) <= max(4, total_rows // 3):
        y1, y2 = active_bands[row_idx]
    elif len(active_bands) >= 2:
        # Proportional mapping across active span (top-of-first-ink to bottom-of-last-ink)
        span_top = active_bands[0][0]
        span_bot = active_bands[-1][1]
        step = (span_bot - span_top) / max(1, total_rows)
        y1 = int(span_top + row_idx * step)
        y2 = int(span_top + (row_idx + 1) * step)
    else:
        body_top = header_bounds[1] if header_bounds else int(h * 0.12)
        step = (int(h * 0.96) - body_top) / max(1, total_rows)
        y1 = int(body_top + row_idx * step)
        y2 = int(body_top + (row_idx + 1) * step)

    row_h = max(12, y2 - y1)
    pad_y = max(6, int(round(row_h * 0.12)))
    crop_y1 = max(0, y1 - pad_y)
    crop_y2 = min(h, y2 + pad_y)
    if crop_y2 <= crop_y1 + 6:
        return None

    crop = canonical_img.crop((0, crop_y1, w, crop_y2))
    if crop.height < 112:
        scale = 2
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)

    out_path = os.path.join(temp_dir, f"row_strip_{row_idx}_{uuid.uuid4().hex[:6]}.png")
    crop.save(out_path, format="PNG")
    return out_path


def _save_cell_crop(
    canonical_img: Image.Image,
    box: Tuple[int, int, int, int],
    out_path: str,
    min_height: int = 72
) -> str:
    """Crops box from canonical image and upscales cleanly if small."""
    w, h = canonical_img.size
    x1 = max(0, box[0])
    y1 = max(0, box[1])
    x2 = min(w, box[2])
    y2 = min(h, box[3])
    crop = canonical_img.crop((x1, y1, x2, y2))
    if crop.height < min_height and crop.height > 0:
        scale = max(2, int(math.ceil(min_height / crop.height))) if "math" in globals() else 2
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    crop.save(out_path, format="PNG")
    return out_path


def slice_roznamcha_grid(image_path: str, temp_dir: str) -> Dict[str, Any]:
    """
    Slices a 4-column Urdu Roznamcha ledger into physical ruling rows and isolated
    column crops (Amount | Folio | Description | Date) with shadow-immune ink gating.

    Returns {"is_grid": False, ...} if the page is not a 4-column Roznamcha layout
    (e.g., Bill Khata or unruled page), allowing clean fallback to full-page mode.
    """
    canonical = load_canonical_rgb(image_path)
    w, h = canonical.size
    img_np = np.array(canonical)

    rulings, header_bounds = detect_horizontal_rulings(img_np)
    col_bounds = detect_vertical_columns(img_np)

    if not col_bounds.get("is_4col_roznamcha") or len(rulings) < 6:
        return {
            "is_grid": False,
            "width": w,
            "height": h,
            "col_bounds": col_bounds,
            "rulings": rulings,
            "temp_paths": [],
        }

    # Build scale-invariant, shadow- & bleed-through-immune ink mask at width=768
    ink_w = 768
    ink_h = max(64, int(round(h * (ink_w / float(w)))))
    ink_im = cv2.resize(img_np, (ink_w, ink_h), interpolation=cv2.INTER_AREA if w > ink_w else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(ink_im, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 31)
    diff = cv2.subtract(bg, gray)
    # Threshold 38 rejects faint back-of-page bleed-through while keeping pen ink
    ink = (diff > 38).astype(np.uint8) * 255
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, ink_w // 18), 1)))
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, ink_h // 10))))
    ink_clean = cv2.subtract(ink, cv2.bitwise_or(h_lines, v_lines)) > 0
    sx = ink_w / float(w)
    sy = ink_h / float(h)

    body_start = (header_bounds[1] - int(h * 0.005)) if header_bounds else 0
    body_r = [y for y in rulings if y >= body_start]
    if header_bounds and (not body_r or body_r[0] - header_bounds[1] > int(w * 0.025)):
        body_r = [max(0, header_bounds[1] - int(w * 0.008))] + body_r
    elif not header_bounds and body_r and body_r[0] > int(w * 0.06):
        body_r = [0] + body_r
    if not body_r or h - body_r[-1] > int(w * 0.025):
        body_r = body_r + [h]

    body_r = _subdivide_missing_rulings(body_r, h)

    x_amt = col_bounds["amount_right"]
    x_fol = col_bounds["folio_right"]
    x_desc = col_bounds["desc_right"]

    uid = uuid.uuid4().hex[:8]
    temp_paths: List[str] = []

    # Optional page-title date strip above the printed red header box (e.g., 08-02-2018 or 24-03-)
    header_date_crop: Optional[str] = None
    if header_bounds and header_bounds[0] >= int(w * 0.04):
        hy1, hy2 = 0, header_bounds[0] + 4
        iky1, iky2 = 0, max(2, int(round(hy2 * sy)))
        if float(ink_clean[iky1:iky2, int(ink_w * 0.08):int(ink_w * 0.92)].mean()) > 0.006:
            hp = os.path.join(temp_dir, f"hdr_date_{uid}.png")
            _save_cell_crop(canonical, (int(w * 0.08), hy1, int(w * 0.92), hy2), hp, min_height=72)
            header_date_crop = hp
            temp_paths.append(hp)

    rows_meta: List[Dict[str, Any]] = []
    # Measure Amount ink strictly inside the Rupee area (left of the rupee|paisa line!)
    ik_amt_x1 = int(ink_w * 0.06)
    ik_amt_x2 = max(ik_amt_x1 + 12, int(round(x_amt * sx)) - int(ink_w * 0.055))
    ik_fol_x1 = int(round(x_amt * sx)) + 4
    ik_fol_x2 = max(ik_fol_x1 + 6, int(round(x_fol * sx)) - 4)
    ik_desc_x1 = int(round(x_fol * sx)) + 12
    ik_desc_x2 = max(ik_desc_x1 + 12, int(round(x_desc * sx)) - 10)
    ik_date_x1 = int(round(x_desc * sx)) + 6
    ik_date_x2 = max(ik_date_x1 + 10, int(ink_w * 0.98))

    for idx in range(len(body_r) - 1):
        ry1, ry2 = body_r[idx], body_r[idx + 1]
        rh = ry2 - ry1
        if rh < int(w * 0.018):
            continue

        iky1 = min(ink_h - 2, int(round((ry1 + rh * 0.16) * sy)))
        iky2 = max(iky1 + 2, int(round((ry2 - rh * 0.14) * sy)))

        amt_dens = float(ink_clean[iky1:iky2, ik_amt_x1:ik_amt_x2].mean())
        fol_dens = float(ink_clean[iky1:iky2, ik_fol_x1:ik_fol_x2].mean())
        desc_dens = float(ink_clean[iky1:iky2, ik_desc_x1:ik_desc_x2].mean())
        date_dens = float(ink_clean[iky1:iky2, ik_date_x1:ik_date_x2].mean())

        pad_y = max(2, int(round(rh * 0.08)))
        cy1 = max(0, ry1 - pad_y)
        cy2 = min(h, ry2 + pad_y)
        tight_y1 = max(0, ry1 + max(2, int(round(rh * 0.06))))
        tight_y2 = min(h, ry2 - max(2, int(round(rh * 0.06))))
        if tight_y2 <= tight_y1 + 6:
            tight_y1, tight_y2 = max(0, ry1), min(h, ry2)

        if amt_dens > 0.016:
            # Active transaction / subtotal / balance row
            row_entry: Dict[str, Any] = {
                "kind": "row",
                "ruling_idx": idx,
                "y1": ry1,
                "y2": ry2,
                "amt_dens": amt_dens,
                "desc_dens": desc_dens,
                "fol_dens": fol_dens,
                "date_dens": date_dens,
                "amount_crop": None,
                "folio_crop": None,
                "desc_crop": None,
                "date_crop": None,
            }

            amt_path = os.path.join(temp_dir, f"grid_amt_{uid}_{idx}.png")
            _save_cell_crop(canonical, (0, cy1, min(w, x_amt + int(w * 0.015)), cy2), amt_path, min_height=96)
            row_entry["amount_crop"] = amt_path
            temp_paths.append(amt_path)

            if fol_dens > 0.010 and (x_fol - x_amt) > 12:
                fol_path = os.path.join(temp_dir, f"grid_fol_{uid}_{idx}.png")
                _save_cell_crop(canonical, (max(0, x_amt - 3), tight_y1, min(w, x_fol + 3), tight_y2), fol_path, min_height=72)
                row_entry["folio_crop"] = fol_path
                temp_paths.append(fol_path)

            if desc_dens > 0.010 and (x_desc - x_fol) > 20:
                desc_path = os.path.join(temp_dir, f"grid_desc_{uid}_{idx}.png")
                _save_cell_crop(canonical, (max(0, x_fol + 2), tight_y1, min(w, x_desc - 2), tight_y2), desc_path, min_height=84)
                row_entry["desc_crop"] = desc_path
                temp_paths.append(desc_path)

            if date_dens > 0.010 and (w - x_desc) > 20:
                date_path = os.path.join(temp_dir, f"grid_date_{uid}_{idx}.png")
                _save_cell_crop(canonical, (max(0, x_desc - 3), tight_y1, w, tight_y2), date_path, min_height=72)
                row_entry["date_crop"] = date_path
                temp_paths.append(date_path)

            rows_meta.append(row_entry)

        elif desc_dens > 0.014 or date_dens > 0.016:
            # Empty Amount box, but ink in Desc/Date -> possible centered date header (e.g., 25-02-018, 01-04-)
            hdr_crop_path = os.path.join(temp_dir, f"grid_sechdr_{uid}_{idx}.png")
            _save_cell_crop(canonical, (max(0, x_fol), cy1, w, cy2), hdr_crop_path, min_height=72)
            temp_paths.append(hdr_crop_path)
            rows_meta.append({
                "kind": "section_header",
                "ruling_idx": idx,
                "y1": ry1,
                "y2": ry2,
                "header_crop": hdr_crop_path,
            })

    return {
        "is_grid": True,
        "width": w,
        "height": h,
        "col_bounds": col_bounds,
        "rulings": rulings,
        "header_bounds": header_bounds,
        "header_date_crop": header_date_crop,
        "items": rows_meta,
        "temp_paths": temp_paths,
    }
