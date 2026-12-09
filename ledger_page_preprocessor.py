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
from PIL import Image, ImageDraw, ImageFont, ImageOps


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

    # Detect printed red header band strictly near top of page (WB-compensated against paper tint)
    max_hdr_work_y = min(int(work_h * 0.38), int(work_w * 0.44))
    r, g, b = work_np[:, :, 0].astype(float), work_np[:, :, 1].astype(float), work_np[:, :, 2].astype(float)
    rg_diff = r - g
    rb_diff = r - b
    paper_rg = float(np.median(rg_diff))
    paper_rb = float(np.median(rb_diff))
    red_mask = (
        ((rg_diff - paper_rg) > 8.0) & ((rb_diff - paper_rb) > 8.0) & (r > 70)
    ).astype(np.uint8) * 255
    rh_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, work_w // 8), 1))
    rh_morph = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, rh_kern)
    row_proj = (rh_morph > 0).sum(axis=1)
    red_ys = [int(y) for y in np.where(row_proj > work_w * 0.28)[0] if y < max_hdr_work_y]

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

    # 2. Supplement with WB-compensated red-line projection (catches cool-lit faint red lines like 4.png)
    r, g, b = img_np[:, :, 0].astype(float), img_np[:, :, 1].astype(float), img_np[:, :, 2].astype(float)
    rg_diff = r - g
    rb_diff = r - b
    paper_rg = float(np.median(rg_diff))
    paper_rb = float(np.median(rb_diff))
    red_score = (((rg_diff - paper_rg) > 10.0) & ((rb_diff - paper_rb) > 10.0) & (r > 70)).astype(np.uint8) * 255
    v_red = cv2.morphologyEx(red_score, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12))))
    col_proj = (v_red > 0).sum(axis=0)
    red_xs = [int(x) for x in np.where(col_proj > h * 0.18)[0] if int(w * 0.12) < x < int(w * 0.94)]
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

    # Scale-invariant split check: never split normal 4:3 high-MP phone photos solely due to pixel height
    should_split = ((h / max(w, 1)) >= aspect_threshold) or (len(rulings) >= ruling_threshold)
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

    # Give 1-ruling overlap so a row sitting near the cut isn't clipped
    split_idx = rulings.index(split_y) if split_y in rulings else -1
    part1_bottom = rulings[split_idx + 1] + 6 if (split_idx != -1 and split_idx + 1 < len(rulings)) else min(h, split_y + 28)
    part2_top = max(0, (rulings[split_idx - 1] - 6) if (split_idx > 0) else (split_y - 28))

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


def _load_urdu_header_font(font_px: int) -> Any:
    """Loads an Urdu/Arabic TrueType font with HarfBuzz/RAQM shaping when available."""
    font_candidates = (
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Bold.ttf",
    )
    layout_engine = getattr(getattr(ImageFont, "Layout", None), "RAQM", None)
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                if layout_engine is not None:
                    return ImageFont.truetype(fp, size=font_px, layout_engine=layout_engine)
                return ImageFont.truetype(fp, size=font_px)
            except Exception:
                continue
    return ImageFont.load_default()


def stitch_synthetic_header_if_missing(
    image_path: str,
    temp_dir: str,
) -> Dict[str, Any]:
    """
    Prepends a pixel-aligned synthetic 4-column Urdu Roznamcha header
    ('رقم روپیہ' | 'صفحہ' | 'تفصیل آمدن' | 'تاریخ') above headerless/cropped
    mid-page photos so the VLM stays anchored to Column 1..4 boundaries
    without skipping Row 1 ('کیش') or shifting descriptions upward.
    """
    canonical = load_canonical_rgb(image_path)
    w, h = canonical.size
    img_np = np.array(canonical)
    rulings, header_bounds = detect_horizontal_rulings(img_np)
    col_bounds = detect_vertical_columns(img_np)

    if header_bounds is not None or not col_bounds.get("is_4col_roznamcha"):
        return {
            "stitched_path": image_path,
            "was_stitched": False,
            "header_height": 0,
            "col_bounds": col_bounds,
            "rulings": rulings,
            "header_bounds": header_bounds,
            "temp_paths": [],
        }

    x_amt = int(col_bounds["amount_right"])
    x_fol = int(col_bounds["folio_right"])
    x_desc = int(col_bounds["desc_right"])

    top_slice = img_np[:min(h, 80), :, :]
    paper_rgb = tuple(int(np.median(top_slice[:, :, c])) for c in range(3))
    red_rgb = (196, 84, 84)
    ink_rgb = (36, 38, 42)

    hdr_h = max(76, int(round(w * 0.11)))
    bar = Image.new("RGB", (w, hdr_h), paper_rgb)
    draw = ImageDraw.Draw(bar)

    line_w = max(2, int(round(w * 0.0025)))
    dbl_gap = max(4, int(round(w * 0.006)))
    y_top = max(4, int(round(hdr_h * 0.10)))
    y_bot = min(hdr_h - dbl_gap - line_w - 2, int(round(hdr_h * 0.88)))

    for base_y in (y_top, y_bot):
        draw.line([(0, base_y), (w, base_y)], fill=red_rgb, width=line_w)
        draw.line([(0, base_y + dbl_gap), (w, base_y + dbl_gap)], fill=red_rgb, width=line_w)

    for vx in (x_amt, x_fol, x_desc):
        vx_l = max(1, vx - dbl_gap // 2)
        vx_r = min(w - 2, vx + dbl_gap // 2)
        draw.line([(vx_l, y_top), (vx_l, hdr_h)], fill=red_rgb, width=line_w)
        draw.line([(vx_r, y_top), (vx_r, hdr_h)], fill=red_rgb, width=line_w)

    cy = int(round((y_top + dbl_gap + y_bot) * 0.5))
    font_lg = _load_urdu_header_font(max(18, int(round(hdr_h * 0.34))))
    font_sm = _load_urdu_header_font(max(14, int(round(hdr_h * 0.25))))
    col_specs = [
        (0, x_amt, "رقم روپیہ", font_lg),
        (x_amt, x_fol, "صفحہ", font_sm),
        (x_fol, x_desc, "تفصیل آمدن", font_lg),
        (x_desc, w, "تاریخ", font_lg),
    ]
    for cx1, cx2, label, fnt in col_specs:
        if cx2 <= cx1 + 12:
            continue
        cx = int(round((cx1 + cx2) * 0.5))
        try:
            draw.text((cx, cy), label, fill=ink_rgb, font=fnt, anchor="mm")
        except Exception:
            draw.text((max(cx1 + 4, cx - 24), max(4, cy - 10)), label, fill=ink_rgb, font=fnt)

    stitched = Image.new("RGB", (w, hdr_h + h), paper_rgb)
    stitched.paste(bar, (0, 0))
    stitched.paste(canonical, (0, hdr_h))

    out_path = os.path.join(temp_dir, f"stitched_hdr_{uuid.uuid4().hex[:8]}.png")
    stitched.save(out_path, format="PNG")

    stitched_np = np.array(stitched)
    new_rulings, new_header_bounds = detect_horizontal_rulings(stitched_np)
    new_col_bounds = detect_vertical_columns(stitched_np)
    return {
        "stitched_path": out_path,
        "was_stitched": True,
        "header_height": hdr_h,
        "col_bounds": new_col_bounds,
        "rulings": new_rulings,
        "header_bounds": new_header_bounds,
        "temp_paths": [out_path],
    }


def compute_active_row_bands(
    canonical_img: Image.Image,
    rulings: List[int],
    header_bounds: Optional[Tuple[int, int]],
    col_bounds: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, int]]:
    """
    Computes ruling-aligned (y1, y2) row bands containing real pen ink strictly
    inside the leftmost Rupee ('رقم روپیہ') zone after suppressing horizontal
    notebook rulings, skipping empty ruled bands and centered top date headers.
    """
    w, h = canonical_img.size
    img_np = np.array(canonical_img)
    if col_bounds is None:
        col_bounds = detect_vertical_columns(img_np)

    body_top = (header_bounds[1] - int(h * 0.005)) if header_bounds else 0
    body_rulings = [y for y in rulings if y >= body_top]
    if header_bounds and (not body_rulings or body_rulings[0] - header_bounds[1] > int(w * 0.025)):
        body_rulings = [max(0, header_bounds[1] - int(w * 0.008))] + body_rulings
    elif not header_bounds and body_rulings and body_rulings[0] > int(w * 0.06):
        body_rulings = [0] + body_rulings
    if not body_rulings or h - body_rulings[-1] > int(w * 0.025):
        body_rulings = body_rulings + [h]
    body_rulings = _subdivide_missing_rulings(body_rulings, h)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 31)
    raw_ink = (cv2.subtract(bg, gray) > 40).astype(np.uint8) * 255
    h_rules = cv2.morphologyEx(
        raw_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 12), 1))
    )
    ink = (raw_ink > 0) & (cv2.dilate(h_rules, np.ones((3, 1), np.uint8), iterations=1) == 0)

    amt_x1 = max(2, int(round(w * 0.07)))
    if col_bounds and col_bounds.get("is_4col_roznamcha"):
        # Exclude rightmost پیسہ divider (~7.5% inside amount_right) so vertical line tilt never fakes row ink
        amt_x2 = min(w - 2, max(amt_x1 + 12, int(round(col_bounds["amount_right"] - w * 0.075))))
    else:
        amt_x2 = min(w - 2, max(amt_x1 + 12, int(round(w * 0.36))))

    active_bands: List[Tuple[int, int]] = []
    for i in range(len(body_rulings) - 1):
        ry1, ry2 = body_rulings[i], body_rulings[i + 1]
        rh = ry2 - ry1
        if rh < int(w * 0.018):
            continue
        iy1 = min(h - 2, int(round(ry1 + rh * 0.20)))
        iy2 = max(iy1 + 2, int(round(ry2 - rh * 0.16)))
        if iy2 > iy1 and amt_x2 > amt_x1 and float(ink[iy1:iy2, amt_x1:amt_x2].mean()) > 0.006:
            active_bands.append((ry1, ry2))
    return active_bands


def _resolve_row_band_y(
    w: int,
    h: int,
    header_bounds: Optional[Tuple[int, int]],
    row_idx: int,
    total_rows: int,
    active_bands: List[Tuple[int, int]],
    strict_align: bool = False,
) -> Optional[Tuple[int, int]]:
    """Maps a logical table row index to (y1, y2) pixel coordinates."""
    if total_rows > 0 and len(active_bands) == total_rows and 0 <= row_idx < total_rows:
        return active_bands[row_idx]
    if strict_align:
        # When counts differ slightly, trust only top/bottom endpoints; skip shifted middle rows
        if len(active_bands) >= 4 and total_rows >= 4 and abs(len(active_bands) - total_rows) <= 2:
            if row_idx == 0:
                return active_bands[0]
            if row_idx >= total_rows - 2:
                anchored = len(active_bands) - (total_rows - row_idx)
                if 0 <= anchored < len(active_bands):
                    return active_bands[anchored]
        return None
    if len(active_bands) > 0 and row_idx < len(active_bands) and abs(len(active_bands) - total_rows) <= max(4, total_rows // 3):
        return active_bands[row_idx]
    if len(active_bands) >= 2:
        span_top = active_bands[0][0]
        span_bot = active_bands[-1][1]
        step = (span_bot - span_top) / max(1, total_rows)
        return int(span_top + row_idx * step), int(span_top + (row_idx + 1) * step)
    body_top = header_bounds[1] if header_bounds else int(h * 0.12)
    step = (int(h * 0.96) - body_top) / max(1, total_rows)
    return int(body_top + row_idx * step), int(body_top + (row_idx + 1) * step)


def extract_full_row_crop_for_row(
    canonical_img: Image.Image,
    rulings: List[int],
    header_bounds: Optional[Tuple[int, int]],
    row_idx: int,
    total_rows: int,
    temp_dir: str,
    active_bands: Optional[List[Tuple[int, int]]] = None,
    col_bounds: Optional[Dict[str, Any]] = None,
    strict_align: bool = False,
) -> Optional[str]:
    """
    Extracts a high-resolution FULL-WIDTH horizontal row strip (0..W) for a flagged
    row index using Rupee-zone ink-active ruling bands (returning None when
    strict_align=True and middle indices are ambiguous).
    """
    w, h = canonical_img.size
    if active_bands is None:
        active_bands = compute_active_row_bands(canonical_img, rulings, header_bounds, col_bounds=col_bounds)

    band = _resolve_row_band_y(
        w, h, header_bounds, row_idx, total_rows, active_bands, strict_align=strict_align
    )
    if band is None:
        return None
    y1, y2 = band
    row_h = max(12, y2 - y1)
    pad_y = max(6, int(round(row_h * 0.12)))
    crop_y1 = max(0, y1 - pad_y)
    crop_y2 = min(h, y2 + pad_y)
    if crop_y2 <= crop_y1 + 6:
        return None

    crop = canonical_img.crop((0, crop_y1, w, crop_y2))
    if crop.height < 112:
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)

    out_path = os.path.join(temp_dir, f"row_strip_{row_idx}_{uuid.uuid4().hex[:6]}.png")
    crop.save(out_path, format="PNG")
    return out_path


def extract_folio_crop_for_row(
    canonical_img: Image.Image,
    rulings: List[int],
    header_bounds: Optional[Tuple[int, int]],
    col_bounds: Dict[str, Any],
    row_idx: int,
    total_rows: int,
    temp_dir: str,
    active_bands: Optional[List[Tuple[int, int]]] = None,
) -> Optional[str]:
    """
    Extracts a high-resolution crop tightly bounded by the vertical red lines of the
    narrow 'صفحہ' (Folio) column so neighboring Description numbers (e.g. '87') are
    physically excluded while slashed folio numerals ('20/', '40/') remain crisp.
    """
    if not col_bounds.get("is_4col_roznamcha"):
        return None
    w, h = canonical_img.size
    if active_bands is None:
        active_bands = compute_active_row_bands(canonical_img, rulings, header_bounds)

    y1, y2 = _resolve_row_band_y(w, h, header_bounds, row_idx, total_rows, active_bands)
    row_h = max(12, y2 - y1)
    pad_y = 2
    crop_y1 = max(0, y1 - pad_y)
    crop_y2 = min(h, y2 + pad_y)

    # Slight 6px margin keeps the red vertical walls visible as hard anchors without nearby Urdu numbers
    crop_x1 = max(0, int(col_bounds["amount_right"]) - 6)
    crop_x2 = min(w, int(col_bounds["folio_right"]) + 6)
    if crop_y2 <= crop_y1 + 6 or crop_x2 <= crop_x1 + 10:
        return None

    crop = canonical_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    scale = 3 if crop.height < 100 else 2
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)

    out_path = os.path.join(temp_dir, f"folio_strip_{row_idx}_{uuid.uuid4().hex[:6]}.png")
    crop.save(out_path, format="PNG")
    return out_path


def mask_margin_scratchpad(
    image_path: str,
    temp_dir: str,
) -> Dict[str, Any]:
    """
    Pre-ViT Spatial Filter for 4-column Roznamcha ledgers:
    Detects multi-line rough scratchpad calculation stacks inside the right-hand
    'تاریخ' margin (dense stacked pen numbers spanning < 0.72 * row_pitch per item
    or closed by a column-local sum underline), while strictly preserving genuine
    row-aligned dates (e.g. '26-3-', '18-2') and '//' ditto marks.
    Masks only confirmed scratchpad blocks with the local median paper color.
    """
    canonical = load_canonical_rgb(image_path)
    w, h = canonical.size
    img_np = np.array(canonical)
    rulings, header_bounds = detect_horizontal_rulings(img_np)
    col_bounds = detect_vertical_columns(img_np)

    if not col_bounds.get("is_4col_roznamcha") or len(rulings) < 4:
        return {
            "masked_path": image_path,
            "was_masked": False,
            "masked_regions": [],
            "col_bounds": col_bounds,
            "rulings": rulings,
            "header_bounds": header_bounds,
            "temp_paths": [],
        }

    desc_right = int(col_bounds["desc_right"])
    dx1 = desc_right + 10
    dx2 = w - 4
    mw = dx2 - dx1
    if mw < 36:
        return {
            "masked_path": image_path,
            "was_masked": False,
            "masked_regions": [],
            "col_bounds": col_bounds,
            "rulings": rulings,
            "header_bounds": header_bounds,
            "temp_paths": [],
        }

    body_y = (header_bounds[1] + 4) if header_bounds else (rulings[0] + 4 if rulings else int(h * 0.25))
    body_r = [y for y in rulings if y >= body_y]
    gaps = [body_r[i + 1] - body_r[i] for i in range(len(body_r) - 1) if 18 <= (body_r[i + 1] - body_r[i]) <= h * 0.12]
    med_row_h = float(np.median(gaps)) if gaps else max(32.0, h * 0.045)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 31)
    diff = cv2.subtract(bg, gray)
    roi_diff = diff[:, dx1:dx2]

    # Isolate dark pen strokes (ignoring fainter blue/gray notebook rulings)
    pen = (roi_diff > 52).astype(np.uint8) * 255
    sub = pen[body_y:, :]

    # Detect page-wide ruling slivers vs local underline bars
    row_cnt = (sub > 0).sum(axis=1)
    active = np.where(row_cnt >= 3)[0]
    raw_lines: List[List[int]] = []
    for y in active:
        if not raw_lines or y - raw_lines[-1][1] > 4:
            raw_lines.append([int(y), int(y)])
        else:
            raw_lines[-1][1] = int(y)

    # Filter out thin notebook ruling residue spanning almost the whole margin width cleanly
    pen_lines: List[Dict[str, Any]] = []
    for ry1, ry2 in raw_lines:
        lh = ry2 - ry1 + 1
        band = sub[ry1:ry2 + 1, :]
        xs = np.where(band.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue
        cw = int(xs[-1] - xs[0] + 1)
        ink = int((band > 0).sum())
        avg_thick = ink / max(1.0, float(cw))
        is_notebook_rule = (cw >= mw * 0.78) and (lh <= max(7, int(med_row_h * 0.18))) and (avg_thick <= 3.6)
        is_local_underline = (mw * 0.24 <= cw <= mw * 0.92) and (lh <= max(7, int(med_row_h * 0.18))) and not is_notebook_rule
        if is_notebook_rule:
            continue
        pen_lines.append({
            "y1": body_y + ry1,
            "y2": body_y + ry2,
            "x1": int(xs[0]),
            "x2": int(xs[-1]),
            "cw": cw,
            "lh": lh,
            "ink": ink,
            "is_underline": is_local_underline,
        })

    # Cluster tightly stacked scratchpad lines (tighter than normal row pitch ~0.40 * med_row_h)
    tight_gap = max(10, int(round(med_row_h * 0.40)))
    total_gap = max(14, int(round(med_row_h * 0.58)))
    clusters: List[List[Dict[str, Any]]] = []
    for pl in pen_lines:
        if not clusters:
            clusters.append([pl])
            continue
        cur = clusters[-1]
        gap = pl["y1"] - cur[-1]["y2"]
        if gap <= tight_gap:
            cur.append(pl)
        elif len(cur) >= 3 and gap <= total_gap and pl["cw"] >= mw * 0.40 and not pl["is_underline"]:
            # Capture trailing sum total written directly beneath an underline/ruling bar (e.g. 133700)
            cur.append(pl)
        else:
            clusters.append([pl])

    # Compute local paper median color inside the margin for clean neutral fill
    out_np = img_np.copy()
    masked_regions: List[Tuple[int, int, int, int]] = []

    def _mask_y_span(y_top_val: int, y_bot_val: int) -> None:
        my1 = max(body_y, y_top_val - 6)
        my2 = min(h - 2, y_bot_val + 6)
        mx1 = max(desc_right + 6, dx1 - 2)
        mx2 = min(w - 2, dx2 + 2)
        patch = out_np[my1:my2, mx1:mx2]
        if patch.size == 0:
            return
        paper_rgb = np.percentile(patch.reshape(-1, 3), 80, axis=0).astype(np.uint8)
        out_np[my1:my2, mx1:mx2] = paper_rgb
        masked_regions.append((mx1, my1, mx2, my2))

    for cl in clusters:
        if len(cl) < 3:
            continue
        y_top = cl[0]["y1"]
        y_bot = cl[-1]["y2"]
        span_h = y_bot - y_top + 1
        cws = [c["cw"] for c in cl if not c["is_underline"]]
        if not cws:
            continue
        med_cw = float(np.median(cws))
        has_underline = any(c["is_underline"] for c in cl)
        # Never touch ditto '//' columns (very narrow width < 28% of margin)
        if med_cw < mw * 0.28:
            continue
        # Count stacked sub-lines vs notebook rows: scratchpads pack multiple lines tighter than row pitch
        avg_pitch = span_h / max(1, len(cl) - 1)
        is_dense_stack = (span_h >= 1.40 * med_row_h) and (avg_pitch <= 0.78 * med_row_h)
        is_underlined_stack = has_underline and (len(cl) >= 3) and (med_cw >= mw * 0.32)
        if is_dense_stack or is_underlined_stack:
            _mask_y_span(y_top, y_bot)

    # Underline-anchored rule for 1-per-ruling scratchpads (e.g. 100000 / 22000 / 4900 / ____ / 126900)
    for idx_u, u in enumerate(pen_lines):
        if not u["is_underline"]:
            continue
        above_contig: List[Dict[str, Any]] = []
        ref_y1 = u["y1"]
        for cand in reversed(pen_lines[:idx_u]):
            if cand["is_underline"]:
                break
            gap_up = ref_y1 - cand["y2"]
            if gap_up > 1.45 * med_row_h:
                break
            if cand["cw"] < mw * 0.28:
                continue
            if cand["x2"] <= u["x1"] or cand["x1"] >= u["x2"]:
                continue
            above_contig.append(cand)
            ref_y1 = cand["y1"]
        below_tot: Optional[Dict[str, Any]] = None
        for cand in pen_lines[idx_u + 1:]:
            if cand["is_underline"]:
                continue
            gap_dn = cand["y1"] - u["y2"]
            if gap_dn > 1.35 * med_row_h:
                break
            if cand["cw"] >= mw * 0.32 and cand["x2"] > u["x1"] and cand["x1"] < u["x2"]:
                below_tot = cand
                break
        if len(above_contig) >= 2 and below_tot is not None:
            stack_cws = [p["cw"] for p in above_contig] + [below_tot["cw"]]
            if float(np.median(stack_cws)) >= mw * 0.32:
                span_top = above_contig[-1]["y1"]
                span_bot = below_tot["y2"]
                already_covered = any(my1 <= span_top + 10 and my2 >= span_bot - 10 for _, my1, _, my2 in masked_regions)
                if not already_covered:
                    _mask_y_span(span_top, span_bot)

    if not masked_regions:
        return {
            "masked_path": image_path,
            "was_masked": False,
            "masked_regions": [],
            "col_bounds": col_bounds,
            "rulings": rulings,
            "header_bounds": header_bounds,
            "temp_paths": [],
        }

    out_path = os.path.join(temp_dir, f"masked_margin_{uuid.uuid4().hex[:8]}.png")
    Image.fromarray(out_np).save(out_path, format="PNG")
    return {
        "masked_path": out_path,
        "was_masked": True,
        "masked_regions": masked_regions,
        "col_bounds": col_bounds,
        "rulings": rulings,
        "header_bounds": header_bounds,
        "temp_paths": [out_path],
    }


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
