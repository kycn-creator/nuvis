# -*- coding: utf-8 -*-
"""
Nüvis — Çok Sütunlu ve Otomatik Düzeltmeli Satır Dilimleyici (v2)
==================================================================
- Tarama eğriliğini (±10°) yatay projeksiyon keskinliği ile düzeltir (deskew).
- Siyah tarayıcı çerçevelerini güvenli biçimde kenarlardan kırpar.
- Tek satırlık görselleri metni kesmeden korur ve tek kutu olarak döndürür.
- Dikey projeksiyon profiliyle çok sütunlu sayfaları (gazete/dergi) ayırır.
- Osmanlıca okuma yönüne uygun olarak sütunları sağdan sola, satırları
  yukarıdan aşağıya sıralar.
- Kutu koordinatlarını, kırpılmış satırları ve numaralı önizlemeyi
  düzeltilmiş ana görsel ile birebir hizalı döndürür.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class SlicerResult:
    corrected_image: Image.Image
    annotated_image: Image.Image
    boxes: list[tuple[int, int, int, int]]
    crops: list[Image.Image]
    column_count: int
    skew_angle: float
    is_single_line: bool


def is_single_line_image(
    width: int,
    height: int,
    force_single_line: bool = False,
    force_full_page: bool = False,
) -> bool:
    """Tek satırlık veya düşük en-boy oranlı kırpılmış görselleri korur."""
    if force_single_line:
        return True
    if force_full_page:
        return False
    return height < 160 or (width / max(1, height)) > 3.2


def _binarize_for_layout(gray: np.ndarray) -> np.ndarray:
    """Metin piksellerini (mürekkep=255, arka plan=0) ikili maskeye çevirir."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    )


def remove_dark_borders(rgb: np.ndarray) -> np.ndarray:
    """
    Siyah tarayıcı çerçevesi / koyu kenar gürültülerini dört kenardan güvenli biçimde kırpar.
    Sayfa içeriğinin en az %70'inin korunmasını garanti eder.
    """
    h, w, _ = rgb.shape
    if h < 120 or w < 120:
        return rgb

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark_mask = gray < 65
    row_dark = dark_mask.mean(axis=1)
    row_mean = gray.mean(axis=1)
    col_dark = dark_mask.mean(axis=0)
    col_mean = gray.mean(axis=0)

    max_y_trim = int(h * 0.16)
    max_x_trim = int(w * 0.16)

    def _is_dark_band(dark_ratio: float, mean_val: float) -> bool:
        return bool(dark_ratio > 0.62 or mean_val < 75.0)

    top = 0
    while top < max_y_trim and _is_dark_band(float(row_dark[top]), float(row_mean[top])):
        top += 1

    bottom = h
    while (h - bottom) < max_y_trim and bottom > top + 1 and _is_dark_band(
        float(row_dark[bottom - 1]), float(row_mean[bottom - 1])
    ):
        bottom -= 1

    left = 0
    while left < max_x_trim and _is_dark_band(float(col_dark[left]), float(col_mean[left])):
        left += 1

    right = w
    while (w - right) < max_x_trim and right > left + 1 and _is_dark_band(
        float(col_dark[right - 1]), float(col_mean[right - 1])
    ):
        right -= 1

    # Kenar kırpıldıysa pürüzsüz geçiş için 2px içeri al
    if top > 0:
        top = min(top + 2, max_y_trim)
    if bottom < h:
        bottom = max(bottom - 2, h - max_y_trim)
    if left > 0:
        left = min(left + 2, max_x_trim)
    if right < w:
        right = max(right - 2, w - max_x_trim)

    if (bottom - top) < int(h * 0.68) or (right - left) < int(w * 0.68):
        return rgb
    if top == 0 and bottom == h and left == 0 and right == w:
        return rgb
    return rgb[top:bottom, left:right].copy()


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 10.0) -> float:
    """
    Yatay projeksiyon profilinin keskinliğini maksimize eden döndürme açısını
    [-max_angle, +max_angle] aralığında kaba + ince tarama ile bulur.
    """
    h, w = gray.shape
    if h < 120 or w < 120:
        return 0.0

    binary = (_binarize_for_layout(gray) > 0).astype(np.uint8)
    # Dış kenar artıklarının açı hesabını bozmaması için %10 kenarı maskele
    my = int(h * 0.10)
    mx = int(w * 0.10)
    if my > 0 and mx > 0 and (h - 2 * my) > 40 and (w - 2 * mx) > 40:
        binary[:my, :] = 0
        binary[h - my :, :] = 0
        binary[:, :mx] = 0
        binary[:, w - mx :] = 0

    if int(binary.sum()) < 100:
        return 0.0

    target_w = min(500, w)
    scale = target_w / float(w)
    scaled_h = max(64, int(round(h * scale)))
    scaled = cv2.resize(binary, (target_w, scaled_h), interpolation=cv2.INTER_NEAREST)
    center = (target_w / 2.0, scaled_h / 2.0)

    def _projection_score(angle: float) -> float:
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(
            scaled,
            mat,
            (target_w, scaled_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        proj = rot.sum(axis=1).astype(np.float64)
        return float(np.sum(np.diff(proj) ** 2))

    coarse_angles = np.arange(-max_angle, max_angle + 0.001, 1.0)
    best_coarse = float(max(coarse_angles, key=lambda a: _projection_score(float(a))))

    fine_start = max(-max_angle, best_coarse - 1.0)
    fine_end = min(max_angle, best_coarse + 1.0)
    fine_angles = np.arange(fine_start, fine_end + 0.001, 0.2)
    best_angle = float(max(fine_angles, key=lambda a: _projection_score(float(a))))

    if abs(best_angle) < 0.4:
        return 0.0
    return round(best_angle, 2)


def deskew_image(rgb: np.ndarray, angle: float) -> np.ndarray:
    """Sayfayı tespit edilen açı kadar döndürerek düzeltir."""
    if abs(angle) < 0.4:
        return rgb

    h, w, _ = rgb.shape
    cy0, cy1 = h // 10, max(h // 10 + 1, (9 * h) // 10)
    cx0, cx1 = w // 10, max(w // 10 + 1, (9 * w) // 10)
    center_patch = rgb[cy0:cy1, cx0:cx1]
    bg_vals = np.percentile(center_patch.reshape(-1, 3), 85, axis=0)
    bg_color = (int(bg_vals[0]), int(bg_vals[1]), int(bg_vals[2]))

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )


def detect_columns(binary: np.ndarray) -> list[tuple[int, int]]:
    """
    Dikey projeksiyon profiliyle belirgin sütun boşluklarını (gutter) tespit eder.
    Sütun aralıklarını Osmanlıca okuma yönüne göre SAĞDAN SOLA döndürür.
    """
    h, w = binary.shape
    y0 = int(h * 0.03)
    y1 = max(y0 + 1, int(h * 0.97))
    roi = (binary[y0:y1, :] > 0).astype(np.float32)
    roi_h = roi.shape[0]

    vproj = roi.sum(axis=0)
    active_xs = np.where(vproj > max(2.0, 0.01 * roi_h))[0]
    if len(active_xs) == 0:
        return [(0, w)]

    content_left = int(active_xs[0])
    content_right = int(active_xs[-1]) + 1
    content_w = content_right - content_left

    if content_w < 260 or h < 220:
        return [(0, w)]

    # Tekil mürekkep lekelerinin boşluğu bölmemesi için hafif yatay yumuşatma
    kernel = np.ones(5, dtype=np.float32) / 5.0
    vproj_smooth = np.convolve(vproj, kernel, mode="same")
    gutter_thresh = max(1.5, 0.004 * roi_h)

    inner_start = content_left + int(0.18 * content_w)
    inner_end = content_right - int(0.18 * content_w)
    if inner_end <= inner_start:
        return [(0, w)]

    min_gutter_w = max(12, int(0.02 * content_w))
    min_col_w = max(100, int(0.20 * content_w))
    min_active_rows = max(20, int(0.06 * roi_h))

    gutters: list[tuple[int, int]] = []
    run_start: int | None = None
    for x in range(inner_start, inner_end):
        if vproj_smooth[x] <= gutter_thresh:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None:
                if (x - run_start) >= min_gutter_w:
                    gutters.append((run_start, x))
                run_start = None
    if run_start is not None and (inner_end - run_start) >= min_gutter_w:
        gutters.append((run_start, inner_end))

    if not gutters:
        return [(0, w)]

    candidate_splits: list[int] = []
    prev_split = content_left
    for gs, ge in gutters:
        split_x = (gs + ge) // 2
        if (split_x - prev_split) < min_col_w or (content_right - split_x) < min_col_w:
            continue
        left_active_rows = int((roi[:, prev_split:gs].sum(axis=1) > 2).sum())
        right_active_rows = int((roi[:, ge:content_right].sum(axis=1) > 2).sum())
        if left_active_rows >= min_active_rows and right_active_rows >= min_active_rows:
            candidate_splits.append(split_x)
            prev_split = split_x

    if not candidate_splits:
        return [(0, w)]

    edges = [0] + candidate_splits + [w]
    columns = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    # Osmanlıca sağdan sola okunduğu için sütunları x1 değerine göre büyükten küçüğe sırala
    columns.sort(key=lambda col: col[0], reverse=True)
    return columns


def _segment_column_lines(
    col_thresh: np.ndarray, col_x1: int, col_x2: int, page_h: int
) -> list[tuple[int, int, int, int]]:
    """Tek bir sütun dilimi içindeki satırları yukarıdan aşağıya tespit eder."""
    col_w = col_x2 - col_x1
    kernel_w = max(18, col_w // 22)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(col_thresh, kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    raw_boxes: list[tuple[int, int, int, int]] = []
    min_w = max(24, int(col_w * 0.08))
    min_h = max(12, int(page_h * 0.012))

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bw < min_w or bh < min_h or area < 120:
            continue
        if bh > page_h * 0.6:
            continue
        raw_boxes.append((int(x), int(y), int(x + bw), int(y + bh)))

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda b: b[1])
    merged: list[list[int]] = []
    for box in raw_boxes:
        x1, y1, x2, y2 = box
        placed = False
        for m in merged:
            my1, my2 = m[1], m[3]
            overlap = min(y2, my2) - max(y1, my1)
            min_height = min(y2 - y1, my2 - my1)
            if overlap > 0.45 * min_height:
                m[0] = min(m[0], x1)
                m[1] = min(m[1], y1)
                m[2] = max(m[2], x2)
                m[3] = max(m[3], y2)
                placed = True
                break
        if not placed:
            merged.append([x1, y1, x2, y2])

    merged.sort(key=lambda b: b[1])
    pad_y = max(4, int(page_h * 0.006))
    pad_x = max(6, int(col_w * 0.01))

    out_boxes: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in merged:
        px1 = max(col_x1, col_x1 + x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(col_x2, col_x1 + x2 + pad_x)
        py2 = min(page_h, y2 + pad_y)
        if px2 > px1 and py2 > py1:
            out_boxes.append((px1, py1, px2, py2))
    return out_boxes


def segment_page_v2(
    pil_img: Image.Image,
    force_single_line: bool = False,
    force_full_page: bool = False,
) -> SlicerResult:
    """
    Belge görselini ön işlemeden (kenar temizleme + deskew) geçirir, çok sütunlu
    yapıyı sağdan sola ayırır ve hizalı kutu/önizleme döndürür.
    """
    rgb_pil = pil_img.convert("RGB")
    w, h = rgb_pil.size

    if is_single_line_image(
        w,
        h,
        force_single_line=force_single_line,
        force_full_page=force_full_page,
    ):
        return SlicerResult(
            corrected_image=rgb_pil,
            annotated_image=rgb_pil.copy(),
            boxes=[(0, 0, w, h)],
            crops=[rgb_pil],
            column_count=1,
            skew_angle=0.0,
            is_single_line=True,
        )

    rgb = np.array(rgb_pil)
    rgb = remove_dark_borders(rgb)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    skew_angle = estimate_skew_angle(gray, max_angle=10.0)
    if abs(skew_angle) >= 0.4:
        rgb = deskew_image(rgb, skew_angle)
        rgb = remove_dark_borders(rgb)

    corrected_pil = Image.fromarray(rgb)
    corr_h, corr_w, _ = rgb.shape
    corr_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corr_binary = _binarize_for_layout(corr_gray)

    columns = detect_columns(corr_binary)
    all_boxes: list[tuple[int, int, int, int]] = []
    for cx1, cx2 in columns:
        col_boxes = _segment_column_lines(corr_binary[:, cx1:cx2], cx1, cx2, corr_h)
        all_boxes.extend(col_boxes)

    if not all_boxes:
        all_boxes = [(0, 0, corr_w, corr_h)]
        column_count = 1
    else:
        column_count = len(columns)

    crops = [corrected_pil.crop(box) for box in all_boxes]
    annotated: Any = rgb.copy()
    for idx, (px1, py1, px2, py2) in enumerate(all_boxes, start=1):
        cv2.rectangle(annotated, (px1, py1), (px2, py2), (212, 168, 83), 2)  # type: ignore[call-overload]
        cv2.putText(  # type: ignore[call-overload]
            annotated,
            f"#{idx}",
            (max(4, px1 + 4), max(18, py1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 40, 40),
            2,
            cv2.LINE_AA,
        )

    return SlicerResult(
        corrected_image=corrected_pil,
        annotated_image=Image.fromarray(annotated),
        boxes=all_boxes,
        crops=crops,
        column_count=column_count,
        skew_angle=skew_angle,
        is_single_line=False,
    )
