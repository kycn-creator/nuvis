# -*- coding: utf-8 -*-
"""
Nüvis — Dilimleyici v2 Bağımsız Test Paketi
==========================================
Üç senaryoyu assert ile doğrular:
  a) Goz_Egitim_Seti içinden gerçek bir tek satır görseli (kesilme olmadan tek kutu)
  b) Yapay tek sütunlu çok satırlı sayfa (yukarıdan aşağıya satır sırası)
  c) Siyah kenar çerçeveli, ~4° eğik ve 2 sütunlu yapay belge (sütun ayırma,
     sağ üstten sol alta okuma sırası ve düzeltilmiş görsel sınırları içinde kutular)

Çalıştırma:
    python test_dilimleyici_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from dilimleyici_v2 import segment_page_v2

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Goz_Egitim_Seti"
VAL_JSONL = DATA_DIR / "goz_val.jsonl"


def _draw_pseudo_ottoman_line(
    draw: ImageDraw.ImageDraw, x_start: int, x_end: int, y_top: int, height: int = 22
) -> None:
    """Matbu Osmanlıca kelime öbeklerini simüle eden ayrık yatay mürekkep blokları çizer."""
    x = x_start
    step = 0
    while x + 28 < x_end:
        word_w = 24 + (step % 4) * 10
        word_end = min(x_end, x + word_w)
        # Ana harf gövdesi
        draw.rectangle(
            [x, y_top + 4, word_end, y_top + height - 4],
            fill=(25, 22, 20),
        )
        # Üst uzantı / nokta benzeri çıkıntı (elif/lam/nokta hissi)
        if step % 2 == 0:
            draw.rectangle(
                [x + 4, y_top, min(word_end, x + 10), y_top + height - 2],
                fill=(25, 22, 20),
            )
        x = word_end + 9
        step += 1


def _assert_boxes_in_bounds(
    boxes: list[tuple[int, int, int, int]], img_size: tuple[int, int]
) -> None:
    w, h = img_size
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        assert 0 <= x1 < x2 <= w, f"Box #{idx} X sınır dışı: {(x1, y1, x2, y2)} vs {(w, h)}"
        assert 0 <= y1 < y2 <= h, f"Box #{idx} Y sınır dışı: {(x1, y1, x2, y2)} vs {(w, h)}"


def test_real_single_line() -> None:
    assert VAL_JSONL.exists(), f"Test görseli listesi bulunamadı: {VAL_JSONL}"
    first_row = json.loads(VAL_JSONL.read_text(encoding="utf-8").splitlines()[0])
    img_path = DATA_DIR / first_row["file_name"]
    assert img_path.exists(), f"Görsel bulunamadı: {img_path}"

    img = Image.open(img_path).convert("RGB")
    res = segment_page_v2(img)

    assert res.is_single_line is True, "Tek satır görseli single-line olarak tanınmadı."
    assert res.column_count == 1, f"Beklenen column_count=1, gelen={res.column_count}"
    assert len(res.boxes) == 1, f"Beklenen 1 kutu, gelen={len(res.boxes)}"
    assert res.corrected_image.size == img.size, (
        f"Tek satır görseli kırpılmamalı: {img.size} -> {res.corrected_image.size}"
    )
    assert res.boxes[0] == (0, 0, img.width, img.height), f"Hatalı tek satır kutusu: {res.boxes[0]}"
    assert len(res.crops) == 1 and res.crops[0].size == img.size
    print(f"[PASS] Senaryo A (Gerçek tek satır {first_row['file_name']}): size={img.size}")


def test_synthetic_single_column_multiline() -> None:
    page = Image.new("RGB", (700, 760), color=(246, 241, 229))
    draw = ImageDraw.Draw(page)
    ys = [90, 190, 290, 390, 490, 590]
    for y in ys:
        _draw_pseudo_ottoman_line(draw, 100, 600, y, height=22)

    res = segment_page_v2(page)
    assert res.is_single_line is False
    assert res.column_count == 1, f"Tek sütunlu sayfada column_count={res.column_count}"
    assert len(res.boxes) == len(ys), f"Beklenen {len(ys)} satır, bulunan={len(res.boxes)}"
    _assert_boxes_in_bounds(res.boxes, res.corrected_image.size)

    y_tops = [b[1] for b in res.boxes]
    assert y_tops == sorted(y_tops), f"Satırlar yukarıdan aşağıya sıralı değil: {y_tops}"
    assert len(res.crops) == len(res.boxes)
    print(f"[PASS] Senaryo B (Tek sütun çok satır): {len(res.boxes)} satır sıralı bulundu")


def test_skewed_bordered_two_column_page() -> None:
    # 1) Önce temiz 2 sütunlu sayfa oluştur
    paper_w, paper_h = 880, 820
    paper_bg = (244, 239, 226)
    paper = Image.new("RGB", (paper_w, paper_h), color=paper_bg)
    draw = ImageDraw.Draw(paper)

    # Sağ sütun (x=495..800) ve Sol sütun (x=80..385) -> ortada ~110px boşluk
    ys = [120, 230, 340, 450, 560]
    for y in ys:
        _draw_pseudo_ottoman_line(draw, 495, 800, y, height=22)
        _draw_pseudo_ottoman_line(draw, 80, 385, y, height=22)

    # 2) Sayfayı ~4 derece eğ (PIL rotate pozitif=CCW) ve siyah tarayıcı çerçeveli tuvale yerleştir
    skewed_paper = paper.rotate(4.0, resample=Image.Resampling.BICUBIC, fillcolor=paper_bg)
    border = 38
    canvas_w, canvas_h = paper_w + 2 * border, paper_h + 2 * border
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(12, 12, 12))
    canvas.paste(skewed_paper, (border, border))

    res = segment_page_v2(canvas)

    assert res.is_single_line is False
    assert res.corrected_image.width < canvas_w and res.corrected_image.height < canvas_h, (
        f"Siyah tarayıcı çerçevesi kırpılmadı: {canvas.size} -> {res.corrected_image.size}"
    )
    assert abs(res.skew_angle) >= 2.0, f"Eğrilik açısı algılanamadı: {res.skew_angle}"
    assert res.column_count == 2, f"2 sütun tespit edilemedi (column_count={res.column_count})"
    assert len(res.boxes) == 10, f"Beklenen 10 satır (2x5), bulunan={len(res.boxes)}"
    _assert_boxes_in_bounds(res.boxes, res.corrected_image.size)

    corr_w, _ = res.corrected_image.size
    right_col_boxes = res.boxes[:5]
    left_col_boxes = res.boxes[5:]

    right_centers_x = [(b[0] + b[2]) / 2.0 for b in right_col_boxes]
    left_centers_x = [(b[0] + b[2]) / 2.0 for b in left_col_boxes]
    assert min(right_centers_x) > corr_w * 0.45, f"İlk 5 kutu sağ sütunda değil: {right_centers_x}"
    assert max(left_centers_x) < corr_w * 0.55, f"Son 5 kutu sol sütunda değil: {left_centers_x}"
    assert min(right_centers_x) > max(left_centers_x), "Okuma sırası sağdan sola değil!"

    right_ys = [b[1] for b in right_col_boxes]
    left_ys = [b[1] for b in left_col_boxes]
    assert right_ys == sorted(right_ys), f"Sağ sütun yukarıdan aşağıya sıralı değil: {right_ys}"
    assert left_ys == sorted(left_ys), f"Sol sütun yukarıdan aşağıya sıralı değil: {left_ys}"
    assert res.annotated_image.size == res.corrected_image.size
    assert len(res.crops) == 10
    print(
        f"[PASS] Senaryo C (Siyah çerçeveli, {res.skew_angle}° düzeltilmiş, 2 sütunlu sayfa): "
        f"{canvas.size} -> {res.corrected_image.size}, 10 satır sağ->sol sıralı"
    )


def test_force_full_page_override() -> None:
    # Yüksekliği 160'tan küçük olduğu için varsayılan auto modda tek satır korunan
    # fakat içinde 2 satır barındıran kısa/geniş bir görselde force_full_page=True kontrolü
    short_page = Image.new("RGB", (440, 120), color=(246, 241, 229))
    draw = ImageDraw.Draw(short_page)
    _draw_pseudo_ottoman_line(draw, 40, 400, 22, height=18)
    _draw_pseudo_ottoman_line(draw, 40, 400, 74, height=18)

    res_auto = segment_page_v2(short_page)
    assert res_auto.is_single_line is True, "Auto modda kısa görsel single-line dönmeliydi."

    res_full = segment_page_v2(short_page, force_full_page=True)
    assert res_full.is_single_line is False, "force_full_page=True iken single-line olmamalı."
    assert len(res_full.boxes) == 2, f"Beklenen 2 satır, bulunan={len(res_full.boxes)}"
    _assert_boxes_in_bounds(res_full.boxes, res_full.corrected_image.size)
    print(f"[PASS] Senaryo D (force_full_page=True): {len(res_full.boxes)} satır ayrıldı")


if __name__ == "__main__":
    test_real_single_line()
    test_synthetic_single_column_multiline()
    test_skewed_bordered_two_column_page()
    test_force_full_page_override()
    print("\nTüm dilimleyici v2 testleri başarıyla geçti!")
