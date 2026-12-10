"""색 손실 회귀 테스트 (11차: 종이만 흰색으로 정규화한다).

즉상: 회색 표 칸·그라데이션·옅은 색 인쇄물이 조명으로 오인되어 하얗게 날아갔다. 원인 네 가지를 각각 잠근다.
  1. estimate_background 의 종이 판정이 색도만 보고 밝기를 보지 않아 회색 면을 종이로 삼았다.
  2. separate_fills 의 경계 팽창(k//2)이 페이지 대부분을 덮어 조명 S 가 한 색으로 눌렸다.
  3. fill_layer 이 면 색을 중앙값 하나로 눌러 면 안의 농담(그라데이션)을 지웠다.
  4. 칸 색(table_cells) 이 바탕을 가장 넓은 영역으로 잡아 회색 표를 하얗게 만들었다.
"""
from __future__ import annotations

import cv2
import numpy as np

from docscan.enhance import enhance


def _page(h: int = 900, w: int = 1100, v: int = 250) -> np.ndarray:
    return np.full((h, w, 3), v, np.uint8)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def test_gray_table_cell_keeps_its_gray():
    """회색 표 칸은 종이가 아니다. 칠해진 회색(200)이 하얗게(255) 바뀌지 않는다."""
    img = _page()
    cv2.rectangle(img, (150, 150), (700, 500), (200, 200, 200), -1)
    cv2.putText(img, "Cell A1 123", (190, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    clean, _binary, info = enhance(img, crop=False)
    fill = _gray(clean[160:490, 160:690])
    assert 175 < fill[fill > 120].mean() < 230, "회색 칸이 하얗게 날아갔다"
    assert _gray(clean)[50:100, 50:100].mean() > 245, "종이는 흰색이다"
    assert info.fill_frac > 0.05


def test_table_covering_most_of_the_page_keeps_its_gray():
    """표가 페이지 대부분을 덜어도 면이다. 크기 상한(FILL_MAX) 으로 잘리지 않는다."""
    img = _page()
    img[100:700, 100:1000] = 180
    for r in range(4):
        y = 170 + r * 140
        cv2.line(img, (100, y), (1000, y), (60, 60, 60), 2)
        cv2.putText(img, f"row {r}", (140, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 90), 2, cv2.LINE_AA)
    clean, _binary, _info = enhance(img, crop=False)
    table = _gray(clean)[200:650, 150:950]
    assert 155 < np.median(table) < 215, "페이지를 덮은 회색 표가 하얗게 날아갔다"


def test_smooth_gradient_is_not_flattned():
    """넓은 그라데이션은 조명이 아니다. 위(250) 아래(150)의 차가 남는다."""
    img = _page()
    for y in range(150, 750):
        img[y, 150:750] = 250 - int(100 * (y - 150) / 600)
    clean, _binary, _info = enhance(img, crop=False)
    col = _gray(clean)[150:750, 400:500].mean(axis=1)
    assert col[:20].mean() - col[-20:].mean() > 40, "그라데이션이 한 색으로 눌렸다"


def test_gradient_inside_a_cell_is_kept():
    """칸 안의 음영 그라데이션도 면 색으로 남는다 (중앙값 하나로 눌리지 않는다)."""
    img = _page()
    cv2.rectangle(img, (150, 150), (700, 500), (200, 200, 200), -1)
    for y in range(150, 500):
        img[y, 150:700] = 240 - int(60 * (y - 150) / 350)
    clean, _binary, _info = enhance(img, crop=False)
    col = _gray(clean)[150:500, 400:500].mean(axis=1)
    assert col[:15].mean() - col[-15:].mean() > 20, "칸 안 그라데이션이 사라졌다"
    assert col[-15:].mean() < 235, "칸의 어두운 쪽이 하얗게 날아갔다"


def test_pale_colored_print_is_kept():
    """옅은 색 인쇄물(연한 빨강 글자)은 색을 그대로 남긴다."""
    img = _page()
    cv2.putText(img, "PALE RED 0123", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (170, 170, 235), 3, cv2.LINE_AA)
    clean, _binary, _info = enhance(img, crop=False)
    reg = clean[200:330, 110:800].astype(np.int16)
    chroma = reg.max(axis=2) - reg.min(axis=2)
    assert chroma.max() > 40, "옅은 색 글자의 색이 사라졌다"
    assert _gray(clean)[200:330, 110:800].min() < 235, "옅은 색 글자가 종이와 구별되지 않는다"


def test_gray_body_text_stays_readable():
    """회색 본문 글자는 지워지지 않고 글자로 남는다."""
    img = _page()
    cv2.putText(img, "Gray body text 0123456789", (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (185, 185, 185), 3, cv2.LINE_AA)
    clean, binary, _info = enhance(img, crop=False)
    reg = _gray(clean)[220:330, 70:900]
    assert reg.min() < 140, "회색 글자가 하얗게 날아갔다"
    assert (binary[220:330, 70:900] == 0).mean() > 0.01, "회색 글자가 이진 스캔본에서 빠졌다"


def test_shaded_box_with_white_text_keeps_both():
    """회색 상자와 그 안의 흰 글자가 함께 남는다."""
    img = _page()
    cv2.rectangle(img, (150, 150), (700, 400), (200, 200, 200), -1)
    cv2.putText(img, "WHITE ON GRAY", (180, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    clean, _binary, _info = enhance(img, crop=False)
    lum = _gray(clean)[150:400, 150:700]
    assert 180 < np.median(lum) < 230, "회색 상자가 하얗게 날아갔다"
    assert np.percentile(lum, 99) > 240, "상자 안 흰 글자가 사라졌다"
