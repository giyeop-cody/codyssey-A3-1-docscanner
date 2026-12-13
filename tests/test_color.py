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


def _shadowed_table_page() -> np.ndarray:
    """실사진(공부방 시간표) 의 구조: 굵은 색 제목, 민트 머리줄과 분홍 칸이 있는 표, 왼쪽에서 들어온 손 그림자."""
    img = _page(1000, 1200, 248)
    cv2.putText(img, "SUMMER CLASS", (250, 250), cv2.FONT_HERSHEY_SIMPLEX, 3.4, (200, 120, 40), 15, cv2.LINE_AA)
    for i in range(4):                                                         # ㅂ·ㅁ 같은 막힌 글자 (굵은 획의 사각형)
        x = 130 + i * 70
        cv2.rectangle(img, (x, 150), (x + 50, 240), (200, 120, 40), -1)
        cv2.rectangle(img, (x + 14, 168), (x + 36, 222), (248, 248, 248), -1)
    cv2.putText(img, " timetable 2026 ", (330, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 2, cv2.LINE_AA)
    img[420:500, 200:1000] = (225, 240, 238)                                 # 연한 민트 머리줄
    img[540:640, 200:1000] = (215, 205, 240)                                 # 분홍 칸
    for y in (420, 500, 540, 640, 720, 800):
        cv2.line(img, (200, y), (1000, y), (60, 60, 60), 3)
    for x in (200, 600, 1000):
        cv2.line(img, (x, 420), (x, 800), (60, 60, 60), 3)
    cv2.putText(img, "season 07:00", (240, 600), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 20, 90), 2, cv2.LINE_AA)
    cv2.putText(img, "23:00", (700, 600), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 20, 90), 2, cv2.LINE_AA)
    for y in (690, 770, 870, 920):
        cv2.putText(img, "row text 11:00 - 22:00", (240, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    yy, xx = np.mgrid[0:1000, 0:1200].astype(np.float32)
    sh = np.exp(-(((xx - 60) / 300) ** 2 + ((yy - 600) / 380) ** 2))          # 왼쪽 가장자리에서 들어온 손
    return (img.astype(np.float32) * (1 - 0.5 * sh)[..., None]).clip(0, 255).astype(np.uint8)


def test_colored_title_is_not_hollowed_by_fill_detection():
    """(12차) 굵은 색 제목은 면이 아니다. 면으로 인정하면 조명이 글자를 삼켜 속이 비고 회색 테두리만 남는다."""
    img = _shadowed_table_page()
    clean, _binary, _info = enhance(img, crop=False)
    box = (slice(120, 260), slice(120, 1150))
    g_in, g_out = _gray(img)[box], _gray(clean)[box]
    ink_in = (g_in < 128).sum()
    assert ink_in > 500
    assert (g_out < 128).sum() >= 0.9 * ink_in, "제목 글자가 지워졌다"
    mid = ((g_out > 128) & (g_out < 235)).mean()
    assert mid < 0.03, f"제목 주변에 회색·색 테두리 얼룩이 남았다 ({mid:.3f})"


def test_hand_shadow_on_table_and_margin_leaves_no_patches():
    """(12차) 손·머리카락 그림자는 표 줄 안의 종이를 어둡게 해도 면이 아니다. 얼룩 없이 흰 종이가 되고,
    분홍 칸은 그림자 속에서도 분홍으로 남는다."""
    img = _shadowed_table_page()
    clean, _binary, info = enhance(img, crop=False)
    g = _gray(clean)
    # 그림자가 든 표 안 흰 칸과 표 밖 여백: 글자 근처를 빼고는 흰 종이
    far = np.ones(g.shape, bool)
    for x0, y0, x1, y1 in ((180, 400, 1020, 820), (150, 100, 1100, 380)):
        ink = _gray(img)[y0:y1, x0:x1] < 140
        far[y0:y1, x0:x1] &= ~cv2.dilate(ink.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    for x0, y0, x1, y1 in ((190, 410, 1010, 510), (190, 530, 1010, 650)):      # 칠해진 두 줄은 제외
        far[y0:y1, x0:x1] = False
    left = g[420:800, 205:590][far[420:800, 205:590]]                        # 표의 왼쪽 절반 (그림자 속)
    assert left.size and left.mean() > 240, f"표 안 그림자진 종이가 회색 얼룩으로 남았다 ({left.mean() if left.size() else 0:.0f})"
    margin = g[560:800, 20:195][far[560:800, 20:195]]                         # 표 왼쪽 여백 (그림자 속)
    assert margin.size and margin.mean() > 240, f"여백의 그림자가 남았다 ({margin.mean() if margin.size() else 0:.0f})"
    pink = clean[560:630, 230:990].reshape(-1, 3).astype(np.float32)
    pink = pink[pink.min(axis=1) > 120]                                       # 글자 픽셀 제외
    assert len(pink) and pink[:, 2].mean() - pink[:, 0].mean() > 20, "분홍 칸의 색이 날아갔다"
    assert info.fill_frac > 0.05
