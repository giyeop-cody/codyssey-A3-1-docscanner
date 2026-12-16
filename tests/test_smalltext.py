"""작은 글씨 후처리 회귀 테스트 (10차: 커널을 획 두께에 맞춘다).

즉상: 긴 변 비율 커널(닫힘 0.8%, 씨앗 확장 0.4%)을 획 1~2px 작은 글씨에 걸면 옆 글자와 구멍이 붙어
이진 스캔본이 뭉개진다. `_stroke_scale` 이 획 두께를 재어 커널을 줄이는지 확인한다.
"""
from __future__ import annotations

import cv2
import numpy as np
from docscan import enhance as E


def _page(h: int = 900, w: int = 1100) -> tuple[np.ndarray, np.ndarray, list]:
    """(흐린 입력, 선명한 잉크 마스크, 줄 상자). 크기 0.4/0.6/1.0 짜리 텍스트."""
    rng = np.random.default_rng(1)
    clean = np.full((h, w, 3), 250, np.uint8)
    ink = np.zeros((h, w), np.uint8)
    boxes = []
    y = 60
    for sc in (0.4, 0.6, 1.0):
        for rep in range(5):
            txt = "The quick brown fox 0123456789"
            cv2.putText(clean, txt, (60, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (25, 25, 25), 1, cv2.LINE_AA)
            m = np.zeros((h, w), np.uint8)
            cv2.putText(m, txt, (60, y), cv2.FONT_HERSHEY_SIMPLEX, sc, 255, 1, cv2.LINE_AA)
            ys = np.nonzero(m.any(axis=1))[0]
            boxes.append((int(ys.min()), int(ys.max()) + 1, sc))
            ink |= m
            y += int(26 * sc) + 12
        y += 20
    img = cv2.GaussianBlur(clean, (0, 0), 0.5).astype(np.float32)
    img = np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    return img, ink, boxes


def _metrics(ref: np.ndarray, got: np.ndarray, box: tuple) -> tuple[float, float, float]:
    y0, y1 = box[0], box[1]
    r = ref[y0:y1] > 127
    g = got[y0:y1] == 0
    inter = np.logical_and(r, g).sum()
    rec = inter / max(1, r.sum())
    prec = inter / max(1, g.sum())
    area = g.sum() / max(1, r.sum())
    return float(rec), float(prec), float(area)


def test_stroke_scale_follows_small_text():
    """크기가 섞인 페이지에서 획 두께 추정이 작은 글씨 쪽(낮은 분위)에 맞는다."""
    img, _, _ = _page()
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    sw, gh = E._stroke_scale(lum, np.zeros(lum.shape, np.uint8))
    assert 1.0 <= sw <= 5.0, f"stroke width {sw}"


def test_small_text_strokes_stay_thin():
    """작은 글씨(0.4)의 이진 스캔본이 원본 잉크를 1.5 배 넘게 두껍게 만들지 않는다."""
    img, ink, boxes = _page()
    _, binary, _ = E.enhance(img, crop=False, remove_border=False)
    for sc in (0.4, 0.6):
        rec, prec, area = _metrics(ink, binary, next(b for b in boxes if b[2] == sc))
        assert rec >= 0.85, f"scale {sc}: recall {rec:.2f}"
        assert area <= 1.5, f"scale {sc}: ink area {area:.2f}x (strokes merged)"


def test_stroke_scaled_kernels_beat_page_scaled_ones():
    """옛 방식(커널 = 긴 변 비율)보다 작은 글씨의 획이 얇고 구멍이 더 많이 남는다."""
    img, ink, boxes = _page()
    small = next(b for b in boxes if b[2] == 0.4)
    _, new_bin, _ = E.enhance(img, crop=False, remove_border=False)
    orig = E._stroke_scale
    E._stroke_scale = lambda lum, border: (0.0, 0.0)      # 획 두께 추정을 끄면 종전 커널
    try:
        _, old_bin, _ = E.enhance(img, crop=False, remove_border=False)
    finally:
        E._stroke_scale = orig
    rec_n, prec_n, area_n = _metrics(ink, new_bin, small)
    rec_o, prec_o, area_o = _metrics(ink, old_bin, small)
    assert area_n < area_o, f"new {area_n:.2f} vs old {area_o:.2f}"
    assert prec_n > prec_o, f"new precision {prec_n:.2f} vs old {prec_o:.2f}"
    assert rec_n >= 0.85
    # 획이 더 두꺼워지면 안 된다 (거리 변환의 90% 분위 × 2). (25차) 이진화 문턱이 국소 최솟값·최댓값의 가운데가 된 뒤로는
    # 두 방식 모두 실제 획 굵기(2px)로 나와 같을 수 있다.
    def stroke(b: np.ndarray) -> float:
        g = (b[small[0]:small[1]] == 0).astype(np.uint8)
        dt = cv2.distanceTransform(g, cv2.DIST_L2, 5)
        return float(2 * np.percentile(dt[g > 0], 90)) if g.any() else 0.0
    assert stroke(new_bin) <= stroke(old_bin), f"new {stroke(new_bin):.1f}px vs old {stroke(old_bin):.1f}px"
