"""Level 2: 텍스트 라인 다항식 dewarp (Kim, Koo, Cho 2015 의 경량 버전).

펴진 문서에서 텍스트 라인은 직선이어야 한다는 사실을 이용한다.
1) 이진화된 글자를 가로로 길게 닫아 라인 덩어리를 만든다.
2) 라인마다 중심선 y_i(x) 에 2차 다항식을 맞춘다.
3) 라인 사이를 보간해 세로 변위장 delta(x, y) 를 만들고 remap 으로 편다.
   dst(u, v) = src(u, v + delta(u, v))
"""
from __future__ import annotations

import cv2
import numpy as np

from .preprocess import scan_binarize


def text_lines(binary: np.ndarray, min_width_ratio: float = 0.2, step: int = 6):
    """글자(검정=0) 이진 영상에서 텍스트 라인 중심선을 뽑는다.

    반환: [(xs, ys), ...] 라인별 중심선 샘플 (xs 오름차순)
    """
    h, w = binary.shape[:2]
    ink = (binary < 128).astype(np.uint8) * 255
    # 너무 굵은 덩어리(사진, 도장, 그림자 잔여)는 라인 추출을 오염시키므로 획 두께 수준만 남긴다.
    kx = max(9, w // 35)
    merged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kx // 2, 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    lines = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < min_width_ratio * w or bh > 0.06 * h or bh < 2:
            continue
        sub = lab[y:y + bh, x:x + bw] == i
        xs, ys = [], []
        for cx in range(0, bw, step):
            col = np.nonzero(sub[:, cx])[0]
            if len(col):
                xs.append(x + cx)
                ys.append(y + col.mean())
        if len(xs) >= 8:
            lines.append((np.array(xs, float), np.array(ys, float)))
    return lines


def fit_line_poly(xs: np.ndarray, ys: np.ndarray, deg: int = 2, iters: int = 2):
    """y(x) 다항식 피팅. 큰 잔차(글자 아래로 처진 획 등)를 버리고 다시 맞춘다."""
    keep = np.ones(len(xs), bool)
    coef = np.polyfit(xs, ys, deg)
    for _ in range(iters):
        r = ys - np.polyval(coef, xs)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        keep = np.abs(r) < 2.5 * s + 1.0
        if keep.sum() < deg + 3:
            break
        coef = np.polyfit(xs[keep], ys[keep], deg)
    return coef, keep


def straightness(binary: np.ndarray) -> dict:
    """텍스트 라인 직선도: 라인별로 1차 직선에 맞췄을 때의 RMS 잔차(높이 1000 기준 정규화).

    값이 작을수록 라인이 곧다. 라인이 3개 미만이면 측정 불가(None).
    """
    h = binary.shape[0]
    lines = text_lines(binary)
    if len(lines) < 3:
        return {"n_lines": len(lines), "residual": None, "bow": None}
    res, bows = [], []
    for xs, ys in lines:
        coef1, keep = fit_line_poly(xs, ys, deg=1)
        r = ys[keep] - np.polyval(coef1, xs[keep])
        res.append(np.sqrt(np.mean(r ** 2)))
        coef2, _ = fit_line_poly(xs, ys, deg=2)
        xm = np.linspace(xs.min(), xs.max(), 20)
        curve = np.polyval(coef2, xm) - np.polyval(coef1, xm)
        bows.append(np.abs(curve).max())
    scale = 1000.0 / h
    return {"n_lines": len(lines), "residual": float(np.median(res) * scale),
            "bow": float(np.median(bows) * scale)}


def displacement_field(shape, lines, deg: int = 2, smooth: float = 0.0):
    """라인별 다항식으로 세로 변위장 delta(x,y) 를 만든다 (라인 사이 선형 보간)."""
    h, w = shape[:2]
    xs_full = np.arange(w, dtype=np.float64)
    curves, targets = [], []
    for xs, ys in lines:
        coef, keep = fit_line_poly(xs, ys, deg)
        # 라인 구간 밖은 양 끝 기울기로 외삽하면 발산하므로 끝 값을 유지한다.
        xc = np.clip(xs_full, xs[keep].min(), xs[keep].max())
        yc = np.polyval(coef, xc)
        curves.append(yc)
        targets.append(np.mean(np.polyval(coef, xs[keep])))
    order = np.argsort(targets)
    curves = np.array(curves)[order]
    targets = np.array(targets)[order]
    disp = curves - targets[:, None]  # 라인 i 에서 x 위치의 처짐
    delta = np.zeros((h, w), np.float32)
    ys_full = np.arange(h, dtype=np.float64)
    for x in range(w):
        delta[:, x] = np.interp(ys_full, targets, disp[:, x])
    if smooth > 0:
        delta = cv2.GaussianBlur(delta, (0, 0), smooth)
    return delta


def dewarp(warped_bgr: np.ndarray, min_lines: int = 4, interp=cv2.INTER_LINEAR):
    """텍스트 라인 기반 dewarp. 라인이 부족하면 원본을 그대로 돌려준다.

    반환: (dewarped, info)
    """
    binary = scan_binarize(warped_bgr)
    lines = text_lines(binary)
    info = {"n_lines": len(lines), "applied": False}
    if len(lines) < min_lines:
        info["reason"] = "text_lines_insufficient"
        return warped_bgr, info
    h, w = warped_bgr.shape[:2]
    delta = displacement_field(warped_bgr.shape, lines, smooth=max(h, w) / 150)
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_y = map_y + delta
    out = cv2.remap(warped_bgr, map_x, map_y, interp, borderMode=cv2.BORDER_REPLICATE)
    info.update(applied=True, max_delta=float(np.abs(delta).max()))
    return out, info
