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


# ---------------------------------------------------------------------------
# 2D 곡면 dewarp: 모든 라인을 한 번에 맞추고, 차수는 라인 단위 교차검증으로 고른다
# ---------------------------------------------------------------------------
def _basis(u: np.ndarray, v: np.ndarray, P: int, Q: int) -> np.ndarray:
    """f(u, v) = sum_{p=1..P, q=0..Q} c_pq u^p v^q  (u 는 라인 방향, v 는 라인을 가로지르는 방향, [-1,1] 정규화).

    p >= 1 만 쓴다: p = 0 항(라인마다 상수)은 라인별 절편 t_j 가 흡수한다.
    """
    return np.stack([u ** p * v ** q for p in range(1, P + 1) for q in range(Q + 1)], 1)


def _fit_surface(u, v, y, lid, n_lines, P, Q, iters: int = 3):
    """y_i = t_{lid_i} + f(u_i, v_i) 를 함께 맞춘다 (큰 잔차는 MAD 기준으로 버리고 다시 맞춤)."""
    A = np.hstack([np.eye(n_lines)[lid], _basis(u, v, P, Q)])
    keep = np.ones(len(y), bool)
    coef = None
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ coef
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = np.abs(r) < 2.5 * s + 1.0
    return coef[n_lines:], coef[:n_lines], keep


def fit_surface_cv(curves, size, max_P: int = 6, max_Q: int = 3, folds: int = 5, seed: int = 0):
    """곡선 묶음 (라인마다 (u, y)) 에 2D 곡면을 맞추고 (P, Q) 를 라인 단위 k-겹 교차검증으로 고른다.

    curves: [(along, across), ...]  along = 라인 방향 좌표, across = 라인을 가로지르는 좌표 (픽셀)
    size:   (along 길이, across 길이)
    반환: (coef, (P, Q), cv_error, flat_error) 또는 None. flat_error 는 펴지 않을 때(라인마다 상수)의 같은 오차
    """
    L, A = size
    n = len(curves)
    if n < 3:
        return None
    u = np.concatenate([2 * c[0] / L - 1 for c in curves])
    y = np.concatenate([c[1] for c in curves])
    v = 2 * y / A - 1
    lid = np.concatenate([np.full(len(c[0]), j) for j, c in enumerate(curves)])
    k = min(folds, n)
    fold_of = np.random.default_rng(seed).permutation(n) % k
    # (보정 후) '펴지 않음' 모델의 같은 오차: 라인마다 높이 상수 하나 (자유 변수가 없어 교차검증이 필요 없다)
    flat_err = float(np.mean([np.median(np.abs(c[1] - np.median(c[1]))) for c in curves]))
    best = None
    for P in range(1, max_P + 1):
        for Q in range(0, max_Q + 1):
            n_par = P * (Q + 1)
            if n_par > 0.5 * n * 3:  # 라인 수에 비해 너무 자유로운 곡면은 시도하지 않는다
                continue
            err = []
            for f in range(k):
                tr_lines = np.flatnonzero(fold_of != f)
                if len(tr_lines) < 3:
                    continue
                remap = -np.ones(n, int)
                remap[tr_lines] = np.arange(len(tr_lines))
                tr = remap[lid] >= 0
                c, _, _ = _fit_surface(u[tr], v[tr], y[tr], remap[lid[tr]], len(tr_lines), P, Q)
                te = ~tr
                pred = _basis(u[te], v[te], P, Q) @ c
                # 시험 라인의 절편은 모른다: 라인마다 잔차의 중앙값을 절편으로 본다.
                res = y[te] - pred
                for j in np.unique(lid[te]):
                    m = lid[te] == j
                    rj = res[m] - np.median(res[m])
                    err.append(np.median(np.abs(rj)))
            if not err:
                continue
            e = float(np.mean(err))
            if best is None or e < best[0] - 1e-9:
                best = (e, P, Q)
    if best is None:
        return None
    e, P, Q = best
    c, _, _ = _fit_surface(u, v, y, lid, n, P, Q)
    return c, (P, Q), e, flat_err


def surface_dewarp_maps(shape, lines):
    """텍스트 라인으로 곡면 y = t_j + g(x, y) 를 맞추고 remap 좌표를 만든다.

    출력 (x, y) 의 원본 좌표 Y 는 Y = y + g(x, Y) 를 고정점 반복으로 푼다
    (예전 방식은 g 를 출력 좌표에서 바로 읽어 곡률이 크면 어긋났다).
    가로 방향 휨(세로줄이 휘는 양방향 곡률)은 모델에 없다. 세로 표 테두리로 추정해 봤지만
    보통 문서의 세로 구조는 짧아서(표 칸 높이) 페이지 전체의 휨을 잡지 못했다.
    """
    h, w = shape[:2]
    fy = fit_surface_cv(lines, (w, h))
    if fy is None:
        return None, {}
    cy, (Py, Qy), ey, e0 = fy
    info = {"model": [Py, Qy], "cv_err": round(ey, 3), "flat_err": round(e0, 3)}
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    un = (2 * xs / w - 1).ravel()
    Y = ys.copy()
    for _ in range(4):
        g = (_basis(un, (2 * Y / h - 1).ravel(), Py, Qy) @ cy).reshape(h, w)
        Y = ys + g
    return (xs.astype(np.float32), Y.astype(np.float32)), info


def dewarp_surface(warped_bgr: np.ndarray, min_lines: int = 4, interp=cv2.INTER_LINEAR, return_maps: bool = False):
    """2D 곡면 dewarp. 라인이 부족하면 원본을 그대로 돌려준다. 반환: (dewarped, info)"""
    binary = scan_binarize(warped_bgr)
    lines = text_lines(binary)
    info = {"n_lines": len(lines), "applied": False, "method": "surface"}
    if len(lines) < min_lines:
        info["reason"] = "text_lines_insufficient"
        return (warped_bgr, info, None) if return_maps else (warped_bgr, info)
    maps, more = surface_dewarp_maps(warped_bgr.shape, lines)
    if maps is None:
        info["reason"] = "fit_failed"
        return (warped_bgr, info, None) if return_maps else (warped_bgr, info)
    info.update(more)
    out = cv2.remap(warped_bgr, maps[0], maps[1], interp, borderMode=cv2.BORDER_REPLICATE)
    info.update(applied=True, max_delta=float(np.abs(maps[1] - np.arange(maps[1].shape[0])[:, None]).max()))
    if return_maps:
        return out, info, maps
    return out, info
