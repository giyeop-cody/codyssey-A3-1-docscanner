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


OUTLINE_CONFLICT = 1.25   # (11차) 외곽선을 넣어 글자 줄 교차검증 오차가 이 배 넘게 커지면 그 외곽은 버린다
OUTLINE_CONFLICT_PX = 0.3


def _text_cv_err(text, extra, size, P, Q, folds: int = 5, seed: int = 0):
    """글자 줄만 시험한다: 학습 = (나머지 글자 줄 + extra), 시험 = 빠진 글자 줄. 라인별 중앙 |잔차| 의 평균."""
    e = _cv_line_errs(text, extra, size, P, Q, folds, seed)
    return float(np.mean(e)) if len(e) else None


def _cv_line_errs(text, extra, size, P, Q, folds: int = 5, seed: int = 0):
    """글자 줄마다, 그 줄을 빼고 맞춘 곡면이 그 줄을 얼마나 설명하는가 (중앙 |잔차|, 픽셀). 순서 = text."""
    L, A = size
    curves = list(text) + list(extra)
    n, nt = len(curves), len(text)
    u = np.concatenate([2 * c[0] / L - 1 for c in curves])
    y = np.concatenate([c[1] for c in curves])
    v = 2 * y / A - 1
    lid = np.concatenate([np.full(len(c[0]), j) for j, c in enumerate(curves)])
    k = min(folds, nt)
    fold_of = np.full(n, -1)
    fold_of[:nt] = np.random.default_rng(seed).permutation(nt) % k
    err = {}
    for f in range(k):
        tr_lines = np.flatnonzero(fold_of != f)
        remap = -np.ones(n, int)
        remap[tr_lines] = np.arange(len(tr_lines))
        tr = remap[lid] >= 0
        c, _, _ = _fit_surface(u[tr], v[tr], y[tr], remap[lid[tr]], len(tr_lines), P, Q)
        te = ~tr
        res = y[te] - _basis(u[te], v[te], P, Q) @ c
        for j in np.unique(lid[te]):
            m = lid[te] == j
            err[j] = np.median(np.abs(res[m] - np.median(res[m])))
    return np.array([err[j] for j in range(nt) if j in err])


def check_outlines(text, outlines, shape):
    """(11차) 외곽선이 글자 줄과 맞지 않으면 (마스크 오류, 사각형이 기울어 외곽이 비스듬함 등) 버린다.

    외곽선은 글자가 없는 여백의 곡면을 정해 주지만, 글자 줄 위의 곡면을 바꿔서는 안 된다:
    외곽선을 학습에 더했을 때 빠진 글자 줄의 오차(교차검증)가 커지면 그 외곽선은 글자와 다른 것을 말한다.
    """
    h, w = shape[:2]
    fy = fit_surface_cv(text, (w, h))
    if fy is None:
        return list(outlines), None
    _, (P, Q), _, _ = fy
    base = _text_cv_err(text, [], (w, h), P, Q)
    keep, errs = [], []
    for o in outlines:
        e = _text_cv_err(text, [o], (w, h), P, Q)
        errs.append(round(e, 3))
        if e <= OUTLINE_CONFLICT * base + OUTLINE_CONFLICT_PX:
            keep.append(o)
    return keep, {"base": round(base, 3), "with": errs, "kept": len(keep)}


EXTRAP_CAP = 1.0   # (10차) 지지 범위 밖 외삽 한도 = 라인 위 곡면 변화폭(1~99 분위)의 이 배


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
    lo, hi, y0, y1 = _support(lines, h, w)
    # (10차) 라인 위에서의 곡면 변화폭. 라인이 없는 곳(여백, 그림자 영역)의 외삽은 이것의 EXTRAP_CAP 배까지만 허용한다.
    # 교차검증은 라인 위의 오차만 보므로, 고차 곡면이 빈 영역에서 크게 휘는 것을 막지 못한다 (cv19_01 의 그림자 모서리).
    # 매끈한 원통형 휨은 여백까지 이어지므로 외삽 자체를 막으면(상수 유지) 합성 곡률의 오차가 3~6배 커졌다.
    su = np.concatenate([2 * l[0] / w - 1 for l in lines])
    sv = np.concatenate([2 * l[1] / h - 1 for l in lines])
    gs = _basis(su, sv, Py, Qy) @ cy
    cap = EXTRAP_CAP * float(np.percentile(gs, 99) - np.percentile(gs, 1))
    info["extrap_cap"] = round(cap, 2)
    Y = ys.copy()
    for _ in range(4):
        vn = (2 * Y / h - 1).ravel()
        g = (_basis((2 * xs / w - 1).ravel(), vn, Py, Qy) @ cy).reshape(h, w)
        Yc = np.clip(Y, y0, y1)
        r = np.clip(np.round(Yc).astype(int), 0, h - 1)
        xc = np.clip(xs, lo[r], hi[r])
        gc = (_basis((2 * xc / w - 1).ravel(), (2 * Yc / h - 1).ravel(), Py, Qy) @ cy).reshape(h, w)
        g = gc + np.clip(g - gc, -cap, cap)
        Y = ys + g
    return (xs.astype(np.float32), Y.astype(np.float32)), info


def _support(lines, h, w, bins: int = 24):
    """라인 표본이 덮는 범위: 행마다 x 의 [lo, hi], 전체 y 의 [y0, y1].

    휜 라인은 여러 행 띠에 걸치므로, 라인 하나의 x 범위 전체를 그 라인이 걸친 모든 띠에 준다
    (띠 안의 표본만 보면 휜 라인의 가운데만 들어가 범위가 좁아진다).
    """
    edges = np.linspace(0, h, bins + 1)
    blo = np.full(bins, np.inf)
    bhi = np.full(bins, -np.inf)
    for xs, ys in lines:
        i0 = int(np.clip(np.digitize(ys.min(), edges) - 1, 0, bins - 1))
        i1 = int(np.clip(np.digitize(ys.max(), edges) - 1, 0, bins - 1))
        blo[i0:i1 + 1] = np.minimum(blo[i0:i1 + 1], xs.min())
        bhi[i0:i1 + 1] = np.maximum(bhi[i0:i1 + 1], xs.max())
    ok = np.isfinite(blo)
    c = (edges[:-1] + edges[1:]) / 2
    rows = np.arange(h)
    lo = np.interp(rows, c[ok], blo[ok])
    hi = np.interp(rows, c[ok], bhi[ok])
    y = np.concatenate([l[1] for l in lines])
    return lo, hi, float(y.min()), float(y.max())


OUTLINE_BAND = 0.15   # (11차) 종이 위/아래 외곽은 펴진 영상의 위/아래 이 비율 안에서 찾는다
OUTLINE_MIN = 0.3     # 유효한 열이 이 비율 미만이면 그 외곽은 쓰지 않는다


def paper_outlines(paper: np.ndarray, inphoto: np.ndarray | None = None, step: int = 6) -> list:
    """(11차) 펴진 좌표의 종이 마스크에서 위/아래 외곽선을 '곧아야 할 선'으로 뽑는다. [(xs, ys), ...]

    열마다 위(아래)에서 처음(마지막) 종이 픽셀. 결과 영상 끝에 닿은 열(종이가 잘려 나감)과 사진 밖에 걸친 열
    (inphoto = 원래 사진 안인 곳)은 외곽이 아니므로 뺀다. 접힌 모서리처럼 크게 벗어난 점은 4차식 잔차로 버린다.
    """
    h, w = paper.shape[:2]
    band = int(OUTLINE_BAND * h)
    out = []
    for which in ("top", "bottom"):
        xs, ys = [], []
        for x in range(0, w, step):
            col = np.flatnonzero(paper[:, x] > 0)
            if not len(col):
                continue
            y = int(col[0]) if which == "top" else int(col[-1])
            if which == "top" and not (2 <= y <= band):
                continue
            if which == "bottom" and not (h - 1 - band <= y <= h - 3):
                continue
            q = y - 3 if which == "top" else y + 3
            if inphoto is not None and not (0 <= q < h and inphoto[q, x] > 0):
                continue
            xs.append(x)
            ys.append(y + (-0.5 if which == "top" else 0.5))   # 픽셀 경계
        if len(xs) < max(8, OUTLINE_MIN * w / step):
            continue
        xs, ys = np.array(xs, float), np.array(ys, float)
        _, keep = fit_line_poly(xs, ys, deg=4)
        if keep.sum() >= max(8, OUTLINE_MIN * w / step):
            out.append((xs[keep], ys[keep]))
    return out


CONTINUED_LINES = True  # (11차) 곡면 펴기에 가림에 강한 줄 추출 + 흐름 이탈 줄 제거를 쓴다
LINE_THICK_PCT = 80    # 글자 줄 두께 = 줄 덩어리 세로 폭의 이 분위수
OCCLUDER_THICK = 1.8   # (11차) 글자 줄 두께의 이 배보다 두꺼운 세로 잉크(펜, 손가락 그림자)는 가림으로 보고 떼어 낸다
LINK_GAP = 0.3         # 가림으로 끊긴 조각을 이을 수 있는 최대 틈 (폭 비율)
LINK_DY = 0.5          # 두 조각의 추세를 틈 가운데로 연장했을 때 높이 차 한도 (글자 줄 두께 비율)
LINK_SLOPE = 0.06      # 두 조각의 기울기 차 한도
FLOW_OUTLIER = 3.0     # 나머지 줄로 맞춘 곡면에서 벗어난 정도가 중앙값의 이 배를 넘는 줄은 버린다
FLOW_MIN_PX = 0.004    # (높이 비율) 이보다 작게 벗어나면 버리지 않는다


def _centerline(sub, x0, y0, step, max_extent=None):
    xs, ys = [], []
    for cx in range(0, sub.shape[1], step):
        col = np.nonzero(sub[:, cx])[0]
        if len(col) and (max_extent is None or col[-1] - col[0] + 1 <= max_extent):
            xs.append(x0 + cx)
            ys.append(y0 + col.mean())
    return np.array(xs, float), np.array(ys, float)


def text_lines_continued(binary: np.ndarray, min_width_ratio: float = 0.2, step: int = 6):
    """(11차) 가림에 강한 글자 줄 추출 (좋은 연속성).

    text_lines 는 펜·손가락이 닿은 줄을 펜과 한 덩어리로 보고 덩어리째 버린다 (높이 > 6%). 그래서 펜 주변에
    줄이 없어지고 곡면이 그곳에서 마음대로 휜다 (cv19_10). 여기서는
      1. 글자 줄 두께(H)를 재고, H 의 1.8 배보다 긴 세로 잉크(가림)를 떼어 낸다,
      2. 남은 조각 중 짧은 것도 모아, 추세(1차 직선)를 틈 너머로 연장했을 때 서로 이어지는 조각을 한 줄로 잇는다
         (틈 ≤ 폭의 30%, 높이 차 ≤ 0.5H, 기울기 차 ≤ 0.06),
      3. 이은 줄의 폭이 영상 폭의 20% 이상이면 쓴다.
    """
    h, w = binary.shape[:2]
    ink = (binary < 128).astype(np.uint8) * 255
    kx = max(9, w // 35)
    merged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kx // 2, 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    ext = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < min_width_ratio * w or bh > 0.06 * h or bh < 2:
            continue
        sub = lab[y:y + bh, x:x + bw] == i
        for cx in range(0, bw, step):
            col = np.nonzero(sub[:, cx])[0]
            if len(col):
                ext.append(col[-1] - col[0] + 1)
    if len(ext) < 20:
        return text_lines(binary, min_width_ratio, step)
    # 표 선(2~5px)이 많으면 중앙값은 표 선 두께가 되어 글자 줄까지 '두꺼운 가림' 이 된다 → 위쪽 분위수
    H = float(np.percentile(ext, LINE_THICK_PCT))
    T = int(np.ceil(OCCLUDER_THICK * H))
    thick = cv2.morphologyEx(merged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, T + 1)))
    thick = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    thin = cv2.bitwise_and(merged, cv2.bitwise_not(thick))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thin, 8)
    segs = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < 0.04 * w or bh > 0.06 * h or bh < 2:
            continue
        xs, ys = _centerline(lab[y:y + bh, x:x + bw] == i, x, y, step, max_extent=T)
        if len(xs) >= 3:
            c = np.polyfit(xs, ys, 1)
            segs.append({"xs": xs, "ys": ys, "c": c, "x0": xs[0], "x1": xs[-1]})
    # 좋은 연속성: 왼쪽 조각의 오른쪽 끝에서 가장 잘 이어지는 오른쪽 조각을 잇는다 (한 번씩만)
    segs.sort(key=lambda d: d["x0"])
    nxt = {}
    taken = set()
    cand = []
    for a, A in enumerate(segs):
        for b, B in enumerate(segs):
            gap = B["x0"] - A["x1"]
            if b == a or gap < -step or gap > LINK_GAP * w:
                continue
            xm = (A["x1"] + B["x0"]) / 2
            dy = abs(np.polyval(A["c"], xm) - np.polyval(B["c"], xm))
            if dy <= LINK_DY * H and abs(A["c"][0] - B["c"][0]) <= LINK_SLOPE:
                cand.append((dy / H + max(gap, 0) / w, a, b))
    for _, a, b in sorted(cand):
        if a in nxt or b in taken:
            continue
        nxt[a] = b
        taken.add(b)
    lines = []
    for a in range(len(segs)):
        if a in taken:
            continue
        chain = [a]
        while chain[-1] in nxt and len(chain) <= len(segs):
            chain.append(nxt[chain[-1]])
        xs = np.concatenate([segs[k]["xs"] for k in chain])
        ys = np.concatenate([segs[k]["ys"] for k in chain])
        if xs.max() - xs.min() >= min_width_ratio * w and len(xs) >= 8:
            o = np.argsort(xs)
            lines.append((xs[o], ys[o]))
    return lines


def reject_flow_outliers(lines, shape, min_keep: int = 4):
    """(11차) 다른 줄들이 정하는 흐름(곡면)을 잇지 않는 줄을 버린다: 펜, 손 그림자, 서명처럼 비스듬한 '가짜 줄'.

    줄 단위 교차검증으로, 그 줄을 빼고 맞춘 곡면이 그 줄을 얼마나 설명하는지 잰다."""
    h, w = shape[:2]
    if len(lines) < min_keep + 1:
        return lines, None
    fy = fit_surface_cv(lines, (w, h))
    if fy is None:
        return lines, None
    _, (P, Q), _, _ = fy
    e = _cv_line_errs(lines, [], (w, h), P, Q)
    if len(e) != len(lines):
        return lines, None
    lim = max(FLOW_OUTLIER * float(np.median(e)), FLOW_MIN_PX * h)
    keep = [l for l, ei in zip(lines, e) if ei <= lim]
    if len(keep) < min_keep:
        return lines, None
    return keep, {"dropped": len(lines) - len(keep), "limit": round(lim, 2), "max_err": round(float(e.max()), 2)}


def dewarp_surface(warped_bgr: np.ndarray, min_lines: int = 4, interp=cv2.INTER_LINEAR, return_maps: bool = False,
                   outlines: list | None = None, line_region: np.ndarray | None = None):
    """2D 곡면 dewarp. 라인이 부족하면 원본을 그대로 돌려준다. 반환: (dewarped, info)

    outlines: (11차) 종이 위/아래 외곽선 [(xs, ys)]. 글자 줄과 함께 '펴지면 곧아야 할 선'으로 맞춘다.
              글자 줄만 쓰면 여백(글자 없는 곳)의 곡면은 외삽이라 휜 종이 가장자리를 따르지 못한다.
    """
    binary = scan_binarize(warped_bgr)
    if line_region is not None:   # (11차) 여백을 둔 영상: 종이 밖(배경, 옆 페이지)의 글자 줄은 쓰지 않는다
        binary = np.where(line_region > 0, binary, 255).astype(np.uint8)
    if CONTINUED_LINES:
        lines = text_lines_continued(binary)
        lines, info_flow = reject_flow_outliers(lines, warped_bgr.shape, min_lines)
    else:
        lines, info_flow = text_lines(binary), None
    info = {"n_lines": len(lines), "applied": False, "method": "surface", "flow": info_flow}
    if len(lines) < min_lines:
        info["reason"] = "text_lines_insufficient"
        return (warped_bgr, info, None) if return_maps else (warped_bgr, info)
    if outlines:
        outlines, info["outline_check"] = check_outlines(lines, outlines, warped_bgr.shape)
        lines = lines + list(outlines)
        info["n_outlines"] = len(outlines)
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
