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

from .geometry import IMAGE_INTERP
from .preprocess import scan_binarize


def text_lines(binary: np.ndarray, min_width_ratio: float = 0.2, step: int = 6, cuts: np.ndarray | None = None):
    """글자(검정=0) 이진 영상에서 텍스트 라인 중심선을 뽑는다.

    cuts: (26차) 줄을 잇지 말아야 할 곳 (단 사이 여백). 닫힘으로 이은 뒤 이 픽셀을 끊는다.
    반환: [(xs, ys), ...] 라인별 중심선 샘플 (xs 오름차순)
    """
    h, w = binary.shape[:2]
    ink = (binary < 128).astype(np.uint8) * 255
    # 너무 굵은 덩어리(사진, 도장, 그림자 잔여)는 라인 추출을 오염시키므로 획 두께 수준만 남긴다.
    kx = max(9, w // 35)
    merged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    if cuts is not None:
        merged[cuts > 0] = 0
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


def dewarp(warped_bgr: np.ndarray, min_lines: int = 4, interp=IMAGE_INTERP):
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


def linear_dewarp_maps(shape, lines):
    """(35차) 단순 모델: y = t_j + a·u + b·u·v (+ 라인 방향 1차·세로 1차까지). 기울기와 원근의 사다리꼴 어긋남만
    고친다. 곧은 선은 곧게 남으므로(가로선은 u 의 1차, 세로선은 v 의 1차) 외삽을 막지 않는다."""
    h, w = shape[:2]
    fy = fit_surface_cv(lines, (w, h), max_P=1, max_Q=1)
    if fy is None:
        return None, {}
    cy, (Py, Qy), ey, e0 = fy
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    un = (2 * xs / w - 1).ravel()
    Y = ys.copy()
    for _ in range(4):
        Y = ys + (_basis(un, (2 * Y / h - 1).ravel(), Py, Qy) @ cy).reshape(h, w)
    return (xs.astype(np.float32), Y.astype(np.float32)), {"model": [Py, Qy], "cv_err": round(ey, 3),
                                                          "flat_err": round(e0, 3)}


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


CUBIC_SHEET = True     # (11차) 3차 곡면(cubic sheet, page_dewarp) 모델도 맞추고 교차검증 오차로 고른다
FLAT_LINEAR = False    # (35차, 검증 중이라 기본 끔) 단순 모델(기울기·사다리꼴)이 곡면만큼 맞으면 단순 모델로 편다
FLAT_LIN_RATIO = 1.25  # 단순 모델 교차검증 오차 <= 이 배 × 곡면 오차 + FLAT_LIN_PX (높이 1000 기준 px)
FLAT_LIN_PX = 0.15
FLAT_LIN_MAX = 1.0    # 단순 모델 오차 자체가 이보다 크면(구겨짐: 어느 매끈한 모델도 줄을 곧게 못 함) 쓰지 않는다
FUSION = True          # (15차) 조합 정합(글자 줄 + 종이 실루엣) 을 켠다 (docscan.fusion)
CUBIC_PREFER = 1.15    # 3차 곡면 오차가 2D 곡면의 이 배 이하면 3차 곡면 (가로 눌림까지 펴고, 전역 모델이라 여백에서 안정적)
CUBIC_FOLDS = 3


CUBIC_TILT_MAX = 0.12  # 가로축 기울기(rx) 한도. 사각형으로 원근을 이미 바로잡았으므로 크게 남을 수 없다.
                       # 크게 맞춰지면 접힌 전단지를 위아래 폭이 다른 사다리꼴로 '펴서' 모서리가 잘렸다 (d09: rx -0.23)
CUBIC_LOSS = 0.005     # 페이지 영역이 3차 곡면 출력 밖으로 이 비율 넘게 밀려나면 3차 곡면을 쓰지 않는다


def _cubic_loss(th, shape, region, keep_box=None):
    """페이지 영역(여백 영상이면 line_region = 원래 결과 영역 ∪ 종이, 아니면 영상 안쪽 98%)이 남는 상자
    (keep_box = 파이프라인이 마지막에 자를 수 있는 가장 넓은 범위, 없으면 출력 전체) 밖으로 나가는 비율."""
    from .cubic_sheet import sheet_forward
    h, w = shape[:2]
    if region is None:
        region = np.zeros((h, w), np.uint8)
        region[int(.01 * h):int(.99 * h), int(.01 * w):int(.99 * w)] = 1
    ys, xs = np.nonzero(region[::8, ::8])
    if not len(xs):
        return 0.0
    u, v = sheet_forward(th, shape, xs * 8.0, ys * 8.0)
    x0, y0, x1, y1 = keep_box if keep_box is not None else (0, 0, w - 1, h - 1)
    out = (u < x0) | (u > x1) | (v < y0) | (v > y1)
    return float(out.mean())


def _choose_cubic(shape, lines, maps, info, region=None, keep_box=None):
    """2D 곡면 / 3차 곡면 / 3차 곡면 + 남은 휨을 2D 곡면 중 줄 단위 교차검증 오차가 작은 쪽.

    3차 곡면은 전역 모델(변수 6개)이라 책의 휨과 가로 눌림은 펴지만, 물결·접힘 같은 국소 휨은 못 따른다.
    그래서 3차 곡면으로 편 좌표로 줄을 옮긴 뒤 남은 휨을 2D 곡면으로 한 번 더 맞춘 것도 후보로 둔다.
    3차 곡면이 들어간 후보는 가로 눌림까지 펴므로, 오차가 2D 곡면의 CUBIC_PREFER 배 이하면 고른다."""
    from .cubic_sheet import fit_sheet, fit_sheet_cv, sheet_forward, sheet_maps
    h, w = shape[:2]
    th, _ = fit_sheet(lines, shape)
    if th is None:
        return maps
    e_c = fit_sheet_cv(lines, shape, folds=CUBIC_FOLDS, th_full=th)
    moved = []
    for xs, ys in lines:
        u, v = sheet_forward(th, shape, xs, ys)
        moved.append((u, v))
    fs = fit_surface_cv(moved, (w, h))
    e_cs = None if fs is None else fs[2]
    info["cubic"] = {"cv_err": None if e_c is None else round(e_c, 3),
                     "cubic_surface_cv_err": None if e_cs is None else round(e_cs, 3),
                     "theta": [round(float(t), 4) for t in th]}
    e_s = info["cv_err"]
    cands = [("surface", e_s)]
    # 3차 곡면 자체가 맞지 않으면 (오차가 2D 곡면보다 확실히 크거나 회전이 한도에 걸림) 둘 다 후보에서 뺀다.
    # 교차검증은 줄의 곧기만 보므로, 잘못 맞춘 3차 곡면이 만든 가로 왜곡·기울어짐을 뒤의 2D 곡면이 가려 버린다
    # (d13: 3차 곡면 단독 6.45 vs 2D 2.15 인데 3차+2D 1.95 로 골라져 페이지가 사다리꼴로 기울었다).
    from .cubic_sheet import ROT_MAX
    ok = (e_c is not None and e_c <= CUBIC_PREFER * e_s and float(np.abs(th[:3]).max()) < 0.9 * ROT_MAX
          and abs(float(th[0])) < CUBIC_TILT_MAX)
    if ok:
        # 호 길이로 늘린 페이지나 회전 보정이 페이지 일부를 출력 밖으로 밀어내면 잘린다 (d09 오른쪽 위 '40% OFF').
        loss = _cubic_loss(th, shape, region, keep_box)
        info["cubic"]["loss"] = round(loss, 4)
        ok = loss <= CUBIC_LOSS
    info["cubic"]["ok"] = bool(ok)
    if ok:
        cands.append(("cubic", e_c / CUBIC_PREFER))
        if e_cs is not None:
            cands.append(("cubic+surface", e_cs / CUBIC_PREFER))
    best = min(cands, key=lambda t: t[1])[0]
    if best == "surface":
        return maps
    cmx, cmy = sheet_maps(th, shape)
    info.update(surface_cv_err=e_s)
    if best == "cubic":
        info.update(method="cubic", cv_err=round(e_c, 3))
        return cmx, cmy
    m2, more = surface_dewarp_maps(shape, moved)
    if m2 is None:
        info.update(method="cubic", cv_err=round(e_c, 3))
        return cmx, cmy
    info.update(method="cubic+surface", cv_err=round(e_cs, 3), residual_model=more.get("model"))
    return (cv2.remap(cmx, m2[0], m2[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
            cv2.remap(cmy, m2[0], m2[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))


LINE_EXTEND = False     # (21차) 글줄을 종이 좌우 끝까지 연장한다. 측정 결과: 합성 16장에서 ink 0.5911→0.5039,
                        # bow 0.175→0.304 로 나빠져 기본값은 끈다. 글줄이 폭의 40%만 덮어도 끝 기울기로 30% 폭을
                        # 외삽하면 노이즈가 커진다. min_run=20 도 같았다 (0.5826/0.218).


def extend_lines(lines, w, min_run: int = 8, margin: float = 1.0):
    """각 글줄을 종이의 왼쪽·오른쪽 끝까지 끝 기울기로 이어 붙인다.

    글줄은 문단 폭과 같아서 페이지 폭보다 짧다. 그대로 쓰면 좌우 여백의 곡면은 밖으로 던진
    추정(외삽)이 된다. 끝부분 min_run 개 점의 기울기로 곧게 이어 붙이면 여백에서도 같은
    곡면이 이어진다. 기울기는 글자 하나의 요철에 흔들리지 않게 여러 점으로 잰다.
    """
    if not lines:
        return lines
    out = []
    for xs, ys in lines:
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        if len(xs) < min_run:
            out.append((xs, ys))
            continue
        k = min(min_run, len(xs) // 2)
        if xs[0] > margin:
            sl = np.polyfit(xs[:k], ys[:k], 1)
            xs = np.concatenate([[0.0], xs])
            ys = np.concatenate([[float(sl[1])], ys])
        if xs[-1] < w - 1 - margin:
            sr = np.polyfit(xs[-k:], ys[-k:], 1)
            xe = float(w - 1)
            xs = np.concatenate([xs, [xe]])
            ys = np.concatenate([ys, [float(sr[0] * xe + sr[1])]])
        out.append((xs, ys))
    return out


FLOW_REJECT = True     # (11차) 곡면 펴기 전에, 다른 줄들의 흐름을 잇지 않는 줄을 버린다
FLOW_OUTLIER = 3.0     # 나머지 줄로 맞춘 곡면에서 벗어난 정도가 중앙값의 이 배를 넘는 줄은 버린다
FLOW_MIN_PX = 0.004    # (높이 비율) 이보다 작게 벗어나면 버리지 않는다
FLOW_MIN_LINES = 10    # 줄이 이보다 적으면 '나머지 줄의 흐름' 자체가 불안정하므로 버리지 않는다 (d03: 7개 중 1개를 버려 펴기가 꺼짐)


def reject_flow_outliers(lines, shape, min_keep: int = 4, witnesses=None):
    """(11차) 다른 줄들이 정하는 흐름(곡면)을 잇지 않는 줄을 버린다 (좋은 연속성).

    글자 줄 추출은 손가락 가장자리, 서명, 도장처럼 비스듬한 잉크도 '줄' 로 잡는다. 이런 가짜 줄 하나가
    곡면을 그쪽으로 끌어당기면, 줄이 없는 곳(펜 아래)의 곡면이 크게 휜다 (cv19_10: 종이 위에 놓인 펜이
    휘어 보임). 줄 단위 교차검증으로, 그 줄을 빼고 나머지 줄로 맞춘 곡면이 그 줄을 얼마나 설명하는지 재고,
    중앙값의 3배 (그리고 높이의 0.4%) 를 넘게 벗어난 줄을 버린다.

    witnesses: 종이 외곽선. 학습에만 넣는다. 말린 모서리의 맨 아래 줄처럼 '혼자서만' 크게 휜 진짜 줄은
    같은 쪽 외곽선이 같은 휨을 보여 주므로 버려지지 않는다 (d11: 외곽선 없이 재면 맨 아래 각주 두 줄이 버려짐)."""
    h, w = shape[:2]
    if len(lines) < max(min_keep + 1, FLOW_MIN_LINES):
        return lines, None
    fy = fit_surface_cv(lines, (w, h))
    if fy is None:
        return lines, None
    _, (P, Q), _, _ = fy
    e = _cv_line_errs(lines, list(witnesses or []), (w, h), P, Q)
    if len(e) != len(lines):
        return lines, None
    lim = max(FLOW_OUTLIER * float(np.median(e)), FLOW_MIN_PX * h)
    keep = [l for l, ei in zip(lines, e) if ei <= lim]
    if len(keep) < min_keep:
        return lines, None
    return keep, {"dropped": len(lines) - len(keep), "limit": round(lim, 2), "max_err": round(float(e.max()), 2)}


LAYOUT_FIGURES = False   # (26차) 그림·그래프·사진·표 안쪽의 잉크를 글 줄 찾기에서 뺀다 (그래프 곡선을 글 줄로 쓰지 않게)
LAYOUT_RULES = False     # (26차) 길게 곧은 가로선(표의 선, 그래프 축, 테두리)을 '펴지면 곧아야 할 선'으로 더한다
FIGURE_MAX_AREA = 0.35   # (26차) 이보다 넓은 그림 블록은 빼지 않는다 (layout 의 테두리 기준과 같은 값)
LAYOUT_COLUMNS = False   # (26차) 나란한 두 글 블록 사이(단 사이 여백)에서 줄을 끊는다


def layout_lines(img: np.ndarray, binary: np.ndarray, figures: bool, rules: bool, columns: bool, step: int = 6):
    """(26차) 레이아웃(docscan.layout)으로 글 줄 찾기를 고친다. 반환: (고친 이진 영상, 끊을 곳, 더할 곧은 선, 기록)."""
    from .layout import analyze
    h, w = binary.shape[:2]
    lay = analyze(img, binary)
    ch = lay.char_h
    b2 = binary.copy()
    info = {"char_h": round(ch, 1), "figures": 0, "rules": 0, "cuts": 0}
    if figures or rules:
        for blk in lay.blocks:
            if blk.kind in ("figure", "graph", "photo") or (rules and blk.kind == "table"):
                x0, y0, x1, y1 = blk.box
                if (x1 - x0) * (y1 - y0) > FIGURE_MAX_AREA * h * w:
                    info["skipped"] = info.get("skipped", 0) + 1
                    continue      # 쪽을 거의 덮는 '그림'은 테두리·펴기 가장자리 선을 축으로 본 오판이다
                b2[max(0, y0):y1, max(0, x0):x1] = 255
                info["figures"] += 1
    extra = []
    if rules and lay.rules_h is not None:
        n, lab, st, _ = cv2.connectedComponentsWithStats(lay.rules_h.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, bw, bh, _a = st[i]
            if bw < 0.2 * w or bh > 3 * ch:
                continue
            sub = lab[y:y + bh, x:x + bw] == i
            xs, ys = [], []
            for cx in range(0, bw, step):
                col = np.nonzero(sub[:, cx])[0]
                if len(col):
                    xs.append(x + cx)
                    ys.append(y + col.mean())
            if len(xs) >= 8:
                extra.append((np.array(xs, float), np.array(ys, float)))
        info["rules"] = len(extra)
    cuts = None
    if columns:
        texts = [b.box for b in lay.blocks if b.kind == "text"]
        cuts = np.zeros((h, w), np.uint8)
        for a in texts:
            for b in texts:
                if b[0] <= a[2]:
                    continue
                oy0, oy1 = max(a[1], b[1]), min(a[3], b[3])
                if oy1 - oy0 < 0.5 * min(a[3] - a[1], b[3] - b[1]) or oy1 - oy0 < 3 * ch:
                    continue
                if b[0] - a[2] > 0.15 * w:
                    continue          # 멀리 떨어진 두 블록 사이는 닫힘이 잇지 못한다
                cuts[oy0:oy1, a[2] + 1:b[0]] = 1
                info["cuts"] += 1
    return b2, cuts, extra, info


def dewarp_surface(warped_bgr: np.ndarray, min_lines: int = 4, interp=IMAGE_INTERP, return_maps: bool = False,
                   outlines: list | None = None, line_region: np.ndarray | None = None, keep_box=None):
    """2D 곡면 dewarp. 라인이 부족하면 원본을 그대로 돌려준다. 반환: (dewarped, info)

    keep_box: (11차) 결과를 마지막에 자를 수 있는 가장 넓은 범위 (x0, y0, x1, y1). 3차 곡면이 페이지를 이 밖으로 밀면 쓰지 않는다.
    outlines: (11차) 종이 위/아래 외곽선 [(xs, ys)]. 글자 줄과 함께 '펴지면 곧아야 할 선'으로 맞춘다.
              글자 줄만 쓰면 여백(글자 없는 곳)의 곡면은 외삽이라 휜 종이 가장자리를 따르지 못한다.
    """
    binary = scan_binarize(warped_bgr)
    if line_region is not None:   # (11차) 여백을 둔 영상: 종이 밖(배경, 옆 페이지)의 글자 줄은 쓰지 않는다
        binary = np.where(line_region > 0, binary, 255).astype(np.uint8)
    lay_extra, lay_info = [], None
    if LAYOUT_FIGURES or LAYOUT_RULES or LAYOUT_COLUMNS:
        binary, cuts, lay_extra, lay_info = layout_lines(warped_bgr, binary, LAYOUT_FIGURES, LAYOUT_RULES, LAYOUT_COLUMNS)
        lines, info_flow = text_lines(binary, cuts=cuts) + lay_extra, None
    else:
        lines, info_flow = text_lines(binary), None
    if LINE_EXTEND:
        lines = extend_lines(lines, warped_bgr.shape[1])
    if FLOW_REJECT:
        lines, info_flow = reject_flow_outliers(lines, warped_bgr.shape, min_lines, witnesses=outlines)
    info = {"n_lines": len(lines), "applied": False, "method": "surface", "flow": info_flow, "layout": lay_info}
    if len(lines) < min_lines:
        info["reason"] = "text_lines_insufficient"
        return (warped_bgr, info, None) if return_maps else (warped_bgr, info)
    if FLAT_LINEAR:
        # (35차) 평평한 종이: 원근 보정 뒤 남은 어긋남이 기울기·사다리꼴뿐이면 곧은 선을 지키는 단순 모델로 고친다.
        # 높은 차수 곡면은 글줄이 없는 가장자리(인쇄 테두리, 표 바깥)에서 외삽하며 곧은 선을 꺾었다 (cv19_01·13·18).
        # 단순 모델의 보지 않은 글줄 오차가 최선 곡면(글자 줄만)의 오차와 거의 같으면 단순 모델을 쓴다.
        h_, w_ = warped_bgr.shape[:2]
        lin = fit_surface_cv(lines, (w_, h_), max_P=1, max_Q=1)
        full = fit_surface_cv(lines, (w_, h_))
        if lin is not None and full is not None:
            k_ = 1000.0 / h_
            e_l, e_f = lin[2] * k_, full[2] * k_
            info["linear"] = {"cv_err": round(e_l, 3), "surface_cv_err": round(e_f, 3), "model": list(full[1])}
            if e_l <= FLAT_LIN_RATIO * e_f + FLAT_LIN_PX and e_l <= FLAT_LIN_MAX:
                maps, more = linear_dewarp_maps(warped_bgr.shape, lines)
                if maps is not None:
                    info.update(more)
                    info.update(applied=True, method="linear")
                    out = cv2.remap(warped_bgr, maps[0], maps[1], interp, borderMode=cv2.BORDER_REPLICATE)
                    info["max_delta"] = float(np.abs(maps[1] - np.arange(maps[1].shape[0])[:, None]).max())
                    return (out, info, maps) if return_maps else (out, info)
    if outlines:
        outlines, info["outline_check"] = check_outlines(lines, outlines, warped_bgr.shape)
        info["n_outlines"] = len(outlines)
    if FUSION and outlines:
        # (15차) 조합 정합: 글자 줄과 외곽선을 역분산 무게 + 평활로 한 변위장에 합친다.
        # 후보(text / plain / fused) 중 보지 않은 글자 줄 오차가 가장 작은 것을 쓴다.
        from .fusion import choose_fusion
        maps, finfo = choose_fusion(lines, outlines, warped_bgr.shape,
                                    img=warped_bgr, region=line_region)
        info["fusion"] = finfo
        if maps is not None:
            info.update(applied=True, method="fusion:" + finfo.get("method", "?"),
                        cv_err=finfo.get("cv_err"), flat_err=finfo.get("flat_err"))
            if CUBIC_SHEET:
                # (15차) 조합 정합 뒤에도 3차 곡면 후보는 남는다: 책의 굽힘처럼 전역 원통형 휨은
                # 글자 줄 곡면보다 3차 곡면이 나을 수 있다. 보지 않은 줄 오차로 비교한다.
                before = info.get("method")
                maps = _choose_cubic(warped_bgr.shape, lines + list(outlines), maps, info, line_region, keep_box)
                info["fusion"]["cubic"] = None if info.get("method") == before else info.get("method")
            out = cv2.remap(warped_bgr, maps[0], maps[1], interp, borderMode=cv2.BORDER_REPLICATE)
            info["max_delta"] = float(np.abs(maps[1] - np.arange(maps[1].shape[0])[:, None]).max())
            return (out, info, maps) if return_maps else (out, info)
    if outlines:
        lines = lines + list(outlines)
    maps, more = surface_dewarp_maps(warped_bgr.shape, lines)
    if maps is None:
        info["reason"] = "fit_failed"
        return (warped_bgr, info, None) if return_maps else (warped_bgr, info)
    info.update(more)
    if CUBIC_SHEET:
        maps = _choose_cubic(warped_bgr.shape, lines, maps, info, line_region, keep_box)
    out = cv2.remap(warped_bgr, maps[0], maps[1], interp, borderMode=cv2.BORDER_REPLICATE)
    info.update(applied=True, max_delta=float(np.abs(maps[1] - np.arange(maps[1].shape[0])[:, None]).max()))
    if return_maps:
        return out, info, maps
    return out, info


# ---------------------------------------------------------------------------
# (31차) 줄 간격 고르기: 곡면 모델은 줄을 곧게만 만들고 줄 사이 간격은 손대지 않는다.
# 종이가 위아래로 기울거나 휘면 한쪽 줄 간격이 좁아진다(원근·곡면의 세로 눌림). 이웃 줄 간격을 y 의 1차 함수로
# 맞추고, 좁은 쪽을 늘린다. DocUNet 정답 비교에서 반대로 늘리거나 뒤집으면 나빠져(대조 실험) 신호임을 확인했다.
# ---------------------------------------------------------------------------
PITCH_DEG = 1          # 줄 간격 추세의 차수 (2차는 흔들렸다). 지금은 1차만 쓴다
PITCH_STRENGTH = 0.5   # 늘림 = (중앙 간격 / 간격(y)) ** 이 값. 1 은 넘쳐 고친다 (문단·제목 간격 차이가 섞임)
PITCH_CLIP = (0.7, 1.4)
PITCH_MIN = 6          # 이웃 줄 간격이 이보다 적으면 하지 않는다
PITCH_SPAN = 0.4       # 간격 표본이 높이의 이 비율 넘게 퍼져야 한다


def _line_rows(binary: np.ndarray, min_width_ratio: float = 0.2):
    """text_lines 와 같은 방법으로 줄을 잡고, 줄마다 (중앙 y, x0, x1, 두께) 를 낸다. 두께 = 열마다 잉크 세로 폭의 중앙값."""
    h, w = binary.shape[:2]
    ink = (binary < 128).astype(np.uint8) * 255
    kx = max(9, w // 35)
    merged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kx // 2, 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
    rows = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < min_width_ratio * w or bh > 0.06 * h or bh < 2:
            continue
        sub = lab[y:y + bh, x:x + bw] == i
        cnt = sub.sum(0)
        cols = cnt > 0
        if cols.sum() < 8:
            continue
        yc = (sub * np.arange(bh)[:, None]).sum(0)[cols] / cnt[cols]
        rows.append((y + float(np.median(yc)), float(x), float(x + bw), float(np.median(cnt[cols]))))
    return sorted(rows)


def _robust_line(v, z, iters: int = 3):
    A = np.vander(v, 2)
    keep = np.ones(len(z), bool)
    for _ in range(iters):
        c, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        r = z - A @ c
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = np.abs(r) < 2.5 * s + 0.5
    return c, keep


PITCH_MODE = "pitch"   # pitch: 줄 간격만 / height: 글자 높이만 / agree: 둘이 같은 쪽으로 변할 때 더 작은 쪽만큼
PITCH_MAX_SPREAD = 0.12  # 줄 간격이 1차 추세에서 흩어진 정도(중앙 간격 대비)가 이보다 크면 서식(표 칸·문단)으로 보고 하지 않는다


def pitch_profile(binary: np.ndarray, deg: int = PITCH_DEG, strength: float = PITCH_STRENGTH, mode: str | None = None):
    """행마다 세로 늘림 배율 s(y) (길이 h) 와 정보. 쓸 수 없으면 (None, info).

    원근·곡면의 세로 눌림은 줄 간격을 한쪽으로 고르게 줄인다. 서식(표 칸 높이, 문단 간격)은 간격을 들쭉날쭉하게 바꾼다.
    그래서 간격이 1차 추세에서 크게 흩어지면(PITCH_MAX_SPREAD) 하지 않는다. 글자 높이를 함께 보는 agree 는
    서식에 더 안전하지만 DocUNet·합성에서 효과가 작아 기본은 pitch 다 (README 6.10).
    """
    mode = mode or PITCH_MODE
    h, w = binary.shape[:2]
    st = _line_rows(binary)
    d = []
    for i in range(len(st) - 1):
        a = st[i]
        for b in st[i + 1:i + 4]:   # 같은 단의 바로 아래 줄 (가로로 절반 넘게 겹침)
            ov = min(a[2], b[2]) - max(a[1], b[1])
            if ov > 0.5 * min(a[2] - a[1], b[2] - b[1]):
                d.append(((a[0] + b[0]) / 2, b[0] - a[0]))
                break
    info = {"n_pitch": len(d), "mode": mode}
    if len(d) < PITCH_MIN:
        return None, info
    d = np.array(d)
    p0 = np.median(d[:, 1])
    d = d[(d[:, 1] > 0.6 * p0) & (d[:, 1] < 1.4 * p0)]   # 문단 사이·제목은 뺀다
    if len(d) < PITCH_MIN or np.ptp(d[:, 0]) < PITCH_SPAN * h:
        info["reason"] = "few_or_narrow"
        return None, info
    vp = 2 * d[:, 0] / h - 1
    cp, keep = _robust_line(vp, d[:, 1])
    t = np.array([(r[0], r[3]) for r in st])
    t0 = np.median(t[:, 1])
    t = t[(t[:, 1] > 0.6 * t0) & (t[:, 1] < 1.5 * t0)]   # 제목(큰 글자)은 뺀다
    if len(t) < PITCH_MIN:
        if mode != "pitch":
            info["reason"] = "few_heights"
            return None, info
        t = np.array([(r[0], r[3]) for r in st])
    vt = 2 * t[:, 0] / h - 1
    ct, _ = _robust_line(vt, t[:, 1])
    lo, hi = max(vp.min(), vt.min()), min(vp.max(), vt.max())
    gp = cp[0] / max(np.polyval(cp, 0.0), 1e-6)    # 높이 1(정규화 v 단위)당 상대 변화
    gt = ct[0] / max(np.polyval(ct, 0.0), 1e-6)
    rp = d[keep, 1] - np.polyval(cp, vp[keep])
    info.update(slope_pitch=round(float(gp), 4), slope_height=round(float(gt), 4), n_used=int(keep.sum()),
                n_kept=len(d), spread=round(float(1.4826 * np.median(np.abs(rp)) / p0), 4))
    if info["spread"] > PITCH_MAX_SPREAD:
        info["reason"] = "irregular_pitch"
        return None, info
    if mode == "pitch":
        g, c, v = gp, cp, vp
    elif mode == "height":
        g, c, v = gt, ct, vt
    else:
        if gp * gt <= 0:
            info["reason"] = "cues_disagree"
            return None, info
        g = gp if abs(gp) < abs(gt) else gt
        c, v = np.array([g, 1.0]), np.clip(np.concatenate([vp, vt]), lo, hi) if hi > lo else vp
    vv = np.clip(np.linspace(-1, 1, h), v.min(), v.max())   # 표본 밖은 끝값 유지
    prof = np.polyval(c, vv)
    if np.any(prof <= 0):
        info["reason"] = "bad_fit"
        return None, info
    s = np.clip(np.median(prof) / prof, *PITCH_CLIP) ** strength
    info["ratio"] = round(float(s.max() / s.min()), 3)
    return s, info


def stretch_map(s: np.ndarray, n: int) -> np.ndarray:
    """늘림 배율 s (길이 n) -> 출력 좌표마다 읽을 원본 좌표. 전체 길이는 그대로."""
    F = np.concatenate([[0.0], np.cumsum(s)[:-1]])
    F = F * (n - 1) / F[-1]
    return np.interp(np.arange(n), F, np.arange(n)).astype(np.float32)
