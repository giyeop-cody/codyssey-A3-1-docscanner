"""경계 곡선 보정: 꼭짓점 4개가 아니라 '종이 외곽선 전체'로 편다.

구겨진 종이, 접힌 종이, 휜 페이지의 가장자리는 직선이 아니다. 사각형 4점의 원근 변환은 가장자리를
직선으로 가정하므로, 휜 가장자리만큼 배경이 들어오거나 종이가 잘린다. 또 가장자리가 휘었다는 것은
내부도 같은 방향으로 휘었다는 증거다 (특히 텍스트 라인으로는 못 재는 가로 방향 변위).

방법
  1) 원근 변환으로 펴진 좌표계(출력 W x H, 여백 pad)로 종이 마스크를 옮긴다.
  2) 네 변마다, 변을 따라가며 마스크 경계가 직선 변에서 얼마나 벗어났는지 δ(t) 를 잰다.
     사진 테두리에 걸린 점(화면 밖)은 판정 불가로 뺀다.
  3) δ(t) 를 다항식으로 매끄럽게 맞춘다. 차수는 블록 교차검증으로 0~8 중에서 고르고,
     잔차가 큰 점(말린 모서리, 그림자 오분할)은 MAD 기준으로 잘라낸다.
  4) 반대편 변끼리 선형으로 섞는 Coons 패치로 내부 변위를 만든다.
         x_src(u, v) = u + (1 - u/W) δ_left(v)  + (u/W) δ_right(v)
         y_src(u, v) = v + (1 - v/H) δ_top(u)   + (v/H) δ_bottom(u)
     출력 (u, v) 는 펴진 좌표 (x_src, y_src) 에서 읽고, 그 점은 원근 변환의 역으로 원본에서 읽는다
     (보간 한 번).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import IMAGE_INTERP


KNOT_GRID = np.linspace(0.1, 0.9, 17)
HINGE_GAIN = 0.97   # 꺾인 직선은 다항식 최선보다 교차검증 오차가 3% 이상 작을 때만 쓴다
# (6차) 꺾인 직선(접힘선마다 따로 펴기)은 합성 접힘·구김과 실제 접힌 사진(d08, d09, d11)에서 다항식보다 나아지지 않아
#       기본은 끈다 (allow_hinge=False). README 15.4절.


def _hinge_basis(t: np.ndarray, knots) -> np.ndarray:
    cols = [np.ones_like(t), t] + [np.maximum(0.0, t - k) for k in knots]
    return np.stack(cols, 1)


def _hinge_fit(t: np.ndarray, y: np.ndarray, n_knots: int):
    """절점 n_knots 개의 꺾인 직선 (연속). 절점 위치는 격자에서 제곱오차 최소로 고른다."""
    best = (np.inf, None, None)
    grid = KNOT_GRID[(KNOT_GRID > t.min() + 0.05) & (KNOT_GRID < t.max() - 0.05)]
    combos = [(k,) for k in grid] if n_knots == 1 else \
        [(a, b) for i, a in enumerate(grid) for b in grid[i + 2:]]
    for ks in combos:
        A = _hinge_basis(t, ks)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = float(np.sum((A @ coef - y) ** 2))
        if e < best[0]:
            best = (e, ks, coef)
    return best[1], best[2]


class Curve:
    """δ(t) 모델: 다항식 또는 꺾인 직선. __call__ 로 평가."""

    def __init__(self, kind: str, coef, knots=()):
        self.kind, self.coef, self.knots = kind, np.asarray(coef, float), tuple(knots)

    def __call__(self, t):
        t = np.asarray(t, float)
        if self.kind == "poly":
            return np.polyval(self.coef, t)
        return _hinge_basis(t, self.knots) @ self.coef


def _poly_cv_fit(t: np.ndarray, y: np.ndarray, max_deg: int = 8, folds: int = 5, trim: float = 3.0,
                 allow_hinge: bool = True):
    """블록 교차검증으로 모델을 고른 강건 곡선. (Curve, 이름, inlier) 반환.

    후보: 다항식 0~8차 (3% 이상 나아질 때만 차수를 올림), 그리고 (6차) 절점 1~2개의 꺾인 직선.
    접힌 종이의 가장자리는 접힘선에서 꺾이므로 꺾인 직선이 다항식보다 잘 맞는다. 반대편 변도 같은 곳에서 꺾이면
    Coons 패치가 두 꺾인 점을 직선으로 이어, 접힘선 양쪽 면을 따로 펴는 것과 같은 효과가 난다."""
    n = len(t)
    keep = np.ones(n, bool)

    def fit(tt, yy, d):
        return np.polyfit(tt, yy, d)

    # 1차 강건화: 3차로 맞춰 큰 이상치를 먼저 뺀다.
    d0 = min(3, max(0, n // 6))
    for _ in range(3):
        c = fit(t[keep], y[keep], d0)
        r = y - np.polyval(c, t)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r - np.median(r[keep])) <= trim * s + 1.0
    tk, yk = t[keep], y[keep]
    if len(tk) < 8:
        return Curve("poly", [float(np.median(y))]), "poly0", keep
    blocks = np.array_split(np.arange(len(tk)), folds)
    best, best_d = np.inf, 0
    for d in range(0, max_deg + 1):
        if d + 2 > len(tk) * (folds - 1) / folds:
            break
        err = []
        for b in blocks:
            tr = np.ones(len(tk), bool)
            tr[b] = False
            c = fit(tk[tr], yk[tr], d)
            err.append(np.median(np.abs(yk[b] - np.polyval(c, tk[b]))))
        e = float(np.mean(err))
        if e < best * 0.97:  # 3% 이상 나아질 때만 차수를 올린다 (과적합 억제)
            best, best_d = e, d
    model, name = Curve("poly", fit(tk, yk, best_d)), f"poly{best_d}"
    if allow_hinge and len(tk) >= 30:
        for nk in (1, 2):
            err = []
            for b in blocks:
                tr = np.ones(len(tk), bool)
                tr[b] = False
                ks, coef = _hinge_fit(tk[tr], yk[tr], nk)
                if ks is None:
                    err = None
                    break
                err.append(np.median(np.abs(yk[b] - _hinge_basis(tk[b], ks) @ coef)))
            if err is None:
                continue
            e = float(np.mean(err))
            if e < best * HINGE_GAIN:
                ks, coef = _hinge_fit(tk, yk, nk)
                best, model, name = e, Curve("hinge", coef, ks), f"hinge{nk}"
    return model, name, keep


def _side_offsets(M: np.ndarray, V: np.ndarray, pad: int, length: int, axis: str, which: str):
    """펴진 마스크 M (여백 pad 포함) 에서 한 변의 δ 를 잰다.

    axis='row' : 위/아래 변 (열마다 위에서/아래에서 경계 찾기), 'col': 왼/오른쪽 변.
    반환: (위치 t[0..1], δ px, valid)
    """
    Hp, Wp = M.shape
    if axis == "col":
        M, V = M.T, V.T
        Hp, Wp = M.shape
    n_in = Hp - 2 * pad  # 이 변에 수직인 방향의 페이지 길이
    ts, ds, ok = [], [], []
    lo_ref = pad if which in ("top", "left") else pad + n_in - 1
    for j in range(pad, pad + length):
        col = M[:, j]
        vcol = V[:, j]
        # 기대 위치 주변 ±pad 에서 0->1 (top/left) 또는 1->0 (bottom/right) 전이를 찾는다.
        a, b = max(1, lo_ref - pad), min(Hp - 1, lo_ref + pad)
        seg = col[a - 1:b + 1].astype(np.int8)
        diff = np.diff(seg)
        if which in ("top", "left"):
            idx = np.nonzero(diff > 0)[0]
        else:
            idx = np.nonzero(diff < 0)[0]
        ts.append((j - pad) / max(length - 1, 1))
        if len(idx) == 0:
            ds.append(0.0)
            ok.append(False)
            continue
        pos = idx + a - 1 + (1 if which in ("top", "left") else 0)  # 경계 픽셀 (마스크 쪽)
        k = int(np.argmin(np.abs(pos - lo_ref)))
        p = int(pos[k])
        # 경계 바깥 2px 이 사진 안인가 (사진 테두리에 걸린 경계는 종이 가장자리가 아니다)
        q = p - 3 if which in ("top", "left") else p + 3
        valid = 0 <= q < Hp and vcol[q] > 0 and vcol[p] > 0
        ds.append(float(p - lo_ref))
        ok.append(bool(valid))
    return np.array(ts), np.array(ds), np.array(ok)


def boundary_maps(image_shape, quad, mask_full: np.ndarray, size, pad_ratio: float = 0.06,
                  max_ratio: float = 0.06, min_valid: float = 0.3, sides=("top", "bottom", "left", "right"),
                  allow_hinge: bool = False, out_pad: int = 0):
    """출력 (W, H) 의 각 픽셀이 원본 어디를 읽어야 하는지 (map_x, map_y) 와 정보.

    mask_full: 원본 해상도 종이 마스크 (0/1).
    """
    W, H = size
    quad = np.asarray(quad, np.float32)
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(quad, dst)
    pad = int(round(pad_ratio * max(W, H)))
    T = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], np.float64)
    Hp = T @ Hm
    canvas = (W + 2 * pad, H + 2 * pad)
    M = cv2.warpPerspective(mask_full.astype(np.uint8), Hp, canvas, flags=cv2.INTER_NEAREST, borderValue=0)
    frame = np.ones(image_shape[:2], np.uint8)
    frame[:3, :] = 0
    frame[-3:, :] = 0
    frame[:, :3] = 0
    frame[:, -3:] = 0
    V = cv2.warpPerspective(frame, Hp, canvas, flags=cv2.INTER_NEAREST, borderValue=0)

    cap = max_ratio * min(W, H)
    curves, info = {}, {}
    for which, axis, length in (("top", "row", W), ("bottom", "row", W), ("left", "col", H), ("right", "col", H)):
        if which not in sides:
            curves[which] = np.zeros(length)
            info[which] = {"used": False, "reason": "not_requested"}
            continue
        t, d, ok = _side_offsets(M, V, pad, length, axis, which)
        ok &= np.abs(d) <= cap
        if ok.mean() < min_valid:
            curves[which] = np.zeros(length)
            info[which] = {"used": False, "valid": round(float(ok.mean()), 2)}
            continue
        # 변 중앙값이 크게 벗어나면 마스크와 사각형이 서로 다른 것을 보고 있다 -> 쓰지 않는다.
        if abs(np.median(d[ok])) > 0.05 * min(W, H):
            curves[which] = np.zeros(length)
            info[which] = {"used": False, "reason": "mask_disagrees", "median": round(float(np.median(d[ok])), 1)}
            continue
        model, name, keep = _poly_cv_fit(t[ok], d[ok], allow_hinge=allow_hinge)
        tt = np.linspace(0, 1, length)
        tmin, tmax = t[ok][keep].min(), t[ok][keep].max()
        # 관측 구간 밖(화면 밖, 잘린 모서리)은 곡선을 외삽하지 않고 끝값을 유지한다.
        curve = model(np.clip(tt, tmin, tmax))
        curves[which] = np.clip(curve, -cap, cap)
        # (35차) 곧은 선에서 벗어난 정도: 관측 구간에서 곡선 - 1차 맞춤의 최대 |차|. 평평한 종이는 변이 곧다.
        to = np.linspace(tmin, tmax, 64)
        co = model(to)
        bend = float(np.abs(co - np.polyval(np.polyfit(to, co, 1), to)).max())
        info[which] = {"used": True, "deg": name, "bend": round(bend, 2), "valid": round(float(ok.mean()), 2),
                       "inlier": round(float(keep.mean()), 2), "max_abs": round(float(np.abs(curve).max()), 1),
                       "knots": [round(float(k), 2) for k in model.knots]}

    # out_pad > 0 (11차): 결과 바깥 여백까지 맵을 만든다. 곡선은 끝값을 유지하고 Coons 혼합은 선형으로 연장한다.
    P = int(out_pad)
    u, v = np.meshgrid(np.arange(-P, W + P, dtype=np.float32), np.arange(-P, H + P, dtype=np.float32))
    a = u / max(W - 1, 1)
    b = v / max(H - 1, 1)
    iu = np.clip(np.arange(-P, W + P), 0, W - 1)
    iv = np.clip(np.arange(-P, H + P), 0, H - 1)
    top = curves["top"].astype(np.float32)[iu][None, :]
    bot = curves["bottom"].astype(np.float32)[iu][None, :]
    lef = curves["left"].astype(np.float32)[iv][:, None]
    rig = curves["right"].astype(np.float32)[iv][:, None]
    xs = u + (1 - a) * lef + a * rig
    ys = v + (1 - b) * top + b * bot
    # 펴진 좌표 -> 원본 좌표 (원근 변환의 역)
    Hinv = np.linalg.inv(Hm.astype(np.float64))
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    mx = ((Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / den).astype(np.float32)
    my = ((Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / den).astype(np.float32)
    info["max_offset"] = round(float(max(np.abs(c).max() for c in curves.values())), 1)
    # 접힘선 후보: 반대편 두 변이 비슷한 위치(10% 이내)에서 꺾였다
    folds = []
    for a_, b_, axis in (("left", "right", "horizontal"), ("top", "bottom", "vertical")):
        ka, kb = info.get(a_, {}).get("knots", []), info.get(b_, {}).get("knots", [])
        for x in ka:
            for y in kb:
                if abs(x - y) < 0.1:
                    folds.append({"axis": axis, "at": [x, y]})
    info["folds"] = folds
    return mx, my, info


def upsample_mask(mask_small: np.ndarray, shape) -> np.ndarray:
    m = (mask_small > 0).astype(np.float32)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return (m >= 0.5).astype(np.uint8)


def boundary_warp(image_bgr: np.ndarray, quad, mask_full: np.ndarray, size, interp=IMAGE_INTERP,
                  sides=("top", "bottom", "left", "right"), allow_hinge: bool = False, border=255):
    mx, my, info = boundary_maps(image_bgr.shape, quad, mask_full, size, sides=sides, allow_hinge=allow_hinge)
    # 사진 밖을 읽는 곳(화면 밖으로 나간 종이)은 흰색으로 채운다 (가장자리 반복은 줄무늬를 만든다).
    bv = (border,) * 3 if image_bgr.ndim == 3 else border
    out = cv2.remap(image_bgr, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
    return out, info
