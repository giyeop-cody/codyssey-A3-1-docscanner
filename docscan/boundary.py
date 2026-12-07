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


def _poly_cv_fit(t: np.ndarray, y: np.ndarray, max_deg: int = 8, folds: int = 5, trim: float = 3.0):
    """블록 교차검증으로 차수를 고른 강건 다항식. (계수, 차수, inlier) 반환."""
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
        return np.array([float(np.median(y))]), 0, keep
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
    c = fit(tk, yk, best_d)
    return c, best_d, keep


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
                  max_ratio: float = 0.06, min_valid: float = 0.3, sides=("top", "bottom", "left", "right")):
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
        c, deg, keep = _poly_cv_fit(t[ok], d[ok])
        tt = np.linspace(0, 1, length)
        tmin, tmax = t[ok][keep].min(), t[ok][keep].max()
        # 관측 구간 밖(화면 밖, 잘린 모서리)은 다항식을 외삽하지 않고 끝값을 유지한다.
        curve = np.polyval(c, np.clip(tt, tmin, tmax))
        curves[which] = np.clip(curve, -cap, cap)
        info[which] = {"used": True, "deg": int(deg), "valid": round(float(ok.mean()), 2),
                       "inlier": round(float(keep.mean()), 2), "max_abs": round(float(np.abs(curve).max()), 1)}

    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    a = u / max(W - 1, 1)
    b = v / max(H - 1, 1)
    top = curves["top"].astype(np.float32)[None, :]
    bot = curves["bottom"].astype(np.float32)[None, :]
    lef = curves["left"].astype(np.float32)[:, None]
    rig = curves["right"].astype(np.float32)[:, None]
    xs = u + (1 - a) * lef + a * rig
    ys = v + (1 - b) * top + b * bot
    # 펴진 좌표 -> 원본 좌표 (원근 변환의 역)
    Hinv = np.linalg.inv(Hm.astype(np.float64))
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    mx = ((Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / den).astype(np.float32)
    my = ((Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / den).astype(np.float32)
    info["max_offset"] = round(float(max(np.abs(c).max() for c in curves.values())), 1)
    return mx, my, info


def upsample_mask(mask_small: np.ndarray, shape) -> np.ndarray:
    m = (mask_small > 0).astype(np.float32)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return (m >= 0.5).astype(np.uint8)


def boundary_warp(image_bgr: np.ndarray, quad, mask_full: np.ndarray, size, interp=cv2.INTER_LINEAR,
                  sides=("top", "bottom", "left", "right")):
    mx, my, info = boundary_maps(image_bgr.shape, quad, mask_full, size, sides=sides)
    # 사진 밖을 읽는 곳(화면 밖으로 나간 종이)은 흰색으로 채운다 (가장자리 반복은 줄무늬를 만든다).
    out = cv2.remap(image_bgr, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return out, info
