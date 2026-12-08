"""(6차) 소실점: 텍스트 줄로 종이 평면의 원근(초점거리)과 실제 종횡비를 추정한다.

전통적 깊이(형상) 단서 중 '평행선은 한 점(소실점)으로 모인다'를 쓴다.
- 수평 소실점 v1: 텍스트 줄은 종이 위에서 서로 평행하다. 펴진 결과에서 줄을 찾아 원본 좌표로 되돌린 뒤
  모든 줄에 가장 가까운 한 점을 최소제곱으로 구한다 (줄 수십 개 -> 사각형의 위아래 변 2개보다 안정적).
- 수직 소실점 v2: 사각형의 좌우 변의 교점.
- 두 방향이 종이 위에서 직교하면 (주점 c = 영상 중심, 정사각 화소) f^2 = -(v1 - c)·(v2 - c).
- f 를 알면 Zhang & He (2007) 식으로 사각형의 실제 가로/세로 비를 구한다 (geometry.estimate_aspect_ratio 와 같은 식,
  f 만 사각형 대신 소실점에서 얻는다).
원근이 약해 소실점이 무한대에 가까우면 f 를 풀 수 없다 (그때는 변 길이 비를 쓴다).
"""
from __future__ import annotations

import cv2
import numpy as np

from .dewarp import text_lines
from .geometry import order_points
from .preprocess import scan_binarize


def _tls_line(pts: np.ndarray) -> np.ndarray:
    mu = pts.mean(0)
    _, v = np.linalg.eigh((pts - mu).T @ (pts - mu))
    d = v[:, 1]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ mu])


def text_lines_in_image(image_bgr: np.ndarray, quad, max_side: int = 1400, min_len: float = 0.35):
    """사각형으로 편 결과에서 텍스트 줄을 찾아 원본 좌표의 직선(동차)으로 돌려준다."""
    q = order_points(np.asarray(quad, np.float64)).astype(np.float32)
    w = float(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = float(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    s = max_side / max(w, h)
    W, H = max(50, int(w * s)), max(50, int(h * s))
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(q, dst)
    warped = cv2.warpPerspective(image_bgr, M, (W, H))
    Minv = np.linalg.inv(M)
    out = []
    for xs, ys in text_lines(scan_binarize(warped)):
        if xs.max() - xs.min() < min_len * W:
            continue
        p = np.stack([xs, ys, np.ones_like(xs)], 1) @ Minv.T
        p = p[:, :2] / p[:, 2:3]
        out.append(_tls_line(p))
    return out


def vanishing_point(lines, iters: int = 3) -> np.ndarray | None:
    """여러 직선에 가장 가까운 점 (동차). 정규화한 직선을 쌓은 행렬의 최소 특이벡터, 잔차가 큰 줄은 버리고 반복."""
    if len(lines) < 4:
        return None
    L = np.array([l / np.linalg.norm(l[:2]) for l in lines])
    keep = np.ones(len(L), bool)
    v = None
    for _ in range(iters):
        _, _, vt = np.linalg.svd(L[keep])
        v = vt[-1]
        r = np.abs(L @ v) / (np.linalg.norm(v[:2]) + abs(v[2]) + 1e-12)
        thr = 3 * np.median(r[keep]) + 1e-12
        nk = r <= thr
        if nk.sum() < 4 or (nk == keep).all():
            break
        keep = nk
    return v


def focal_from_vps(v1, v2, image_shape) -> float | None:
    h, w = image_shape[:2]
    if v1 is None or v2 is None or abs(v1[2]) < 1e-12 or abs(v2[2]) < 1e-12:
        return None
    c = np.array([w / 2.0, h / 2.0])
    a, b = v1[:2] / v1[2] - c, v2[:2] / v2[2] - c
    f2 = -float(a @ b)
    if f2 <= 0:
        return None
    f = np.sqrt(f2)
    diag = np.hypot(w, h)
    return float(f) if 0.4 * diag < f < 3.0 * diag else None


def aspect_with_focal(quad, image_shape, f: float) -> float | None:
    """Zhang & He 의 비율 식에 주어진 f 를 넣는다 (가로/세로)."""
    h_img, w_img = image_shape[:2]
    u0, v0 = w_img / 2.0, h_img / 2.0
    tl, tr, br, bl = order_points(np.asarray(quad, np.float64)).astype(np.float64)
    m1, m2, m3, m4 = [np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br)]
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    Ainv = np.array([[1 / f, 0, -u0 / f], [0, 1 / f, -v0 / f], [0, 0, 1]])
    a, b = Ainv @ n2, Ainv @ n3
    r2 = float(a @ a) / float(b @ b)
    return float(np.sqrt(r2)) if np.isfinite(r2) and r2 > 0 else None


def estimate_aspect_vp(image_bgr: np.ndarray, quad) -> tuple[float | None, dict]:
    """텍스트 줄 수평 소실점 + 좌우 변 수직 소실점 -> f -> 가로/세로 비. 반환 (비율 또는 None, 정보)."""
    q = order_points(np.asarray(quad, np.float64)).astype(np.float64)
    hl = np.cross(np.append(q[0], 1), np.append(q[3], 1))
    hr = np.cross(np.append(q[1], 1), np.append(q[2], 1))
    lines = text_lines_in_image(image_bgr, q)
    info = {"n_text_lines": len(lines)}
    v1 = vanishing_point(lines)
    v2 = np.cross(hl, hr)
    f = focal_from_vps(v1, v2, image_bgr.shape)
    info["f"] = None if f is None else round(f, 1)
    if f is None:
        info["reason"] = "vp_at_infinity_or_inconsistent"
        return None, info
    r = aspect_with_focal(q, image_bgr.shape, f)
    info["reason"] = "ok" if r is not None else "ratio_failed"
    return r, info
