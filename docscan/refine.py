"""원본 해상도에서 변 정밀화.

검출은 긴 변 1000px 작업 해상도에서 한다. 화면 밖 꼭짓점은 짧게 보이는 두 변의 연장선 교점이라,
변 각도가 0.5도만 틀려도 교점이 수십 px 움직인다 (13, 16). 그래서 각 변을 원본 해상도에서 다시 맞춘다.

변마다
  1) 화면 안에 있는 구간에서 일정 간격으로 점을 잡고,
  2) 각 점에서 변의 법선 방향으로 ±search px 안에서 '법선 방향 밝기 기울기'가 가장 큰 위치를 찾고
     (포물선 보간으로 서브픽셀),
  3) 기울기 부호(안쪽이 밝은가 어두운가)가 변 전체의 다수와 같은 점만 남겨,
  4) Huber 가중 총최소제곱으로 직선을 맞춘다.
이웃 직선의 교점이 새 꼭짓점이다. 점이 모자란 변은 원래 직선을 유지한다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import order_points


def _line_from_pts(pts: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    w = np.ones(len(pts)) if w is None else w
    mu = (pts * w[:, None]).sum(0) / w.sum()
    c = (pts - mu) * np.sqrt(w)[:, None]
    _, v = np.linalg.eigh(c.T @ c)
    d = v[:, 1]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ mu])


def _robust_line(pts: np.ndarray, iters: int = 5, k: float = 1.5) -> np.ndarray:
    line = _line_from_pts(pts)
    for _ in range(iters):
        r = np.abs(pts @ line[:2] + line[2])
        s = max(1.4826 * np.median(r), 0.5)
        w = np.where(r <= k * s, 1.0, k * s / np.maximum(r, 1e-9))
        line = _line_from_pts(pts, w)
    return line


def edge_points_along(gray_f: np.ndarray, gx: np.ndarray, gy: np.ndarray, a, b, search: float,
                      step: float, t_range=(0.05, 0.95), margin: int = 3):
    """변 a->b 위 샘플점마다 법선 방향 기울기 최대 위치를 찾는다. (점들, 부호) 반환."""
    h, w = gray_f.shape
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = np.array([-d[1], d[0]])
    ts = np.arange(t_range[0] * L, t_range[1] * L, step)
    offs = np.arange(-search, search + 1, 1.0)
    pts, signs = [], []
    for t in ts:
        p = a + d * t
        q = p[None] + offs[:, None] * n[None]
        ok = (q[:, 0] >= margin) & (q[:, 0] < w - 1 - margin) & (q[:, 1] >= margin) & (q[:, 1] < h - 1 - margin)
        if ok.mean() < 0.9:
            continue
        q = q[ok]
        o = offs[ok]
        xs, ys = q[:, 0].astype(np.float32), q[:, 1].astype(np.float32)
        gxs = cv2.remap(gx, xs[None], ys[None], cv2.INTER_LINEAR)[0]
        gys = cv2.remap(gy, xs[None], ys[None], cv2.INTER_LINEAR)[0]
        gn = gxs * n[0] + gys * n[1]
        i = int(np.argmax(np.abs(gn)))
        if i == 0 or i == len(gn) - 1:
            continue
        y0, y1, y2 = np.abs(gn[i - 1]), np.abs(gn[i]), np.abs(gn[i + 1])
        den = y0 - 2 * y1 + y2
        sub = 0.0 if abs(den) < 1e-9 else 0.5 * (y0 - y2) / den
        pts.append(p + (o[i] + sub) * n)
        signs.append(np.sign(gn[i]))
    return np.array(pts).reshape(-1, 2), np.array(signs)


def refine_quad_fullres(image_bgr: np.ndarray, quad, search_ratio: float = 0.006, min_pts: int = 12,
                        max_shift_ratio: float = 0.01):
    """작업 해상도 사각형(원본 좌표로 환산된 것)을 원본 해상도에서 정밀화한다.

    search_ratio: 법선 탐색 범위 (대각선 비율, 기본 ±0.6% ≈ 작업 해상도 6px)
    max_shift_ratio: 새 직선이 원래 직선에서 변 중앙 기준 이만큼 넘게 움직이면 그 변은 원래대로 둔다.
    """
    q = order_points(np.asarray(quad, float))
    h, w = image_bgr.shape[:2]
    diag = float(np.hypot(h, w))
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    g = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0), max(1.0, diag / 1500))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    search = max(4.0, search_ratio * diag)
    step = max(2.0, diag / 600)
    lines, info = [], []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        orig = np.array([n[0], n[1], -n @ a])
        pts, sg = edge_points_along(g, gx, gy, a, b, search, step)
        new = orig
        if len(pts) >= min_pts:
            major = np.sign(sg.sum()) or 1.0
            pts = pts[sg == major]
            if len(pts) >= min_pts:
                cand = _robust_line(pts)
                # 같은 방향으로 맞추고, 화면 안 구간 중앙에서의 이동량을 본다.
                if cand[:2] @ orig[:2] < 0:
                    cand = -cand
                mid = pts.mean(0)
                shift = abs(orig[:2] @ mid + orig[2])
                ang = np.degrees(np.arccos(np.clip(abs(cand[:2] @ orig[:2]), -1, 1)))
                if shift <= max_shift_ratio * diag and ang < 3.0:
                    new = cand
        lines.append(new)
        info.append(len(pts))
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        if abs(p[2]) < 1e-12:
            return q, {"refined": False}
        out.append(p[:2] / p[2])
    out = order_points(np.array(out))
    if np.max(np.linalg.norm(out - q, axis=1)) > 0.08 * diag:  # 외삽 꼭짓점이 폭주하면 버린다
        return q, {"refined": False, "reason": "corner_jump"}
    return out, {"refined": True, "n_pts": info}
