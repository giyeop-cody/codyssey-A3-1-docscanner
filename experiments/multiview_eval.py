"""(12차) Level 3 다중 프레임 시차 펴기 vs 한 장 펴기 (Level 1 원근, Level 2 글줄 곡면): 합성 3차원 렌더링으로 정답 비교.

장면: 평평한 페이지(Level 1 결과)를 원기둥처럼 휜 종이(축이 세로 또는 가로)에 붙이고, 손이 떨리듯 조금씩 움직이는
카메라 5대(가운데가 기준 프레임)로 찍는다. 종이는 늘어나지 않으므로 페이지 좌표 = 곡선의 호 길이.
화소마다 광선을 쏘아 종이와 만나는 점을 이분법으로 찾아 렌더링하고, 같은 방법으로 펴진 결과의 각 화소가 페이지의
어디를 읽는지 정답을 계산한다.

오차: 펴진 결과 (u, v) -> 페이지 (U, V) 에 아핀 변환을 맞춘 뒤 남는 잔차의 평균 (페이지 높이 1000 px 기준).
      전체 배율·비율·기울기는 빼고 '휜 채로 남은 정도'만 본다. 가장자리 5% 는 뺀다.
꼭짓점은 정답(페이지 꼭짓점의 투영)을 써서 검출 오차와 분리한다.

출력: results/multiview_eval.csv, results/figures/multiview_eval.jpg
사용: python experiments/multiview_eval.py [quick]
"""
from __future__ import annotations

import csv
import os
import sys
import time
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import FIGURES, RESULTS, load_image  # noqa: E402
from docscan.dewarp import dewarp_surface  # noqa: E402
from docscan.multiview import intrinsics, multiview_dewarp  # noqa: E402
from docscan.pipeline import scan  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402

FRAME = (900, 1200)     # (w, h)


class Paper:
    """페이지 (w×h px) 를 축(세로 'y' 또는 가로 'x') 둘레로 휜 종이. 접선 각도 φ(호 길이) 로 단면을 정한다."""

    def __init__(self, w, h, phi, axis="y"):
        self.w, self.h, self.axis = w, h, axis
        L = w if axis == "y" else h
        a = np.linspace(0, L, 2001)
        ph = phi(a / L)
        da = a[1] - a[0]
        X = np.concatenate([[0], np.cumsum(np.cos(ph[:-1]) * da)])
        Z = np.concatenate([[0], np.cumsum(np.sin(ph[:-1]) * da)])
        X -= 0.5 * (X[0] + X[-1])
        Z -= Z.mean()
        self.a, self.X, self.Z = a, X, Z

    def height(self, x):
        return np.interp(x, self.X, self.Z, left=np.nan, right=np.nan)

    def page(self, Px, Py):
        """종이 위 점 -> 페이지 좌표 (U, V)."""
        if self.axis == "y":
            return np.interp(Px, self.X, self.a, left=np.nan, right=np.nan), Py + self.h / 2
        return Px + self.w / 2, np.interp(Py, self.X, self.a, left=np.nan, right=np.nan)

    def point(self, U, V):
        if self.axis == "y":
            return np.interp(U, self.a, self.X), V - self.h / 2, np.interp(U, self.a, self.Z)
        return U - self.w / 2, np.interp(V, self.a, self.X), np.interp(V, self.a, self.Z)


def look_at(C, target=(0, 0, 0), roll=0.0):
    z = np.subtract(target, C); z = z / np.linalg.norm(z)
    x = np.cross([0, -1, 0], z); x /= np.linalg.norm(x)    # 화면 x 가 월드 +x 쪽
    x = -x if x[0] < 0 else x
    y = np.cross(z, x)
    R = np.stack([x, y, z])                                 # 월드 -> 카메라
    c, s = np.cos(roll), np.sin(roll)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R


class Camera:
    def __init__(self, C, R, K):
        self.C, self.R, self.K = np.asarray(C, float), R, K

    def rays(self, u, v):
        d = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u)], -1)
        return d @ self.R                                    # 카메라 -> 월드 (R^T d)

    def project(self, P):
        p = (P - self.C) @ self.R.T
        return np.stack([self.K[0, 0] * p[..., 0] / p[..., 2] + self.K[0, 2],
                         self.K[1, 1] * p[..., 1] / p[..., 2] + self.K[1, 2]], -1)


def cast(cam, paper, D, u, v):
    """광선과 종이(Z = D - 높이)의 교점 -> 페이지 좌표. 종이 밖이면 NaN."""
    d = cam.rays(u, v)
    zmin, zmax = D - np.abs(paper.Z).max() - 1, D + np.abs(paper.Z).max() + 1
    lo = (zmin - cam.C[2]) / d[..., 2]; hi = (zmax - cam.C[2]) / d[..., 2]
    tax = 0 if paper.axis == "y" else 1

    def G(s):
        P = cam.C + s[..., None] * d
        hgt = paper.height(P[..., tax])
        return P[..., 2] - (D - np.nan_to_num(hgt, nan=0.0)), P

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        g, _ = G(mid)
        lo = np.where(g < 0, mid, lo); hi = np.where(g < 0, hi, mid)
    _, P = G(0.5 * (lo + hi))
    U, V = paper.page(P[..., 0], P[..., 1])
    bad = (U < 0) | (U > paper.w) | (V < 0) | (V > paper.h) | ~np.isfinite(U) | ~np.isfinite(V)
    U = np.where(bad, np.nan, U); V = np.where(bad, np.nan, V)
    return U, V


def render(flat, cam, paper, D, rng):
    w, h = FRAME
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    U, V = cast(cam, paper, D, u, v)
    bg = (rng.normal(90, 25, (h // 8, w // 8, 3))).clip(0, 255).astype(np.uint8)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.remap(flat, np.nan_to_num(U, nan=-10).astype(np.float32), np.nan_to_num(V, nan=-10).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    m = np.isfinite(U)[..., None]
    img = np.where(m, img, bg)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = (img.astype(np.float32) + rng.normal(0, 2.0, img.shape)).clip(0, 255).astype(np.uint8)
    return img


def errors(cam, paper, D, mx, my):
    """펴진 결과의 지도 (원본 좌표) -> 페이지 좌표 정답과의 비교."""
    h, w = mx.shape
    ok = (mx >= 0) & (my >= 0) & (mx < FRAME[0]) & (my < FRAME[1])
    U, V = cast(cam, paper, D, mx.astype(np.float64), my.astype(np.float64))
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    inner = np.zeros((h, w), bool)
    inner[int(.05 * h):int(.95 * h), int(.05 * w):int(.95 * w)] = True
    m = ok & inner & np.isfinite(U)
    if m.sum() < 100:
        return np.nan, np.nan, 0.0
    A = np.stack([u[m], v[m], np.ones(m.sum())], 1)
    cu, *_ = np.linalg.lstsq(A, U[m], rcond=None)
    cv_, *_ = np.linalg.lstsq(A, V[m], rcond=None)
    k = 1000.0 / paper.h
    return (float(np.abs(V[m] - A @ cv_).mean() * k), float(np.abs(U[m] - A @ cu).mean() * k),
            float((ok & inner).sum() / inner.sum()))


SHAPES = {   # 접선 각도 φ(t), t = 호 길이 / 폭
    "bulge": (lambda t: 0.55 * np.cos(np.pi * t), "y"),
    "book": (lambda t: 0.9 * (1 - t) ** 3 - 0.05, "y"),
    "curl": (lambda t: -0.9 * np.clip(t - 0.55, 0, None) / 0.45 * 1.2, "y"),
    "wave_x": (lambda t: 0.35 * np.sin(2 * np.pi * t), "x"),
}


def scene(flat, shape, baseline, rng, n=5):
    h, w = flat.shape[:2]
    phi, axis = SHAPES[shape]
    paper = Paper(w, h, phi, axis)
    K = intrinsics((FRAME[1], FRAME[0]))
    D = K[0, 0] * h / (0.78 * FRAME[1])
    C0 = np.array([0.03 * D, -0.12 * D, 0.0])                # 기준: 살짝 아래에서 비스듬히
    cams = []
    for i in range(n):
        if i == n // 2:
            C = C0
        else:
            ang = 2 * np.pi * i / n + rng.uniform(-0.4, 0.4)
            C = C0 + baseline * D * np.array([np.cos(ang), np.sin(ang), 0.3 * rng.uniform(-1, 1)])
        tgt = rng.normal(0, 0.01 * D, 3) * (i != n // 2)
        cams.append(Camera(C, look_at(C, tgt + np.array([0, 0, D]), roll=rng.normal(0, 0.01) * (i != n // 2)), K))
    return paper, K, D, cams


def homography_maps(quad, ow, oh):
    dst = np.float32([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]])
    H = cv2.getPerspectiveTransform(dst, np.float32(quad))
    u, v = np.meshgrid(np.arange(ow, dtype=np.float32), np.arange(oh, dtype=np.float32))
    p = cv2.perspectiveTransform(np.stack([u, v], -1).reshape(-1, 1, 2), H).reshape(oh, ow, 2)
    return p[..., 0], p[..., 1], H


def main(quick=False):
    keys = ("cv19_05", "cv19_19") if quick else ("cv19_05", "cv19_11", "cv19_19", "cv19_12")
    shapes = ("book", "bulge") if quick else tuple(SHAPES)
    baselines = (0.03,) if quick else (0.01, 0.03, 0.06)
    rows, tiles = [], []
    for key in keys:
        flat, _ = resize_max(scan(load_image(key), level=1).warped, 1000)
        h, w = flat.shape[:2]
        for shp in shapes:
            for bl in baselines:
                rng = np.random.default_rng(zlib.crc32(f"{key}/{shp}/{bl}".encode()))
                paper, K, D, cams = scene(flat, shp, bl, rng)
                frames = [render(flat, c, paper, D, rng) for c in cams]
                ref = len(cams) // 2
                cam = cams[ref]
                corners = np.array([paper.point(U, V) for U, V in ((0, 0), (w, 0), (w, h), (0, h))])
                corners[:, 2] = D - corners[:, 2]
                quad = cam.project(corners)
                row = {"id": key, "shape": shp, "baseline": bl}
                ow, oh = w, h
                mx, my, H = homography_maps(quad, ow, oh)
                ey, ex, _ = errors(cam, paper, D, mx, my)
                row.update(err_y_L1=round(ey, 2), err_x_L1=round(ex, 2))
                warped = cv2.remap(frames[ref], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                outs = {"L1": warped}
                t0 = time.time()
                dw, dinfo, maps = dewarp_surface(warped, return_maps=True)
                row["t_L2"] = round(time.time() - t0, 2)
                if maps is not None:
                    gx, gy = maps
                    p = cv2.perspectiveTransform(np.stack([gx, gy], -1).reshape(-1, 1, 2).astype(np.float32),
                                                 H).reshape(gx.shape[0], gx.shape[1], 2)
                    ey, ex, _ = errors(cam, paper, D, p[..., 0], p[..., 1])
                    row.update(err_y_L2=round(ey, 2), err_x_L2=round(ex, 2), L2_model=dinfo.get("model", ""))
                    outs["L2"] = dw
                else:
                    row.update(err_y_L2=row["err_y_L1"], err_x_L2=row["err_x_L1"], L2_model="none")
                t0 = time.time()
                out, info, mm = multiview_dewarp(frames, ref, quad, out_height=oh, return_maps=True)
                row["t_L3"] = round(time.time() - t0, 2)
                row.update({k: info.get(k) for k in ("tracks", "parallax", "ba_rms", "strain", "reason")})
                if out is not None:
                    ey, ex, cov = errors(cam, paper, D, *mm)
                    row.update(err_y_L3=round(ey, 2), err_x_L3=round(ex, 2), cover_L3=round(cov, 3))
                    outs["L3"] = out
                rows.append(row)
                print(row, flush=True)
                if key == "cv19_05" and bl == 0.03 and shp in ("book", "curl", "bulge"):
                    t = [cv2.resize(frames[ref], (450, 600))]
                    for k in ("L1", "L2", "L3"):
                        if k in outs:
                            im = cv2.resize(outs[k], (int(600 * outs[k].shape[1] / outs[k].shape[0]), 600))
                            t.append(cv2.putText(im, f"{shp}: {k}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2))
                    tiles.append(np.hstack(t))
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    name = "multiview_eval_quick.csv" if quick else "multiview_eval.csv"
    with open(os.path.join(RESULTS, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    for bl in baselines:
        sel = [r for r in rows if r["baseline"] == bl]
        msg = [f"baseline {bl}:"]
        for m in ("L1", "L2", "L3"):
            ey = [r[f"err_y_{m}"] for r in sel if f"err_y_{m}" in r]
            ex = [r[f"err_x_{m}"] for r in sel if f"err_x_{m}" in r]
            msg.append(f"{m} y {np.mean(ey):.2f} x {np.mean(ex):.2f} (n={len(ey)})")
        print("  ".join(msg))
    if tiles and not quick:
        wmax = max(t.shape[1] for t in tiles)
        grid = np.vstack([np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0)), constant_values=255) for t in tiles])
        cv2.imwrite(os.path.join(FIGURES, "multiview_eval.jpg"), cv2.resize(grid, None, fx=0.6, fy=0.6),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(quick=len(sys.argv) > 1 and sys.argv[1] == "quick")
