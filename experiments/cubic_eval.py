"""(11차) 3차 곡면(cubic sheet) 펴기 vs 2D 곡면 펴기: 3차원으로 휜 종이를 렌더링해 정답 좌표로 잰다.

렌더링: 평평한 페이지(Level 1 결과)를 Z(X) 로 휜 종이에 붙이고 (종이는 늘어나지 않으므로 페이지 가로 좌표 = 호 길이)
카메라로 찍는다. 펴진 결과의 각 픽셀이 페이지의 어디를 읽는지 정답으로 계산해
  err_y: 세로 잔차 (행마다 중앙값을 뺌, 곧기),
  err_x: 가로 잔차 (영상 전체에 1차식 u → U 를 맞춘 뒤의 잔차: 전체 배율은 정할 수 없으므로 빼고, 휜 곳의 눌림만 본다)
를 높이 1000 px 기준으로 낸다. 기존 dewarp_eval 의 가로 오차는 열마다 중앙값을 빼서 가로 눌림을 보지 못한다.

출력: results/cubic_eval.csv, results/figures/cubic_eval.jpg
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import FIGURES, RESULTS, load_image  # noqa: E402
from docscan.cubic_sheet import Sheet, arc_table, fit_sheet, invert, sheet_maps  # noqa: E402
from docscan.dewarp import surface_dewarp_maps, text_lines  # noqa: E402
from docscan.pipeline import scan  # noqa: E402
from docscan.preprocess import resize_max, scan_binarize  # noqa: E402


def arc(sh, th, X):
    Xg, A = arc_table(sh, th, span=1.0)
    return np.interp(X, Xg, A)


def render(flat, th):
    h, w = flat.shape[:2]
    sh = Sheet(flat.shape)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    X, Y = invert(sh, th, u.ravel(), v.ravel())
    U = arc(sh, th, X) + sh.c[0]
    mx, my = U.reshape(h, w).astype(np.float32), (Y + sh.c[1]).reshape(h, w).astype(np.float32)
    return cv2.remap(flat, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def errors(th, shape, MX, MY):
    h, w = shape[:2]
    sh = Sheet(shape)
    X, Y = invert(sh, th, MX.ravel().astype(np.float64), MY.ravel().astype(np.float64))
    U = (arc(sh, th, X) + sh.c[0]).reshape(h, w)
    V = (Y + sh.c[1]).reshape(h, w)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    m = np.zeros((h, w), bool)
    m[int(.05 * h):int(.95 * h), int(.05 * w):int(.95 * w)] = True
    ry = V - v
    ry -= np.median(ry, axis=1, keepdims=True)
    c = np.polyfit(u[m], U[m], 1)
    rx = U - np.polyval(c, u)
    k = 1000.0 / h
    return float(np.abs(ry[m]).mean() * k), float(np.abs(rx[m]).mean() * k)


CASES = [  # (이름, θ = [rx, ry, rz, tx, ty, α, β])
    ("bulge", [0, 0, 0, 0, 0, 0.35, -0.35]),
    ("book", [0.05, 0, 0, 0, 0, 0.7, -0.15]),
    ("curl_right", [0, 0, 0.02, 0, 0, 0.05, -0.6]),
    ("tilted", [0.12, 0.05, 0, 0, 0, 0.4, -0.4]),
]


def main():
    rows, tiles = [], []
    for key in ("cv19_05", "cv19_11", "cv19_19", "cv19_12"):
        flat, _ = resize_max(scan(load_image(key), level=1).warped, 1200)
        h, w = flat.shape[:2]
        for name, th in CASES:
            th = np.array(th, float)
            curved = render(flat, th)
            lines = text_lines(scan_binarize(curved))
            u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            row = {"id": key, "case": name, "n_lines": len(lines)}
            ey, ex = errors(th, curved.shape, u, v)
            row.update(err_y_none=round(ey, 2), err_x_none=round(ex, 2))
            outs = {"none": curved}
            maps, info = surface_dewarp_maps(curved.shape, lines) if len(lines) >= 4 else (None, {})
            if maps is not None:
                ey, ex = errors(th, curved.shape, *maps)
                row.update(err_y_surface=round(ey, 2), err_x_surface=round(ex, 2))
                outs["surface"] = cv2.remap(curved, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tf, _ = fit_sheet(lines, curved.shape) if len(lines) >= 4 else (None, None)
            if tf is not None:
                mx, my = sheet_maps(tf, curved.shape)
                ey, ex = errors(th, curved.shape, mx, my)
                row.update(err_y_cubic=round(ey, 2), err_x_cubic=round(ex, 2),
                           theta=" ".join(f"{t:.3f}" for t in tf))
                outs["cubic"] = cv2.remap(curved, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rows.append(row)
            print(row, flush=True)
            if key == "cv19_05" and name in ("book", "curl_right"):
                tiles.append([cv2.putText(cv2.resize(outs[k], (w * 600 // h, 600)), f"{name}: {k}", (10, 30),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                              for k in ("none", "surface", "cubic") if k in outs])
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RESULTS, "cubic_eval.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    for m in ("none", "surface", "cubic"):
        ey = [r[f"err_y_{m}"] for r in rows if f"err_y_{m}" in r]
        ex = [r[f"err_x_{m}"] for r in rows if f"err_x_{m}" in r]
        print(m, "err_y mean", round(float(np.mean(ey)), 2), "err_x mean", round(float(np.mean(ex)), 2), len(ey))
    if tiles:
        grid = np.vstack([np.hstack(t) for t in tiles])
        cv2.imwrite(os.path.join(FIGURES, "cubic_eval.jpg"), cv2.resize(grid, None, fx=0.6, fy=0.6),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
