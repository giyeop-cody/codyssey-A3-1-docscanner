"""Level 2 곡률 보정 실험.

표준 20장에는 책처럼 한 방향으로 휜 문서가 없다 (구겨짐 02, 04 만 있음).
그래서 두 가지로 나눠 본다.
  A) 합성 곡률: 이미 펴진 스캔본(05, 11, 19, 12)에 원통형 곡률을 입혀 텍스트 라인 처짐(bow)이
     dewarp 전후로 어떻게 변하는지 잰다. 원통형(한 방향) 과 양방향 곡률을 비교한다.
  B) 실제 구겨짐: 02, 04 에 Level 1 결과 + dewarp 를 적용해 본다 (Level 3: 기록과 분석).
출력: results/dewarp_eval.csv, results/figures/dewarp_synthetic.png, results/figures/dewarp_crumpled.png
"""
from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

from common import FIGURES, OUTPUT, RESULTS, load_image
from docscan.dewarp import (displacement_field, dewarp_surface, straightness, surface_dewarp_maps,
                            text_lines)
from docscan.pipeline import scan
from docscan.preprocess import resize_max, scan_binarize


def cylinder_warp(img: np.ndarray, amp: float, two_way: float = 0.0, wave: float = 0.0) -> np.ndarray:
    """원통형(가로 방향으로만 휨) 곡률을 흉내 낸다.

    dst(u, v) = src(u + dx, v + dy)
      dy = amp * (1 - (2u/W - 1)^2) * (0.6 + 0.8 v/H)   # 가로줄이 아치 모양, 아래로 갈수록 더 휨(원근)
      dx = two_way * sin(pi v / H) * (2u/W - 1)          # 양방향 곡률: 세로줄도 휜다
      wave: (9차) 가로줄이 1.5 주기로 요동치는 물결 (dy 에 wave * sin(3 pi u / W) 를 더함)
    """
    h, w = img.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xn = 2 * u / w - 1
    dy = amp * (1 - xn ** 2) * (0.6 + 0.8 * v / h) + wave * np.sin(3 * np.pi * u / w) * (0.6 + 0.8 * v / h)
    dx = two_way * np.sin(np.pi * v / h) * xn * (1 - xn ** 2) * 2.6
    return cv2.remap(img, u + dx, v - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def bow(img):
    return straightness(scan_binarize(img))


def synthetic_fields(h, w, amp, two_way, wave=0.0):
    """cylinder_warp 와 같은 변위 (정답). curved(u, v) = flat(u + dx(u, v), v - dy(u, v))"""
    def dy(U, V):
        return (amp * (1 - (2 * U / w - 1) ** 2) + wave * np.sin(3 * np.pi * U / w)) * (0.6 + 0.8 * V / h)

    def dx(U, V):
        xn = 2 * U / w - 1
        return two_way * np.sin(np.pi * V / h) * xn * (1 - xn ** 2) * 2.6
    return dy, dx


def flow_error(X, Y, dy, dx, h, w):
    """정답 변위로 잰 잔여 오차 (높이 1000 기준 px). bow 와 달리 자기 채점이 아니다.

    out(u, v) = curved(X, Y) = flat(X + dx(X, Y), Y - dy(X, Y)) 가 flat(u, v) 와 같아야 한다.
    라인마다 어느 높이로 펼지는 정할 수 없으므로 세로 잔차는 행마다 중앙값을 빼고 (곧기만 본다),
    가로 잔차는 열마다 중앙값을 뺀다. 가장자리 3% 는 제외.
    """
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    ry = Y - dy(X, Y) - v
    ry -= np.median(ry, axis=1, keepdims=True)
    rx = X + dx(X, Y) - u
    rx -= np.median(rx, axis=0, keepdims=True)
    m = np.zeros((h, w), bool)
    m[int(.03 * h):int(.97 * h), int(.03 * w):int(.97 * w)] = True
    s = 1000.0 / h
    return (float(np.abs(ry[m]).mean() * s), float(np.percentile(np.abs(ry[m]), 95) * s),
            float(np.abs(rx[m]).mean() * s))


def maps_lines(img):
    """예전 방식 (라인별 2차식 + 라인 사이 선형 보간) 의 remap 좌표."""
    h, w = img.shape[:2]
    lines = text_lines(scan_binarize(img))
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    if len(lines) < 4:
        return u, v
    d = displacement_field(img.shape, lines, smooth=max(h, w) / 150)
    return u, v + d


def maps_surface(img):
    h, w = img.shape[:2]
    lines = text_lines(scan_binarize(img))
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    if len(lines) < 4:
        return u, v, {}
    maps, info = surface_dewarp_maps(img.shape, lines)
    if maps is None:
        return u, v, {}
    return maps[0].astype(np.float64), maps[1].astype(np.float64), info


def main():
    rows = []
    panels = []
    for key in ("cv19_05", "cv19_11", "cv19_19", "cv19_12"):
        # 평평한 원본: Level 1 출력을 그 자리에서 만든다 (output/ 의 파일은 Level 2 결과라 다른 실험과 함께 돌면 바뀐다)
        flat = scan(load_image(key), level=1).warped
        flat, _ = resize_max(flat, 1200)
        h, w = flat.shape[:2]
        for amp_ratio, two, wv in ((0.0, 0, 0), (0.01, 0, 0), (0.02, 0, 0), (0.04, 0, 0), (0.02, 1, 0), (0.04, 1, 0),
                                   (0.0, 0, 0.004), (0.0, 0, 0.008)):
            amp = amp_ratio * h
            curved = cylinder_warp(flat, amp, two_way=amp if two else 0.0, wave=wv * h)
            dy, dx = synthetic_fields(h, w, amp, amp if two else 0.0, wv * h)
            b0 = bow(curved)
            row = {"id": key, "amp_ratio": amp_ratio, "two_way": bool(two), "wave": wv, "n_lines": b0["n_lines"],
                   "bow_before": None if b0["bow"] is None else round(b0["bow"], 2)}
            u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            e0 = flow_error(u, v, dy, dx, h, w)
            row.update(err_y_none=round(e0[0], 2), p95_y_none=round(e0[1], 2), err_x_none=round(e0[2], 2))
            outs = {}
            for name in ("lines", "surface"):
                if name == "lines":
                    X, Y = maps_lines(curved)
                    model = ""
                else:
                    X, Y, info = maps_surface(curved)
                    model = info.get("model", "")
                fixed = cv2.remap(curved, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
                b1 = bow(fixed)
                e = flow_error(X, Y, dy, dx, h, w)
                row.update({f"bow_{name}": None if b1["bow"] is None else round(b1["bow"], 2),
                            f"err_y_{name}": round(e[0], 2), f"p95_y_{name}": round(e[1], 2),
                            f"err_x_{name}": round(e[2], 2)})
                if name == "surface":
                    row["surface_model"] = str(model)
                    row["cv_err"] = info.get("cv_err")
                    row["flat_err"] = info.get("flat_err")
                outs[name] = (fixed, b1)
            rows.append(row)
            print(row)
            if key == "cv19_05" and amp_ratio in (0.04,):
                panels.append((f"{'two-way' if two else 'cylinder'} amp={amp_ratio}", curved, outs, b0))

    # 실제 구겨짐 (Level 1 결과 위에 dewarp)
    crumpled = []
    for key in ("cv19_02", "cv19_04"):
        res = scan(load_image(key), level=1)
        w0, _ = resize_max(res.warped, 1200)
        b0 = bow(w0)
        fixed, info = dewarp_surface(w0)
        b1 = bow(fixed)
        rows.append({"id": key, "amp_ratio": "real_crumple", "two_way": True, "n_lines": b0["n_lines"],
                     "bow_before": None if b0["bow"] is None else round(b0["bow"], 2),
                     "bow_surface": None if b1["bow"] is None else round(b1["bow"], 2),
                     "surface_model": str(info.get("model", info.get("reason", "")))})
        print(rows[-1], json.dumps(info))
        crumpled.append((key, w0, fixed, b0, b1))

    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(RESULTS, "dewarp_eval.csv"), "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    def tile(img, title, H=520):
        t = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
        if t.ndim == 2:
            t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(t, (0, 0), (t.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(t, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.hstack([t, np.full((H, 8, 3), 255, np.uint8)])

    def lines_overlay(img):
        vis = img.copy()
        for xs, ys in text_lines(scan_binarize(img)):
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(vis, [pts], False, (0, 0, 255), 2)
        return vis

    def fmt(b):
        return "n/a" if b["bow"] is None else f"{b['bow']:.1f}"

    tiles = []
    for name, curved, outs, b0 in panels:
        tiles.append(tile(lines_overlay(curved), f"{name} bow={fmt(b0)}"))
        for m, (fixed, b1) in outs.items():
            tiles.append(tile(lines_overlay(fixed), f"{m} bow={fmt(b1)}"))
    cv2.imwrite(os.path.join(FIGURES, "dewarp_synthetic.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    tiles = []
    for key, w0, fixed, b0, b1 in crumpled:
        tiles.append(tile(lines_overlay(w0), f"{key[-2:]} L1 bow={fmt(b0)}"))
        tiles.append(tile(lines_overlay(fixed), f"{key[-2:]} +surface dewarp bow={fmt(b1)}"))
    cv2.imwrite(os.path.join(FIGURES, "dewarp_crumpled.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
