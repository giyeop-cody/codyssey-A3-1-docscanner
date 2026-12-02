"""Level 2 곡률 보정 실험.

표준 20장에는 책처럼 한 방향으로 휜 문서가 없다 (구겨짐 02, 04 만 있음).
그래서 두 가지로 나눠 본다.
  A) 합성 곡률: 이미 펴진 스캔본(05, 11, 19, 12)에 원통형 곡률을 입혀 텍스트 라인 처짐(bow)이
     dewarp 전후로 어떻게 변하는지 잰다. 원통형(한 방향) 과 양방향 곡률을 비교한다.
  B) 실제 구겨짐: 02, 04 에 Level 1 결과 + dewarp 를 적용해 본다 (Level 3: 기록과 분석).
출력: results/dewarp_eval.csv, figures/dewarp_synthetic.png, figures/dewarp_crumpled.png
"""
from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

from common import FIGURES, OUTPUT, RESULTS, load_image
from docscan.dewarp import dewarp, straightness, text_lines
from docscan.pipeline import scan
from docscan.preprocess import resize_max, scan_binarize


def cylinder_warp(img: np.ndarray, amp: float, two_way: float = 0.0) -> np.ndarray:
    """원통형(가로 방향으로만 휨) 곡률을 흉내 낸다.

    dst(u, v) = src(u + dx, v + dy)
      dy = amp * (1 - (2u/W - 1)^2) * (0.6 + 0.8 v/H)   # 가로줄이 아치 모양, 아래로 갈수록 더 휨(원근)
      dx = two_way * sin(pi v / H) * (2u/W - 1)          # 양방향 곡률: 세로줄도 휜다
    """
    h, w = img.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xn = 2 * u / w - 1
    dy = amp * (1 - xn ** 2) * (0.6 + 0.8 * v / h)
    dx = two_way * np.sin(np.pi * v / h) * xn * (1 - xn ** 2) * 2.6
    return cv2.remap(img, u + dx, v - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def bow(img):
    return straightness(scan_binarize(img))


def main():
    rows = []
    panels = []
    for key in ("cv19_05", "cv19_11", "cv19_19", "cv19_12"):
        flat = cv2.imread(os.path.join(OUTPUT, f"{key}_warped.jpg"))
        if flat is None:
            flat = scan(load_image(key), level=1).warped
        flat, _ = resize_max(flat, 1200)
        h = flat.shape[0]
        for amp_ratio, two in ((0.0, 0), (0.01, 0), (0.02, 0), (0.04, 0), (0.02, 1), (0.04, 1)):
            amp = amp_ratio * h
            curved = cylinder_warp(flat, amp, two_way=amp if two else 0.0)
            b0 = bow(curved)
            fixed, info = dewarp(curved)
            b1 = bow(fixed)
            rows.append({"id": key, "amp_ratio": amp_ratio, "two_way": bool(two), "n_lines": b0["n_lines"],
                         "bow_before": None if b0["bow"] is None else round(b0["bow"], 2),
                         "bow_after": None if b1["bow"] is None else round(b1["bow"], 2),
                         "applied": info.get("applied", False)})
            print(rows[-1])
            if key == "cv19_05" and amp_ratio in (0.04,):
                panels.append((f"{'two-way' if two else 'cylinder'} amp={amp_ratio}", curved, fixed, b0, b1))

    # 실제 구겨짐 (Level 1 결과 위에 dewarp)
    crumpled = []
    for key in ("cv19_02", "cv19_04"):
        res = scan(load_image(key), level=1)
        w0, _ = resize_max(res.warped, 1200)
        b0 = bow(w0)
        fixed, info = dewarp(w0)
        b1 = bow(fixed)
        rows.append({"id": key, "amp_ratio": "real_crumple", "two_way": True, "n_lines": b0["n_lines"],
                     "bow_before": None if b0["bow"] is None else round(b0["bow"], 2),
                     "bow_after": None if b1["bow"] is None else round(b1["bow"], 2),
                     "applied": info.get("applied", False)})
        print(rows[-1], json.dumps(info))
        crumpled.append((key, w0, fixed, b0, b1))

    with open(os.path.join(RESULTS, "dewarp_eval.csv"), "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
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
    for name, curved, fixed, b0, b1 in panels:
        tiles.append(tile(lines_overlay(curved), f"{name} bow={fmt(b0)}"))
        tiles.append(tile(lines_overlay(fixed), f"dewarped bow={fmt(b1)}"))
    cv2.imwrite(os.path.join(FIGURES, "dewarp_synthetic.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    tiles = []
    for key, w0, fixed, b0, b1 in crumpled:
        tiles.append(tile(lines_overlay(w0), f"{key[-2:]} L1 bow={fmt(b0)}"))
        tiles.append(tile(lines_overlay(fixed), f"{key[-2:]} +dewarp bow={fmt(b1)}"))
    cv2.imwrite(os.path.join(FIGURES, "dewarp_crumpled.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
