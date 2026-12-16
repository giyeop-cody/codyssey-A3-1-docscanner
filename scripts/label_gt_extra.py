"""추가 원근 예제(data/extra/persp)의 정답 꼭짓점. 방법은 label_gt.py 와 같다.

시작점(data/extra_gt_approx.json)은 Level 1 검출 결과를 눈으로 확인한 것(seed:detector) 또는 손으로 잡은 것(manual).
정밀화는 검출기와 무관하게 Canny(20/60) 엣지점 직선 피팅으로 하고, results/figures/gt_check_extra/ 로 다시 눈으로 검수한다.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from docscan.preprocess import resize_max, to_gray  # noqa: E402
from label_gt import check_image, refine  # noqa: E402


def main():
    approx = json.load(open(os.path.join(ROOT, "data", "extra_gt_approx.json"), encoding="utf-8"))
    out = {"_comment": "원본 해상도 좌표, 좌상-우상-우하-좌하. null = 평가 제외.",
           "_excluded": approx.get("_excluded", {}), "_norefine": approx.get("_norefine", {}), "_source": approx.get("_source", {})}
    check_dir = os.path.join(ROOT, "results", "figures", "gt_check_extra")
    os.makedirs(check_dir, exist_ok=True)
    for key, val in approx.items():
        if key.startswith("_"):
            continue
        if val is None:
            out[key] = None
            continue
        path = glob.glob(os.path.join(ROOT, "data", "extra", "persp", key + ".*"))[0]
        img = cv2.imread(path)
        small, s = resize_max(img, 1000)
        if key in approx.get("_norefine", {}):
            q = np.asarray(val, dtype=float)
        else:
            q = refine(to_gray(small), val)
        shift = np.abs(q - np.asarray(val, dtype=float)).max()
        print(f"{key}: refined (max shift {shift:.1f}px)")
        check_image(small, q, os.path.join(check_dir, f"{key}.jpg"))
        out[key] = np.round(q / s, 1).tolist()
    with open(os.path.join(ROOT, "data", "extra_gt_corners.json"), "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
