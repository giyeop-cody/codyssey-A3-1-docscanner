#!/usr/bin/env python3
"""실패 장(docunet invalid 22장) 에 대해 후보 사각형과 점수를 덤프한다.

    python3 scripts/diag_invalid.py            # .tmp/diag/<name>.jpg (원본 + 상위 후보 색상별)
"""
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.pipeline import detect_quad, GATE_QUALITY  # noqa: E402

REC = os.path.join(ROOT, "data", "images_recovered")
OUT = os.path.join(ROOT, ".tmp", "diag")
COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]


def load(name):
    im = cv2.imread(os.path.join(REC, f"docunet_{name}.png"))
    h, w = im.shape[:2]
    k = 1000.0 / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [r["image"] for r in csv.DictReader(open(os.path.join(ROOT, "results/compare/index.csv")))
            if r["valid"] == "False"]
    for name in rows:
        im = load(name)
        q, stage, sup, valid, reason, steps, cands = detect_quad(im)
        canvas = im.copy()
        info = [f"{name}  {stage}  q={sup:.2f}  {reason}"]
        for i, c in enumerate(cands[:4]):
            col = COLORS[i % len(COLORS)]
            cv2.polylines(canvas, [np.round(c.quad).astype(np.int32)], True, col, 2 if i == 0 else 1)
            info.append(f"{i}:{c.method} q={c.quality:.2f} comb={c.combined:.2f} "
                        f"valid={c.valid} {getattr(c, 'why', '')}")
        cv2.imwrite(os.path.join(OUT, f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("\n".join(info))
        print("-" * 60)


if __name__ == "__main__":
    main()
