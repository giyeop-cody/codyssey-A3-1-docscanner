#!/usr/bin/env python3
"""(26차) cv19 20장의 L1/L3/L4 출력에서 '사진 밖 흰 채움' 픽셀 비율을 잰다.

    .venv/bin/python scripts/probe_cv19_white.py
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.pipeline import scan  # noqa: E402

DATA = os.path.join(ROOT, "data", "images_recovered")


def white_frac(im):
    if im is None:
        return float("nan")
    white = (im == 255).all(axis=2)
    return float(white.mean())


def main():
    print("name     L1     L3     L4   (share of exact-white pixels = photo-outside fill)")
    for i in range(1, 21):
        n = f"{i:02d}"
        img = cv2.imread(os.path.join(DATA, f"cv19_cv19_{n}.png"))
        vals = []
        for lv in (1, 3, 4):
            r = scan(img, level=lv, enhance_output=False)
            vals.append(white_frac(r.warped))
        print(f"cv19_{n}  " + "  ".join(f"{v:5.3f}" for v in vals))


if __name__ == "__main__":
    main()
