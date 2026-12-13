#!/usr/bin/env python3
"""펴기(dewarp) 단계만 떼어 내어 잰다 — 검출·자르기 노이즈 없이.

정닁 사각형으로 원근 보정까지 해 두고 dewarp_surface 만 돌린 뒤 평평한 정답과 비교한다.
    .venv/bin/python scripts/probe_dewarp.py            # 16장, 기본 설정
    .venv/bin/python scripts/probe_dewarp.py --toggle LINE_EXTEND False
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_dewarp import _iou, bow_of, ink_iou                               # noqa: E402
from docscan import dewarp as DW                                             # noqa: E402
from docscan.geometry import order_points, warp                              # noqa: E402
from docscan.preprocess import scan_binarize                                 # noqa: E402

DATA = os.path.join(ROOT, "data", "synth_bookwarp")
PAGES = sorted(p for p in glob.glob(os.path.join(DATA, "book_*.png")) if not p.endswith("_gt.png"))


def ink(img):
    return (scan_binarize(img) < 128).astype(np.uint8)


def wide_iou(a, b, r=64):
    """여백 잘림 차이를 빼고 글자 위치만 비교한다 (배율 고정, 이동은 위상 상관으로 잰다)."""
    if a.sum() < 50 or b.sum() < 50:
        return 0.0
    best = 0.0
    for dy in range(-r, r + 1, step):
        for dx in range(-r, r + 1, step):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            best = max(best, _iou(cv2.warpAffine(a, M, (b.shape[1], b.shape[0])), b))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toggle", nargs=2, action="append", default=[], metavar=("NAME", "VALUE"))
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    for name, val in a.toggle:
        mod = DW
        if name.startswith("CS."):          # cubic_sheet 모듈 상수
            from docscan import cubic_sheet as CS
            mod, name = CS, name[3:]
        setattr(mod, name, {"True": True, "False": False}.get(val, val))

    idx = json.load(open(os.path.join(DATA, "index.json")))["pages"]
    ious, bows = [], []
    for i in range(min(a.n, len(PAGES))):
        photo = cv2.imread(PAGES[i])
        name = os.path.basename(PAGES[i])[:-4]
        gt = cv2.imread(os.path.join(DATA, idx[name]["gt"]))
        q = order_points(np.array(idx[name]["quad"], np.float64))
        wr = warp(photo, q, size=(gt.shape[1], gt.shape[0]))[0]
        out, info = DW.dewarp_surface(wr)
        iou, bow = wide_iou(ink(out), ink(gt)), bow_of(out)
        ious.append(iou)
        bows.append(bow)
        print(f"{i:2d} lines={info.get('n_lines', 0):2d} {info.get('method', '-'):<12} "
              f"ink={iou:.3f} bow={bow:5.2f}")
    print(f"\nink {np.mean(ious):.4f}   bow {np.mean(bows):.3f}   (n={len(ious)})")


if __name__ == "__main__":
    main()
