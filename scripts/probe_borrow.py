#!/usr/bin/env python3
"""빌려온 생각들을 합성 정답 데이터로 잰다 (data/synth_bookwarp, 16장).

정답이 정확히 알려진 합성 장면이라 '이 변화가 좋은가'를 숫자로 답할 수 있다.
    .venv/bin/python scripts/probe_borrow.py            # 기준선
    .venv/bin/python scripts/probe_borrow.py --item 선별 # 항목만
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

from eval_dewarp import bow_of, ink_iou                                    # noqa: E402
from docscan.preprocess import resize_max, scan_binarize                   # noqa: E402
from docscan.geometry import order_points                                  # noqa: E402
from docscan.pipeline import detect_quad, scan                             # noqa: E402

DATA = os.path.join(ROOT, "data", "synth_bookwarp")
PAGES = sorted(glob.glob(os.path.join(DATA, "book_*.png")))
PAGES = [p for p in PAGES if not p.endswith("_gt.png")]


def load(i):
    photo = cv2.imread(PAGES[i])
    idx = json.load(open(os.path.join(DATA, "index.json")))["pages"]
    name = os.path.basename(PAGES[i])[:-4]
    quad = np.array(idx[name]["quad"], np.float64)
    gt = cv2.imread(os.path.join(DATA, idx[name]["gt"]))
    return photo, order_points(quad), gt


def ink(img):
    """잉크 마스크(글자=1). 크기가 달라도 ink_iou 가 맞춰 준다."""
    b = scan_binarize(img)
    return (b < 128).astype(np.uint8)


def corner_err(quad, gt_quad, shape, work_side=1000.0):
    """꼭짓점 오차 (작업 해상도 1000 기준 px)."""
    k = work_side / max(shape[:2])
    a = np.asarray(quad, np.float64) * k
    b = np.asarray(gt_quad, np.float64) * k
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def dewarp_metrics(photo, gt):
    res = scan(photo, level=3, aspect_mode="edges")
    out = res.clean if res.clean is not None else res.scan
    if out is None:
        return 0.0, float("nan")
    return ink_iou(ink(out), ink(gt)), bow_of(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--item", default="base")
    a = ap.parse_args()
    rows = []
    for i in range(min(a.n, len(PAGES))):
        photo, gt_quad, gt = load(i)
        small, s = resize_max(photo, 1000)
        q, stage, qual, valid, reason, steps, cands = detect_quad(small, level=1)
        ce = corner_err(q / s, gt_quad, photo.shape) if q is not None else float("nan")
        iou, bow = dewarp_metrics(photo, gt)
        rows.append((i, stage, valid, ce, iou, bow))
        print(f"{i:2d} {stage:<18} valid={int(valid)} corner={ce:6.2f} ink={iou:.3f} bow={bow:5.2f}")
    ce = np.array([r[3] for r in rows], float)
    iou = np.array([r[4] for r in rows], float)
    bow = np.array([r[5] for r in rows], float)
    print(f"\n[{a.item}] valid {int(sum(r[2] for r in rows))}/{len(rows)}  "
          f"corner {np.nanmean(ce):.2f}px  ink {np.nanmean(iou):.4f}  bow {np.nanmean(bow):.3f}")


if __name__ == "__main__":
    main()
