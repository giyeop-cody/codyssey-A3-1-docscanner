#!/usr/bin/env python3
"""검출 정답(GT) 대비 IoU 를 재는 회귀 평가기.

평가 대상 (compare 에서 복구한 data/images_recovered/*.png, 긴 변 1000 작업 좌표):
  - docunet invalid 22장 : data/docunet_gt_corners.json
  - cv19 20장 + dewarp(ex_d*) 15장 : data/gt_approx.json  (긴 변 1000 작업 좌표)

    python3 scripts/eval_detect.py                     # 전체, 요약만
    python3 scripts/eval_detect.py --detail            # 장별 IoU·코너 오차
    python3 scripts/eval_detect.py --rules mask,hough  # 특정 규칙 조합
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.geometry import order_points  # noqa: E402
from docscan.pipeline import GATE_QUALITY, detect_quad  # noqa: E402

REC = os.path.join(ROOT, "data", "images_recovered")


def load(dataset: str, name: str) -> np.ndarray:
    im = cv2.imread(os.path.join(REC, f"{dataset}_{name}.png"))
    h, w = im.shape[:2]
    k = 1000.0 / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC)


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    """두 사각형(볼록)의 IoU. 화면 밖 꼭짓점은 잘라서 계산한다."""
    h, w = 1000, 1000
    A, B = order_points(np.asarray(a, np.float32)), order_points(np.asarray(b, np.float32))
    ok, inter = cv2.intersectConvexConvex(A.astype(np.float32), B.astype(np.float32))
    if not ok:
        return 0.0
    ia = float(np.abs(cv2.contourArea(inter))) if inter is not None else 0.0
    aa = float(np.abs(cv2.contourArea(A)))
    ab = float(np.abs(cv2.contourArea(B)))
    return float(ia / max(aa + ab - ia, 1e-6))


def gt_table() -> dict[str, np.ndarray]:
    out = {}
    ap = json.load(open(os.path.join(ROOT, "data", "gt_approx.json"), encoding="utf-8"))
    for k, v in ap.items():
        if k.startswith("_") or v is None or v == "full_frame":
            continue
        out[k] = np.asarray(v, np.float64)
    dg = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners.json"), encoding="utf-8"))
    for k, v in dg.items():
        if k.startswith("_") or v is None:
            continue
        out[k] = np.asarray(v, np.float64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--rules", default=None)
    ap.add_argument("--dump", default=None, help="결과 CSV 경로")
    args = ap.parse_args()
    rules = tuple(args.rules.split(",")) if args.rules else None

    gt = gt_table()
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/compare/index.csv")))]
    rec = []
    for r in rows:
        name = r["image"] if r["dataset"] != "docunet" else r["image"]
        key = name
        if key not in gt:
            continue
        im = load(r["dataset"], name)
        kw = {} if rules is None else {"rules": rules}
        q, stage, sup, valid, reason, steps, cands = detect_quad(im, **kw)
        if q is None:
            iou, err = 0.0, 1.0
        else:
            iou = poly_iou(q, gt[key])
            d = np.linalg.norm(order_points(np.asarray(q, np.float64)) - order_points(gt[key]), axis=1)
            err = float(d.max())
        rec.append(dict(dataset=r["dataset"], image=name, stage=stage, quality=round(sup, 3),
                        valid=bool(valid), iou=round(iou, 3), corner_err=round(err, 1),
                        was_valid=r["valid"]))
    ok = [x for x in rec if x["iou"] >= 0.90]
    print(f"n={len(rec)}  IoU>=0.90: {len(ok)}  ({len(ok) / len(rec) * 100:.0f}%)  "
          f"mean IoU={np.mean([x['iou'] for x in rec]):.3f}  "
          f"valid={sum(x['valid'] for x in rec)}  gate={GATE_QUALITY}")
    for ds in ("cv19", "dewarp", "docunet"):
        sub = [x for x in rec if x["dataset"] == ds]
        if sub:
            print(f"  {ds:8s} n={len(sub):3d}  IoU>=0.90 {sum(x['iou'] >= 0.9 for x in sub):3d}  "
                  f"mean={np.mean([x['iou'] for x in sub]):.3f}")
    if args.detail:
        for x in sorted(rec, key=lambda z: z["iou"]):
            print(f"  {x['image']:10s} {x['dataset']:8s} iou={x['iou']:.3f} err={x['corner_err']:5.1f} "
                  f"q={x['quality']:.2f} valid={x['valid']} {x['stage']}")
    if args.dump:
        with open(args.dump, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rec[0]))
            w.writeheader()
            w.writerows(rec)
        print("->", args.dump)


if __name__ == "__main__":
    main()
