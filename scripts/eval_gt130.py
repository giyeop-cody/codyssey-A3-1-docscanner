#!/usr/bin/env python3
"""정답이 있는 130장(data/dewarp_gt_130)으로 검출·평탄화를 함께 잰다.

이 데이터셋은 평평한 페이지를 알고 있는 변환으로 휘게 만든 것이므로 두 가지가 모두 정확하다.
  - 윤곽: 사진 속 종이 네 꼭짓점 (index.json 의 quad, 사진 좌표)
  - 평탄화: 휘기 전의 평평한 페이지 (sample_XXX_gt.png)

검출과 평탄화를 따로 재는 이유: 검출이 틀리면 평탄화 점수도 같이 떨어지므로, 어느 쪽이
문제인지 분리해야 규칙을 고칠 수 있다.

    python3 scripts/eval_gt130.py                # 130장 전부
    python3 scripts/eval_gt130.py --n 30         # 앞 30장만 (빠름)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from docscan.geometry import order_points  # noqa: E402
from docscan.pipeline import scan  # noqa: E402
import eval_dewarp as E  # noqa: E402

DATA = os.path.join(ROOT, "data", "dewarp_gt_130")
OUT = os.path.join(ROOT, "results", "figures", "gt130_eval.csv")


def poly_iou(a, b) -> float:
    A, B = order_points(np.asarray(a, np.float32)), order_points(np.asarray(b, np.float32))
    ok, inter = cv2.intersectConvexConvex(A.astype(np.float32), B.astype(np.float32))
    if not ok:
        return 0.0
    ia = float(np.abs(cv2.contourArea(inter))) if inter is not None else 0.0
    return float(ia / max(float(np.abs(cv2.contourArea(A))) + float(np.abs(cv2.contourArea(B))) - ia, 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--level", type=int, default=4)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(DATA, "index.json")))["pages"]
    names = sorted(idx)[: a.n or None]
    rows = []
    for i, name in enumerate(names):
        photo = cv2.imread(os.path.join(DATA, name + ".png"))
        flat = cv2.imread(os.path.join(DATA, name + "_gt.png"))
        # res.quad 는 원본(사진) 좌표로 돌아오므로 정답도 사진 좌표 그대로 쓴다.
        gt_q = np.asarray(idx[name]["quad"], np.float64)
        try:
            r = scan(photo, level=a.level, enhance_output=False)
            q = r.quad
            det = 0.0 if q is None else poly_iou(q, gt_q)
            dw = E.ink_iou(E.normalize(E.ink(r.warped)), E.normalize(E.ink(flat)))
            err = float(np.linalg.norm(order_points(np.asarray(q, np.float64)) - order_points(gt_q),
                                       axis=1).max()) if q is not None else 999.0
            stage = r.stage
        except Exception as e:  # noqa: BLE001
            det, dw, err, stage = 0.0, 0.0, 999.0, "error:" + repr(e)[:40]
        rows.append({"name": name, "iou": round(det, 3), "corner_err": round(err, 1),
                     "ink_iou": round(dw, 3), "stage": stage})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)
    det = [x["iou"] for x in rows]
    dwp = [x["ink_iou"] for x in rows]
    print(f"\nn={len(rows)}")
    print(f"  검출     IoU>=0.90 {sum(x >= .9 for x in det):3d} ({sum(x >= .9 for x in det) / len(det) * 100:.0f}%)"
          f"  mean={np.mean(det):.3f}  코너 오차 중간 {np.median([x['corner_err'] for x in rows]):.1f}px")
    print(f"  평탄화   ink_iou mean={np.mean(dwp):.3f}  min={np.min(dwp):.3f}  max={np.max(dwp):.3f}")
    import csv as _csv
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        wr = _csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
