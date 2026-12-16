#!/usr/bin/env python3
"""(26차) cv19 과제 20장에서 '원근 보정만 하면 되는데 뒤 단계가 오히려 나빠뜨린 장'을 찾는다.

원근 보정(4점 워프) 뒤의 글줄 처짐(bow)과 최종 결과의 처짐을 비교한다. 종이가 평평한 장면에서는
펴기·외곽선·경계 보정이 해줄 일이 거의 없으므로, 뒤 단계를 거친 뒤 처짐이 커졌거나 종이가 크게
줄었다면 그 단계가 손해다.

    .venv/bin/python scripts/probe_cv19_stages.py            # 20장, 표로
    .venv/bin/python scripts/probe_cv19_stages.py --dump 3   # 처짐이 커진 장을 output/dbg/ 에 비교 그림으로
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.pipeline import scan                                     # noqa: E402
from docscan.geometry import order_points, warp                      # noqa: E402
from docscan.preprocess import resize_max                            # noqa: E402

DATA = os.path.join(ROOT, "data", "images_recovered")
DBG = os.path.join(ROOT, "output", "dbg")


def paper_area(mask):
    return 0.0 if mask is None else float((np.asarray(mask) > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=float, default=None, metavar="DELTA",
                    help="처짐이 이 값 이상 커진 장의 비교 그림을 저장한다")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(DATA, "cv19_*.png")))
    rows = []
    for p in paths:
        name = os.path.basename(p)[:-4].replace("cv19_cv19_", "cv19_")
        img = cv2.imread(p)
        r = scan(img, level=4, enhance_output=False)
        b0 = (r.straight_before or {}).get("bow")
        b1 = (r.straight_after or {}).get("bow")
        pa0 = paper_area(r.paper_warped)
        row = {
            "name": name, "stage": r.stage, "valid": r.valid,
            "bow0": None if b0 is None else round(float(b0), 2),
            "bow1": None if b1 is None else round(float(b1), 2),
            "delta": None if (b0 is None or b1 is None) else round(float(b1 - b0), 2),
            "outline": _flag(r.outline_info), "boundary": _flag(r.boundary_info),
            "dewarp": _dewarp(r.dewarp_info),
            "paper_ratio": None if not pa0 else round(paper_area(r.paper_warped) / pa0, 3),
            "n_lines": (r.dewarp_info or {}).get("n_lines"),
        }
        rows.append(row)
        print(f"{row['name']:9s} {row['stage']:<22} bow {str(row['bow0']):>5} -> {str(row['bow1']):>5} "
              f"({str(row['delta']):>6})  outline={row['outline']:<14} boundary={row['boundary']:<14} "
              f"dewarp={row['dewarp']:<18} lines={row['n_lines']}", flush=True)

    ds = [r["delta"] for r in rows if r["delta"] is not None]
    print(f"\nbow delta  med {np.median(ds):+.2f}  max {max(ds):+.2f}  "
          f"나빠진 장(>0.3) {sum(d > 0.3 for d in ds)} / {len(ds)}")

    bad = [r for r in rows if r["delta"] is not None and r["delta"] > (a.dump if a.dump is not None else 0.3)]
    for r in sorted(bad, key=lambda z: -z["delta"]):
        print(f"  {r['name']:9s} {r['delta']:+.2f}  {r['stage']}  outline={r['outline']} boundary={r['boundary']} "
              f"dewarp={r['dewarp']}")
    if a.dump is not None:
        os.makedirs(DBG, exist_ok=True)
        for r in bad:
            p = os.path.join(DATA, r["name"].replace("cv19_", "cv19_cv19_") + ".png")
            img = cv2.imread(p)
            q = scan(img, level=1, enhance_output=False)
            simple = q.warped if q.warped is not None else img
            full = scan(img, level=4, enhance_output=False)
            h = 900
            tiles = []
            for im in (simple, full.warped):
                s = h / im.shape[0]
                tiles.append(cv2.resize(im, (round(im.shape[1] * s), h), interpolation=cv2.INTER_AREA))
            w = sum(t.shape[1] for t in tiles) + 8
            out = np.full((h, w, 3), 255, np.uint8)
            x = 0
            for t in tiles:
                out[:, x:x + t.shape[1]] = t
                x += t.shape[1] + 8
            cv2.putText(out, f"{r['name']} L1 (warp only) | L4 (full)  bow {r['bow0']} -> {r['bow1']}",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(DBG, f"{r['name']}_stages.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("saved", os.path.join(DBG, f"{r['name']}_stages.jpg"))


def _flag(info) -> str:
    if not info:
        return "-"
    if info.get("applied") is None and not info:
        return "-"
    if not info.get("applied"):
        return "off:" + str(info.get("reason", ""))[:10]
    return ("ok" if info.get("accepted", True) else "rej") + ":" + str(info.get("reason", ""))[:8]


def _dewarp(info) -> str:
    if not info:
        return "-"
    m = info.get("method", "")
    if isinstance(m, list):
        m = "poly" + str(m)
    return f"{m}{'' if info.get('accepted', True) else '(rej)'}"


if __name__ == "__main__":
    main()
