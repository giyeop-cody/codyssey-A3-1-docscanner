#!/usr/bin/env python3
"""(26차) cv19 의 한 장을 단계별로(L1 원근만 / L3 경계 보정까지 / L4 펴기까지) 나란히 놓고 잰다.

    .venv/bin/python scripts/probe_cv19_compare.py 10 14 20
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.pipeline import scan                       # noqa: E402
from docscan.preprocess import scan_binarize            # noqa: E402

DATA = os.path.join(ROOT, "data", "images_recovered")
DBG = os.path.join(ROOT, "output", "dbg")


def stats(im):
    if im is None:
        return None
    b = (scan_binarize(im) < 128).astype(np.uint8)
    ys, xs = np.where(b)
    if len(xs) == 0:
        return dict(ink=0)
    h, w = im.shape[:2]
    return dict(ink=int(b.sum()), w=w, h=h,
                x0=int(xs.min()), x1=int(xs.max()), y0=int(ys.min()), y1=int(ys.max()))


def fit(im, h=900):
    if im is None:
        return np.full((h, 700, 3), 235, np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    s = h / im.shape[0]
    return cv2.resize(im, (max(1, round(im.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def main(names):
    os.makedirs(DBG, exist_ok=True)
    for n in names:
        p = os.path.join(DATA, f"cv19_cv19_{n}.png")
        img = cv2.imread(p)
        outs = {}
        for lv in (1, 3, 4):
            r = scan(img, level=lv, enhance_output=False)
            outs[lv] = r
        r1, r3, r4 = outs[1], outs[3], outs[4]
        print(f"\ncv19_{n}: stage L4={r4.stage}")
        for lv, r in outs.items():
            s = stats(r.warped)
            b = (r.straight_after or {}).get("bow")
            print(f"  L{lv}: bow={b} paper={'%.0f' % float((r.paper_warped > 0).sum()) if r.paper_warped is not None else '-'} "
                  f"ink={s['ink']} bbox=({s['x0']},{s['y0']})-({s['x1']},{s['y1']}) size={s['w']}x{s['h']}")
        print("  dewarp:", r4.dewarp_info)
        print("  boundary:", {k: v for k, v in (r4.boundary_info or {}).items() if k != "img"})
        print("  outline:", {k: v for k, v in (r4.outline_info or {}).items() if k not in ("img",)})

        tiles = [fit(r1.warped), fit(r3.warped), fit(r4.warped)]
        labels = ["L1 warp only", "L3 +boundary", "L4 +dewarp"]
        w = sum(t.shape[1] for t in tiles) + 16
        out = np.full((950, w, 3), 255, np.uint8)
        x = 0
        for t, lab in zip(tiles, labels):
            out[50:, x:x + t.shape[1]] = t
            cv2.putText(out, lab, (x + 8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2, cv2.LINE_AA)
            x += t.shape[1] + 8
        cv2.imwrite(os.path.join(DBG, f"cv19_{n}_levels.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("  saved", os.path.join(DBG, f"cv19_{n}_levels.jpg"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["10", "14", "20"])
