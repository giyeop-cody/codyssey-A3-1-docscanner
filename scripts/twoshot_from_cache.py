"""(질문 24-⑤) 채점 캐시에 들어 있는 L1 꼭짓점으로 두 장 시차 처리를 잰다 (빠른 경로).

scripts/score_pairs.py 가 남긴 .tmp/score_cache/L1/docunet_<photo>_L1.json 의 quad (입력 2000 px 좌표)를
프레임 좌표로 옮겨 multiview_dewarp 에 넘긴다. 두 장 만으로 시차(깊이)가 잡히는지가 요점이다.

사용:
  PYTHONPATH=. .venv/bin/python scripts/twoshot_from_cache.py [--side 1600]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.multiview import multiview_dewarp          # noqa: E402
from docscan.preprocess import resize_max               # noqa: E402
from docscan.geometry import order_points, warp        # noqa: E402
from docscan.dewarp import straightness                # noqa: E402
from docscan.preprocess import scan_binarize           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "score_cache", "L1")
INPUT_SIDE = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=1600)
    ap.add_argument("--out", default=os.path.join(ROOT, ".tmp", "twoshot_cache.json"))
    a = ap.parse_args()
    d = os.path.join(ROOT, "data", "pairs", "docunet", "photo")
    rows, t0 = [], time.time()
    files = sorted(glob.glob(os.path.join(d, "*_1.*")))
    for p1 in files:
        stem = os.path.basename(p1).rsplit("_1.", 1)[0]
        cand = glob.glob(os.path.join(d, stem + "_2.*"))
        cjs = glob.glob(os.path.join(CACHE, f"docunet_{stem}_1.*_L1.json"))
        if not cand or not cjs:
            continue
        with open(cjs[0]) as f:
            quad = json.load(f).get("quad")
        if not quad:
            continue
        f1 = resize_max(cv2.imread(p1), a.side)[0]
        f2 = resize_max(cv2.imread(cand[0]), a.side)[0]
        s = a.side / INPUT_SIDE
        q = order_points(np.asarray(quad, np.float64) * s)
        row = dict(page=stem)
        t = time.time()
        try:
            out, info, _ = multiview_dewarp([f1, f2], 0, q, focal=1.2 * max(f1.shape[:2]),
                                            return_maps=True)
            row.update({k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))})
            row["ok"] = bool(info.get("ok"))
            if out is not None:
                row["bow_L4"] = straightness(scan_binarize(out)).get("bow")
                l1, _ = warp(f1, q)
                row["bow_L1"] = straightness(scan_binarize(l1)).get("bow")
        except Exception as e:                                  # noqa: BLE001
            row.update(ok=False, error=f"{type(e).__name__}: {e}")
        row["sec"] = round(time.time() - t, 1)
        rows.append(row)
        print(f"{stem:>3s} {row['sec']:5.1f}s ok={row.get('ok')} par={row.get('parallax')} "
              f"tracks={row.get('tracks')} bow {row.get('bow_L1')}->{row.get('bow_L4')} "
              f"{row.get('reason','')}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(side=a.side, n=len(rows), rows=rows), f, indent=2, ensure_ascii=False)
    ok = sum(1 for r in rows if r.get("ok"))
    print(f"\n총 {len(rows)}쌍: 품질 관문 통과 {ok}, {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
