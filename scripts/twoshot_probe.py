"""(질문 24-⑤) 따로 찍은 두 장으로 Level 4(시차) 처리가 되는지 전체 쌍으로 잰다.

DocUNet 의 X_1.jpg / X_2.jpg 는 같은 문서를 따로 찍은 두 장이다. 두 장을 프레임 목록으로 넘겨
multiview_dewarp 를 돌리고, 시차 관문·추적 수·품질 관문 통과 여부·글줄 곧기(bow) 변화를 기록한다.
꼭짓점은 --level 단계로 얻는다 (기본 1 = 정밀화 포함). 이 스크립트의 목적은 '두 장 만으로
시차 처리가 성립하는가' 이다.

사용:
  PYTHONPATH=. .venv/bin/python scripts/twoshot_probe.py [--side 1600] [--limit 0] [--out .tmp/twoshot.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.multiview import multiview_dewarp          # noqa: E402
from docscan.pipeline import scan                      # noqa: E402
from docscan.dewarp import straightness                # noqa: E402
from docscan.preprocess import resize_max, scan_binarize  # noqa: E402
from docscan.geometry import order_points, warp        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pairs(dataset="docunet"):
    d = os.path.join(ROOT, "data", "pairs", dataset, "photo")
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*_1.*"))):
        stem = os.path.basename(p).rsplit("_1.", 1)[0]
        q = glob.glob(os.path.join(d, stem + "_2.*"))
        if q:
            out.append((stem, p, q[0]))
    return sorted(out, key=lambda t: int(t[0]) if t[0].isdigit() else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=1600, help="읽는 긴 변 (multiview 는 1200 에서 일한다)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, ".tmp", "twoshot.json"))
    ap.add_argument("--level", type=int, default=1, help="꼭짓점을 얻는 검출 단계 (0=빠름, 1=정밀화 포함)")
    a = ap.parse_args()
    ps = pairs()
    if a.limit:
        ps = ps[:a.limit]
    rows = []
    t0 = time.time()
    for stem, p1, p2 in ps:
        f1 = resize_max(cv2.imread(p1), a.side)[0]
        f2 = resize_max(cv2.imread(p2), a.side)[0]
        t = time.time()
        row = dict(page=stem)
        try:
            d = scan(f1, level=a.level)
            if d.quad is None:
                row.update(ok=False, reason=f"no quad (L{a.level})")
            else:
                q = order_points(d.quad)
                out, info, _ = multiview_dewarp([f1, f2], 0, q, focal=1.2 * max(f1.shape[:2]),
                                                return_maps=True)
                row.update({k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))})
                row["ok"] = bool(info.get("ok"))
                if out is not None:
                    row["bow_L4"] = straightness(scan_binarize(out)).get("bow")
                    l1, _ = warp(f1, q)
                    row["bow_L1"] = straightness(scan_binarize(l1)).get("bow")   # 비교 기준: 한 장 원근 보정
        except Exception as e:                                  # noqa: BLE001
            row.update(ok=False, error=f"{type(e).__name__}: {e}")
        row["sec"] = round(time.time() - t, 1)
        rows.append(row)
        print(f"{stem:>3s} {row['sec']:5.1f}s ok={row.get('ok')} par={row.get('parallax')} "
              f"tracks={row.get('tracks')} rms={row.get('rms')} {row.get('reason','')}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(side=a.side, n=len(rows), rows=rows), f, indent=2, ensure_ascii=False)
    ok = sum(1 for r in rows if r.get("ok"))
    print(f"\n총 {len(rows)}쌍: 품질 관문 통과 {ok}, {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
