"""(질문 24-①) 검출 실패·오검출을 '후보 다시 고르기' 규칙으로 얼마나 줄일 수 있는가.

현재 선택(score_candidates: 품질 + 0.25*면적) 과 다른 세 가지를 전체 사진으로 비교한다.
  oracle  같은 후보 목록에서 꼭짓점 오차가 가장 작은 것 (얼마나 더 좋아질 수 있는지의 상한)
  region  GrabCut 종이 마스크와의 IoU 가 큰 것
  aspect  종이 마스크의 종횡비와 가장 비슷한 것

꼭짓점 오차는 DocUNet 정답(data/docunet_gt_corners_full.json) 으로 잰다 — 정답이 없는 사진은 뺀다.

사용:
  PYTHONPATH=. .venv/bin/python scripts/aspect_rule_probe.py [--side 1000] [--out .tmp/aspect_rule.json]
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

from docscan.pipeline import detect_quad                  # noqa: E402
from docscan.preprocess import resize_max                   # noqa: E402
from docscan.geometry import order_points                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "data", "docunet_gt_corners_full.json")


def aspect(q):
    q = np.asarray(q, np.float64)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    h /= 2
    return w / h if h else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, ".tmp", "aspect_rule.json"))
    a = ap.parse_args()
    labels = json.load(open(LABELS))
    rows, t0 = [], time.time()
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "pairs", "docunet", "photo", "*"))):
        stem = os.path.basename(p).rsplit(".", 1)[0]
        lab = labels.get(stem)
        if not lab:
            continue
        im = cv2.imread(p)
        small, s = resize_max(im, a.side)
        t = time.time()
        q, stage, sup, valid, reason, steps, cands = detect_quad(small, 1)
        pm = steps.get("paper_mask")
        mask_aspect = None
        if pm is not None:
            ys, xs = np.nonzero(pm > 0)
            if len(xs) > 100:
                mask_aspect = (xs.max() - xs.min()) / max(1, ys.max() - ys.min())
        g = np.asarray(lab["quad"], np.float64) * (max(im.shape[:2]) / 1000.0)   # 라벨은 긴 변 1000 기준
        gt = np.array([g[:, 0].min(), g[:, 1].min()]).tolist()
        diag = float(np.hypot(*im.shape[:2]))

        def G(qq):
            if qq is None:
                return None
            qq = order_points(np.asarray(qq, np.float64)) / s
            return max(0.0, 1.0 - float(np.mean(np.linalg.norm(qq - g, axis=1))) / (0.02 * diag))

        allc = list(cands or [])
        cands = [c for c in allc if c.valid]
        rows.append(dict(photo=stem, stage=stage, valid=bool(valid), n_cand=len(cands),
                         mask_aspect=None if mask_aspect is None else round(mask_aspect, 3),
                         G_cur=G(q),
                         G_oracle=max([G(c.quad) for c in cands], default=None),
                         G_all=max([G(c.quad) for c in allc], default=None),
                         G_region=G(max(cands, key=lambda c: c.region or -1).quad) if cands else None,
                         G_aspect=(G(min(cands, key=lambda c: abs((aspect(c.quad) or 0) - mask_aspect)).quad)
                                   if cands and mask_aspect else None)))
        r = rows[-1]
        print(f"{stem:>6s} cand={r['n_cand']:2d} mask={r['mask_aspect']} G cur={r['G_cur'] and round(r['G_cur'],2)} "
              f"oracle={r['G_oracle'] and round(r['G_oracle'],2)} all={r['G_all'] and round(r['G_all'],2)} region={r['G_region'] and round(r['G_region'],2)} "
              f"aspect={r['G_aspect'] and round(r['G_aspect'],2)} ({time.time()-t:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(side=a.side, n=len(rows), rows=rows), f, indent=2, ensure_ascii=False)
    def m(k):
        v = [r[k] for r in rows if r[k] is not None]
        return round(sum(v) / len(v), 3) if v else None
    print(f"\nn={len(rows)} G: cur={m('G_cur')} oracle={m('G_oracle')} region={m('G_region')} aspect={m('G_aspect')}")
    fixed = [r for r in rows if (r["G_cur"] or 0) < 0.05 and (r["G_oracle"] or 0) >= 0.3]
    print(f"지금 틀렸는데 유효 후보 중에 답이 있는 사진: {len(fixed)} / {len(rows)}")
    fixed_all = [r for r in rows if (r["G_cur"] or 0) < 0.05 and (r["G_all"] or 0) >= 0.3]
    print(f"지금 틀렸는데 후보(무효 포함) 중에 답이 있는 사진: {len(fixed_all)} / {len(rows)}")
    print(f"G: cur={m('G_cur')} oracle(유효)={m('G_oracle')} oracle(전체)={m('G_all')}")


if __name__ == "__main__":
    main()
