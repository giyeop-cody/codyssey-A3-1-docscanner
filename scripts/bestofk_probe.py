"""파이프라인 개선안 검증 2 (질문 23): 후보를 여러 개 만들어 '자른 뒤' 검증하고 다시 고른다.

18차 결과: 후보 집합 안에 정답이 이미 있는 경우가 많다(오라클 0.772 vs 선택 0.647).
그래서 규칙(후보 만들기)을 다시 쓰는 대신, 후보 몇 개를 실제로 잘라 보고
'그 자르기 안에 종이와 글자가 있는가' 로 다시 고른다.

검증 점수 = paper_fill(종이 색 비율) x min(1, 글자 줄 수/10)
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan import pipeline, scoring                    # noqa: E402
from docscan.dewarp import text_lines                    # noqa: E402
from docscan.geometry import order_points, warp          # noqa: E402
from docscan.preprocess import resize_max, scan_binarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "gate_probe")
TOP_K = 6


def verify(ph, quad, paper_fill_fn):
    """후보 하나를 실제로 잘라 보고 점수를 낸다: OCR 로 읽히는 글자 수."""
    try:
        out, _ = warp(ph, order_points(quad), mode="auto")
    except Exception:
        return -1.0, 0
    out, _ = resize_max(out, 1000)
    txt, n = scoring.ocr_text(out)
    return float(n), n


def main():
    os.makedirs(CACHE, exist_ok=True)
    labels = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners_full.json")))
    rows = []
    for i in range(1, 9):
        gt = cv2.imread(os.path.join(ROOT, "data", "pairs", "docunet", "scan", f"{i}.png"))
        gto = scoring.ocr_text(scoring.normalize(gt))
        for k in (1, 2):
            photo = f"{i}_{k}.jpg"
            img = cv2.imread(os.path.join(ROOT, "data", "pairs", "docunet", "photo", photo))
            if img is None:
                continue
            ph, _ = resize_max(img, 2000)
            t = time.time()
            small, s = resize_max(ph, pipeline.WORK_SIDE)
            quad_s, stage, sup, valid, reason, steps, cands = pipeline.detect_quad(small, level=1)
            base = pipeline.scan(ph, level=1)
            base_sub = base.clean if base.clean is not None else base.warped
            pick_q, pick_v, pick_lines = None, -1.0, 0
            if cands:
                pool = sorted([c for c in cands if c.valid], key=lambda c: c.combined, reverse=True)[:TOP_K]
                for c in pool:
                    q = np.asarray(c.quad, float) / s
                    v, lines = verify(ph, q, pipeline.paper_fill)
                    if v > pick_v:
                        pick_q, pick_v, pick_lines = q, v, lines
            corner = None
            if pick_q is not None and photo[:-4] in labels:
                H, W = img.shape[:2]
                q = np.asarray(pick_q, float) * (max(H, W) / 2000.0)
                g = np.asarray(labels[photo[:-4]]["quad"], float) * (max(H, W) / 1000.0)
                corner = scoring.corner_g(q, g, (H, W))
            elif photo[:-4] not in labels:
                corner = (None, None)
            if pick_q is None:
                sub = base_sub
            else:
                sub, _ = warp(ph, order_points(pick_q), mode="auto")
                sub, _ = resize_max(sub, 2000)
            r = scoring.score_pair(gt, sub, gt_ocr=gto, s_mode="bin", corner=corner)
            rows.append(dict(photo=photo, pick_lines=pick_lines, pick_v=round(pick_v, 3),
                             score=None if r["score"] is None else round(r["score"], 2),
                             base_stage=base.stage, n_cands=len(cands)))
            print(rows[-1], f"{time.time()-t:.1f}s", flush=True)
    sc = [r["score"] for r in rows if r["score"] is not None]
    print("\n평균 %.2f (n=%d)" % (np.mean(sc), len(sc)))
    json.dump(rows, open(os.path.join(CACHE, "bestofk.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
