"""파이프라인 개선안 검증 (질문 23): '자른 안에 글자가 있는가' 관문.

18차 채점 실험(README §26)에서 두 가지가 드러났다.
  ① 틀리게 자르면 원본 사진보다 점수가 낮다(문서를 잃는 쪽이 배경을 남기는 쪽보다 나쁘다).
  ② 그렇다고 게이트를 못 넘으면 무조건 전체를 돌리면 오히려 나빠진다(1_1 45.3 -> 16.8)
     — 전체 사진을 펴기·후처리에 넣으면 글자가 망가지기 때문이다.

그래서 '자른 안에 글자 줄이 있는가' 로만 갈라본다. 글자가 있으면 그 자르기를 지키고,
없으면(천 무늬·배경만) 아무 처리도 하지 않은 원본을 돌린다.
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
from docscan.preprocess import resize_max, scan_binarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "gate_probe")
MIN_LINES = 3            # 이 미만이면 '글자가 없는 자르기' 로 본다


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
            res = pipeline.scan(ph, level=1)
            sub = res.clean if res.clean is not None else res.warped
            n_lines = len(text_lines(scan_binarize(res.warped)))
            gated = n_lines >= MIN_LINES
            corner = None
            if gated and res.quad is not None and photo[:-4] in labels:
                H, W = img.shape[:2]
                q = np.asarray(res.quad, float) * (max(H, W) / 2000.0)
                g = np.asarray(labels[photo[:-4]]["quad"], float) * (max(H, W) / 1000.0)
                corner = scoring.corner_g(q, g, (H, W))
            elif not gated:
                corner = (None, None)      # 원본을 돌렸으니 꼭짓점 대응이 아니다
                sub = ph
            r = scoring.score_pair(gt, sub, gt_ocr=gto, s_mode="bin", corner=corner)
            rows.append(dict(photo=photo, n_lines=n_lines, gated=gated,
                             score=None if r["score"] is None else round(r["score"], 2),
                             T=r["T"], S=r["S"], G=r["G"], stage=res.stage))
            print(rows[-1], f"{time.time()-t:.1f}s", flush=True)
    sc = [r["score"] for r in rows if r["score"] is not None]
    print("\n평균 %.2f (n=%d)" % (np.mean(sc), len(sc)))
    json.dump(rows, open(os.path.join(CACHE, "gate_probe.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
