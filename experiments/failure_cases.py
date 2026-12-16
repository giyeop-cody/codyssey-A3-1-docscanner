"""실패 케이스 분석 (6.4): 중간 산출물 + 시도한 파라미터 조정과 결과.

대상: 13(강한 대각선 그림자), 18(줄무늬 그림자), 16(창가 그림자), 15(비닐 반사), 03(복잡 배경 + 잘림), 09(그림자 띠)
출력: results/figures/failure_<id>.jpg, results/failure_attempts.csv
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np

from common import FIGURES, RESULTS, load_gt, load_image
from docscan import detect
from docscan.metrics import TAU, corner_error
from docscan.pipeline import detect_quad
from docscan.preprocess import flatten_divide, resize_max, to_gray

CASES = ["cv19_13", "cv19_18", "cv19_16", "cv19_15", "cv19_03", "cv19_09"]

# 시도한 조정: (설명, 함수(small) -> quad)
ATTEMPTS = [
    ("L0 기본 (k5, 50/150)", lambda s: detect_quad(s, 0, 5, 50, 150)[0]),
    ("L0 Canny 상향 (k5, 100/250)", lambda s: detect_quad(s, 0, 5, 100, 250)[0]),
    ("L0 Canny 하향 (k5, 10/40)", lambda s: detect_quad(s, 0, 5, 10, 40)[0]),
    ("L0 블러 강하게 (k15, 50/150)", lambda s: detect_quad(s, 0, 15, 50, 150)[0]),
    ("L0 eps 키움 (0.05)", lambda s: detect.detect_level0(s, 5, 50, 150, eps_ratio=0.05)[0]),
    ("L0 평탄화 후 Canny", lambda s: detect.detect_level0(cv2.cvtColor(flatten_divide(to_gray(s)), cv2.COLOR_GRAY2BGR))[0]),
    ("L1 전체 (게이트 0.75)", lambda s: detect_quad(s, 1)[0]),
]


def tile(img, title, H=330):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    t = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
    cv2.rectangle(t, (0, 0), (t.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(t, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([t, np.full((H, 6, 3), 255, np.uint8)])


def main():
    gt = load_gt()
    rows = []
    for key in CASES:
        img = load_image(key)
        small, s = resize_max(img, 1000)
        g = np.array(gt[key]) * s
        gray = to_gray(small)
        _, e0 = detect.canny_edges(gray, 5, 50, 150)
        scorer = detect.QuadScorer(small)
        gq = scorer.evaluate(detect.Candidate(g, "gt"))
        q1, stage, qual, valid, reason, steps, cands = detect_quad(small, 1)
        # 중간 산출물: 엣지 맵, 평탄화, 참조 엣지, 후보 오버레이
        over = small.copy()
        for c in [c for c in cands if c.valid][:6][::-1]:
            cv2.polylines(over, [np.int32(c.quad)], True, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.polylines(over, [np.int32(g)], True, (0, 220, 0), 3, cv2.LINE_AA)
        if q1 is not None:
            cv2.polylines(over, [np.int32(q1)], True, (0, 0, 255), 2, cv2.LINE_AA)
        fig = np.hstack([
            tile(small, f"{key} input"),
            tile(e0, "Canny 50/150"),
            tile(flatten_divide(gray), "flatten (divide)"),
            tile(scorer.ref, "ref edges 20/60"),
            tile(over, f"GT(green) chosen(red) top cands(orange)"),
        ])
        cv2.imwrite(os.path.join(FIGURES, f"failure_{key}.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 85])
        for name, fn in ATTEMPTS:
            q = fn(small)
            e = None if q is None else corner_error(q, g, small.shape)[0]
            rows.append({"id": key, "attempt": name, "corner_error": None if e is None else round(e, 3),
                         "success": e is not None and e <= TAU,
                         "gt_support": round(gq.support, 2), "gt_contrast": round(gq.contrast, 2),
                         "gt_quality": round(gq.quality, 2)})
            print(rows[-1])
    with open(os.path.join(RESULTS, "failure_attempts.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
