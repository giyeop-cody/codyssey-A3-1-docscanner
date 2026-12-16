"""15절(6차): 홈의 원인(가림/접힘/마스크 누락), 가려진 변 잇기(아모달 완성), 줄이기.

python experiments/figures_v6.py -> results/figures/occlusion_examples.jpg
  왼쪽: 원본 + 홈 판정 (빨강 = 가린 물체, 파랑 = 종이 모양의 홈, 초록 = 마스크가 놓친 종이),
        초록 선 = 바꾸기 전 사각형, 빨간 선 = 바꾼 사각형
  오른쪽: Level 2 출력
"""
from __future__ import annotations

import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan import shape  # noqa: E402
from docscan.pipeline import ALL_RULES, detect_quad, scan  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402

from common import DATA, FIGURES  # noqa: E402

KEYS = ["ex_d15", "cv19_10", "ex_d06", "ex_d13"]
COL = {"occluder": (0, 0, 255), "shape": (255, 0, 0), "paper": (0, 180, 0), "unknown": (128, 128, 128)}
H = 380


def find(key):
    return (glob.glob(os.path.join(DATA, "images", key + ".*")) + glob.glob(os.path.join(DATA, "extra", "*", key + ".*")))[0]


def fit(img, h=H):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def label(img, text):
    out = np.full((img.shape[0] + 26, img.shape[1], 3), 255, np.uint8)
    out[26:] = img
    cv2.putText(out, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main():
    rows = []
    for k in KEYS:
        img = cv2.imread(find(k))
        small, s = resize_max(img, 1000)
        q, *_, steps, _ = detect_quad(small, 1, rules=tuple(r for r in ALL_RULES if r != "expand"))
        pm = steps.get("paper_mask")
        q2, _, info = shape.resolve(small, q, None if pm is None else (pm > 0).astype(np.uint8))
        v = small.copy()
        cv2.polylines(v, [np.int32(q)], True, (0, 200, 0), 3, cv2.LINE_AA)
        if q2 is not None:
            cv2.polylines(v, [np.int32(q2)], True, (0, 0, 255), 4, cv2.LINE_AA)
        for n in info.get("notches", []):
            x, y = n["at"]
            cv2.circle(v, (int(x), int(y)), 16, COL[n["kind"]], -1, cv2.LINE_AA)
        r = scan(img, level=3)
        cause = (info.get("shape") or {}).get("cause") or "-"
        txt = f"{k}: {info.get('reason')}  cause={cause}"
        rows.append(np.hstack([label(fit(v), txt), label(fit(r.warped), "Level 2")]))
        print(k, info.get("reason"), cause, [n["kind"] for n in info.get("notches", [])])
    W = max(x.shape[1] for x in rows)
    rows = [np.pad(x, ((0, 0), (0, W - x.shape[1]), (0, 0)), constant_values=255) for x in rows]
    grid = np.vstack([np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else
                      np.hstack([rows[i], np.full_like(rows[i], 255)]) for i in range(0, len(rows), 2)])
    cv2.imwrite(os.path.join(FIGURES, "occlusion_examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
