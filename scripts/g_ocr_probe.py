"""G 대안 probes: OCR 글자 상자를 대응점으로 쓰면 기하 오차를 더 잘 잴 수 있는가 (질문 22).

특징점(SIFT) 대응은 RANSAC 문턱(3px) 안에서만 인라이어로 남기 때문에 잔차 중앙값이
문턱 근처에 묶여 있다 — 그래서 G 가 0.93~0.95 로 포화된다.
글자 상자는 '같은 글자'끼리 대응시킬 수 있고, RANSAC 으로 자르지 않고 모든 쌍의 잔차를 재서
왜곡·잘림을 그대로 드러낸다.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan import scoring                                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "score_cache")


def boxes(img):
    """OCR 로 글자 상자 중심을 읽는다: [(cx, cy, text, w, h)] (읽기 순서)."""
    global _ENG
    if _ENG is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENG = RapidOCR()
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        s = 1600 / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        k = 1.0 / s
    else:
        k = 1.0
    res, _ = _ENG(img)
    out = []
    for box, text, score in res or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append((float(np.mean(xs)) * k, float(np.mean(ys)) * k, str(text),
                    (max(xs) - min(xs)) * k, (max(ys) - min(ys)) * k))
    out.sort(key=lambda r: (round(r[1] / 14), r[0]))
    return out


def norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def pair_boxes(gt, sub):
    """같은 글자열로 짝짓는다. 글자가 서로 다르면 순서로 짝짓는다(둘 다 읽기 순서)."""
    gi, si = {}, {}
    for i, b in enumerate(gt):
        gi.setdefault(norm(b[2]), []).append(i)
    for i, b in enumerate(sub):
        si.setdefault(norm(b[2]), []).append(i)
    pairs = []
    for t, idx in gi.items():
        if len(idx) == 1 and len(si.get(t, [])) == 1:
            pairs.append((idx[0], si[t][0]))
    if len(pairs) < 12:                      # 글자가 다르면(인식 오차) 순서로 짝짓는다
        n = min(len(gt), len(sub))
        pairs = [(i, i) for i in range(n)]
    return pairs


def d_ocr(gt_boxes, sub_boxes, gt_shape, ransac=0.02):
    """대응된 글자 상자로 닮은변환을 맞추고, 모든 쌍의 잔차 중앙값/대각선을 돌려준다."""
    pairs = pair_boxes(gt_boxes, sub_boxes)
    if len(pairs) < 12:
        return None, len(pairs)
    g = np.float32([gt_boxes[i][:2] for i, _ in pairs])
    s = np.float32([sub_boxes[j][:2] for _, j in pairs])
    M, inl = cv2.estimateAffinePartial2D(s, g, method=cv2.RANSAC,
                                         ransacReprojThreshold=max(3.0, ransac * np.hypot(*gt_shape)),
                                         maxIters=4000, confidence=0.995)
    if M is None:
        return None, len(pairs)
    proj = (M[:, :2] @ s.T).T + M[:, 2]
    res = np.linalg.norm(proj - g, axis=1)
    diag = float(np.hypot(*gt_shape))
    # 모든 쌍(아웃라이어 포함)의 중앙값 — RANSAC 으로 자르지 않는다
    return float(np.median(res) / diag), len(pairs)


if __name__ == "__main__":
    _ENG = None
    photos = [f"{i}_{k}.jpg" for i in range(1, 9) for k in (1, 2)]
    rows = []
    for photo in photos:
        gt = cv2.imread(os.path.join(ROOT, "data", "pairs", "docunet", "scan",
                                     photo.split("_")[0] + ".png"))
        gb = boxes(gt)
        for cond in ("L4", "L1", "raw", "badcrop"):
            p = os.path.join(CACHE, cond, f"docunet_{photo}_{cond}.png")
            sub = cv2.imread(p)
            if sub is None:
                continue
            sb = boxes(sub)
            d, n = d_ocr(gb, sb, gt.shape[:2])
            rows.append(dict(photo=photo.split(".")[0], cond=cond, d_ocr=None if d is None else round(d, 5),
                             pairs=n, gt_boxes=len(gb), sub_boxes=len(sb)))
            print(rows[-1], flush=True)
    with open(os.path.join(ROOT, "results", "figures", "scoring_g_ocr.csv"), "w", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
