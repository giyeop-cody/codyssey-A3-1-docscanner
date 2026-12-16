"""채점식 변형 비교 (질문 22): 어느 정의가 '좋은 제출' 과 '나쁜 제출' 을 가장 잘 가려내는가.

scripts/score_pairs.py 가 만든 캐시(.tmp/score_cache) 를 다시 읽어 변형 지표를 계산한다.
파이프라인을 다시 돌리지 않으므로 빠르다.

변형
  S_gray  지금: 그레이 MS-SSIM (닮은변환 정렬 뒤)
  S_bin   이진화 뒤 MS-SSIM (조명·명암을 지우고 획의 모양만 본다)
  G_feat  지금: 특징점 대응 잔차 중앙값 / 대각선
  G_edge  제출의 네 모서리를 정답 좌표계로 옮겨 정답 모서리와 잰 거리 (잘린 정도를 잰다)
  G_label 파이프라인 사각형 vs 사람이 찍은 정답 사각형 (DocUNet 101장만 있음)

판정: 파이프라인이 게이트를 통과한 제출(valid) = 좋은 제출, raw·badcrop·게이트 실패 = 나쁜 제출.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan import scoring                                   # noqa: E402
from docscan.preprocess import scan_binarize                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "score_cache")
OUT = os.path.join(ROOT, "results", "figures", "scoring_variants.csv")


def load(dataset, photo, cond):
    p = os.path.join(CACHE, cond, f"{dataset}_{photo}_{cond}.png")  # photo 는 확장자 포함
    im = cv2.imread(p)
    if im is None:
        return None, None
    side = p.replace(".png", ".json")
    quad = None
    if os.path.exists(side):
        with open(side) as f:
            quad = json.load(f).get("quad")
    return im, quad


def binarize(gray):
    b = scan_binarize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return b


def s_variant(gt_gray, sub_img, M, mode):
    h, w = gt_gray.shape[:2]
    warped = cv2.warpAffine(sub_img, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    a = cv2.cvtColor(gt_gray, cv2.COLOR_GRAY2BGR)
    if mode == "bin":
        a, warped = binarize(gt_gray), binarize(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
        return scoring.ms_ssim(a.astype(np.float32), warped.astype(np.float32), data_range=1.0)
    return scoring.ms_ssim(gt_gray.astype(np.float32),
                           cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32))


def g_edge(sub_img, M, gt_shape):
    """제출의 네 모서리를 정답 좌표계로 옮겨 정답 모서리까지의 거리 중앙값."""
    h, w = sub_img.shape[:2]
    pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    proj = (M[:, :2] @ pts.T).T + M[:, 2]
    corners = np.float32([[0, 0], [gt_shape[1] - 1, 0], [gt_shape[1] - 1, gt_shape[0] - 1],
                          [0, gt_shape[0] - 1]])
    d = np.linalg.norm(proj - corners, axis=1)
    diag = float(np.hypot(*gt_shape[:2]))
    return float(np.median(d) / diag), proj.tolist()


def main():
    gt_labels = {}
    p = os.path.join(ROOT, "data", "docunet_gt_corners_full.json")
    if os.path.exists(p):
        with open(p) as f:
            gt_labels = json.load(f)
    rows = []
    for dataset in ("docunet",):
        photos = [f"{i}_{k}.jpg" for i in range(1, 9) for k in (1, 2)]
        for photo in photos:
            gt = cv2.imread(os.path.join(ROOT, "data", "pairs", dataset, "scan",
                                         photo.split("_")[0] + ".png"))
            if gt is None:
                continue
            gt_gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
            for cond in ("gt", "L4", "L1", "raw", "badcrop"):
                sub, quad = load(dataset, photo, cond)
                if sub is None:
                    continue
                r = {}
                M, n_in, med, n_all = scoring.align_similarity(
                    cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), gt_gray)
                r["inliers"] = n_in
                r["d_feat"] = None if np.isnan(med) else round(med, 3)
                if M is not None:
                    r["S_gray"] = round(s_variant(gt_gray, sub, M, "gray"), 4)
                    r["S_bin"] = round(s_variant(gt_gray, sub, M, "bin"), 4)
                    g, proj = g_edge(sub, M, gt_gray.shape)
                    r["d_edge"] = round(g, 5)
                else:
                    r["S_gray"] = r["S_bin"] = r["d_edge"] = None
                # 라벨 사각형 (사진 좌표) 과 파이프라인 사각형
                lab = gt_labels.get(photo.rsplit(".", 1)[0])
                if lab and quad:
                    q = np.asarray(quad, dtype=np.float64)
                    g = np.asarray(lab["quad"], dtype=np.float64)
                    # 순환 대응 최솟값
                    best = min(np.linalg.norm(np.roll(q, k, axis=0) - g, axis=1).max()
                               for k in range(4))
                    ph = cv2.imread(os.path.join(ROOT, "data", "pairs", dataset, "photo", photo))
                    diag = float(np.hypot(*ph.shape[:2]))   # 사진 대각선 (사각형은 사진 좌표)
                    r["d_label"] = round(float(best) / diag, 5)
                else:
                    r["d_label"] = None
                r.update(dataset=dataset, photo=photo.rsplit(".", 1)[0], cond=cond)
                rows.append(r)
                print(photo, cond, {k: v for k, v in r.items() if k not in ("dataset", "photo")}, flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
