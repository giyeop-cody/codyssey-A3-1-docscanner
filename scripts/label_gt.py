"""정답 꼭짓점 반자동 라벨링.

1) 사람이 data/gt_approx.json 에 대략 꼭짓점을 적는다 (긴 변 1000px 작업 좌표).
2) 각 변 주변 밴드(±12 -> ±6 -> ±3px) 안의 Canny 엣지점으로 직선을 다시 맞춘다 (총최소제곱).
3) 이웃한 두 직선의 교점(동차 좌표 외적)을 꼭짓점으로 삼는다. 화면 밖 꼭짓점도 이렇게 외삽된다.
4) 원본 해상도 좌표로 data/gt_corners.json 에 저장하고, 검수용 확대 이미지를 results/figures/gt_check/ 에 남긴다.

사람은 검수 이미지를 보고 틀린 것이 있으면 1) 로 돌아가 고친다.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.preprocess import resize_max, to_gray  # noqa: E402


def fit_line_band(edge_pts: np.ndarray, a: np.ndarray, b: np.ndarray, shape) -> np.ndarray:
    """a-b 직선 주변 엣지점으로 동차 직선 (nx, ny, c) 을 반복 정밀화한다."""
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    c = -n @ a
    for band in (12.0, 6.0, 3.0):
        dist = edge_pts @ n + c
        t = (edge_pts - a) @ d / np.linalg.norm(b - a)
        sel = edge_pts[(np.abs(dist) <= band) & (t > 0.06) & (t < 0.94)]
        if len(sel) < 30:
            break
        mu = sel.mean(0)
        _, _, vt = np.linalg.svd(sel - mu)
        d_new = vt[0]
        n_new = np.array([-d_new[1], d_new[0]])
        if n_new @ n < 0:
            n_new = -n_new
        n, c = n_new, -n_new @ mu
        d = np.array([n[1], -n[0]]) if np.array([n[1], -n[0]]) @ d > 0 else -np.array([n[1], -n[0]])
    return np.array([n[0], n[1], c])


def refine(gray_small: np.ndarray, approx) -> np.ndarray:
    q = np.asarray(approx, dtype=np.float64)
    e = cv2.Canny(cv2.GaussianBlur(gray_small, (5, 5), 0), 20, 60)
    ys, xs = np.nonzero(e)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    lines = [fit_line_band(pts, q[i], q[(i + 1) % 4], gray_small.shape) for i in range(4)]
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])  # 변(i-1) 과 변 i 의 교점 = 꼭짓점 i
        out.append(p[:2] / p[2])
    return np.array(out)


def check_image(img_small, quad, path):
    h, w = img_small.shape[:2]
    pad = 150
    canvas = cv2.copyMakeBorder(img_small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    q = quad + pad
    cv2.polylines(canvas, [np.round(q).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
    crops = []
    for i, (x, y) in enumerate(q):
        x, y = int(round(x)), int(round(y))
        x0, y0 = np.clip(x - 60, 0, canvas.shape[1] - 120), np.clip(y - 60, 0, canvas.shape[0] - 120)
        c = canvas[y0:y0 + 120, x0:x0 + 120].copy()
        c = cv2.resize(c, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.circle(c, ((x - x0) * 2, (y - y0) * 2), 6, (0, 255, 0), 1)
        cv2.putText(c, "TL TR BR BL".split()[i], (4, 16), 0, 0.5, (0, 255, 255), 1)
        crops.append(c)
    overview = cv2.resize(canvas, (480, int(480 * canvas.shape[0] / canvas.shape[1])))
    grid = np.vstack([np.hstack(crops[:2]), np.hstack(crops[3:1:-1])])
    hh = max(grid.shape[0], overview.shape[0])
    grid = cv2.copyMakeBorder(grid, 0, hh - grid.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    overview = cv2.copyMakeBorder(overview, 0, hh - overview.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    cv2.imwrite(path, np.hstack([overview, grid]))


def main():
    approx = json.load(open(os.path.join(ROOT, "data", "gt_approx.json"), encoding="utf-8"))
    out = {"_comment": "원본 해상도 좌표, 좌상-우상-우하-좌하. null = 정답 정의 불가 (꼭짓점/변이 화면 밖 또는 다중 문서)."}
    os.makedirs(os.path.join(ROOT, "results", "figures", "gt_check"), exist_ok=True)
    for key, val in approx.items():
        if key.startswith("_"):
            continue
        img = cv2.imread(os.path.join(ROOT, "data", "images", f"{key}.png"))
        h, w = img.shape[:2]
        if val is None:
            out[key] = None
            continue
        if val == "full_frame":
            out[key] = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
            continue
        small, s = resize_max(img, 1000)
        q = refine(to_gray(small), val)
        shift = np.abs(q - np.asarray(val, dtype=float)).max()
        print(f"{key}: refined (max shift {shift:.1f}px)")
        check_image(small, q, os.path.join(ROOT, "results", "figures", "gt_check", f"{key}.jpg"))
        out[key] = np.round(q / s, 1).tolist()
    with open(os.path.join(ROOT, "data", "gt_corners.json"), "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
