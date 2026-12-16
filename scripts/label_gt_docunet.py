#!/usr/bin/env python3
"""docunet invalid 22장의 검출 정답을 반자동으로 만든다.

1) data/docunet_gt_approx.json  -- 격자 이미지를 보고 사람이 잡은 대략 꼭짓점(작업 좌표).
2) 각 변 주변 밴드(±14 -> ±7 -> ±3px)의 Canny 엣지점으로 직선을 다시 맞춘다(총최소제곱).
3) 이웃 변의 교점을 꼭짓점으로 삼는다(화면 밖 꼭짓점도 외삽된다).
4) data/docunet_gt_corners.json 에 저장하고 검수용 이미지를 results/figures/gt_check/ 에 남긴다.

정밀화가 엣지를 놓치면(이동량이 너무 크거나 변 직선성이 나쁘면) 대략값을 그대로 두고
'needs_review' 로 표시한다 -- 사람이 검수 이미지를 보고 1)부터 고친다.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.preprocess import to_gray  # noqa: E402

REC = os.path.join(ROOT, "data", "images_recovered")
OUT = os.path.join(ROOT, "results", "figures", "gt_check")


def load(name: str) -> np.ndarray:
    im = cv2.imread(os.path.join(REC, f"docunet_{name}.png"))
    if im is None:
        raise SystemExit(f"no recovered image {name}")
    return im


def fit_line_band(edge_pts, a, b, bands=(14.0, 7.0, 3.0)):
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    c = -n @ a
    for band in bands:
        dist = edge_pts @ n + c
        t = (edge_pts - a) @ d / np.linalg.norm(b - a)
        sel = edge_pts[(np.abs(dist) <= band) & (t > 0.05) & (t < 0.95)]
        if len(sel) < 40:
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


def refine(gray, approx):
    q = np.asarray(approx, np.float64)
    e = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 20, 60)
    ys, xs = np.nonzero(e)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    lines = [fit_line_band(pts, q[i], q[(i + 1) % 4]) for i in range(4)]
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        out.append(p[:2] / p[2])
    return np.array(out)


def check_image(img, quad, path, approx=None):
    """검수 이미지: 전체(사분면 확대) + 꼭짓점 4개 확대."""
    h, w = img.shape[:2]
    pad = 150
    canvas = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    q = quad + pad
    if approx is not None:
        cv2.polylines(canvas, [np.round(np.asarray(approx) + pad).astype(np.int32)], True, (0, 200, 255), 1)
    cv2.polylines(canvas, [np.round(q).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA)
    crops = []
    for i, (x, y) in enumerate(q):
        x, y = int(round(x)), int(round(y))
        x0, y0 = np.clip(x - 60, 0, canvas.shape[1] - 120), np.clip(y - 60, 0, canvas.shape[0] - 120)
        c = canvas[y0:y0 + 120, x0:x0 + 120].copy()
        c = cv2.resize(c, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.circle(c, ((x - x0) * 2, (y - y0) * 2), 5, (0, 255, 0), 1)
        cv2.putText(c, "TL TR BR BL".split()[i], (4, 16), 0, 0.5, (0, 255, 255), 1)
        crops.append(c)
    overview = cv2.resize(canvas, (470, int(470 * canvas.shape[0] / canvas.shape[1])))
    grid = np.vstack([np.hstack(crops[:2]), np.hstack(crops[3:1:-1])])
    hh = max(grid.shape[0], overview.shape[0])
    grid = cv2.copyMakeBorder(grid, 0, hh - grid.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    overview = cv2.copyMakeBorder(overview, 0, hh - overview.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    cv2.imwrite(path, np.hstack([overview, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    names = sys.argv[1:] or [k for k in json.load(open(os.path.join(ROOT, "data", "docunet_gt_approx.json")))
                             if not k.startswith("_")]
    approx_all = json.load(open(os.path.join(ROOT, "data", "docunet_gt_approx.json"), encoding="utf-8"))
    manual = set(approx_all.get("_manual", []))
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(ROOT, "data", "docunet_gt_corners.json")
    out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {
        "_comment": "docunet invalid 22장의 검출 정답. 좌표계 = data/images_recovered/docunet_<id>.png 의 픽셀"
                    "(긴 변 1000px 작업 좌표), 좌상-우상-우하-좌하. scripts/label_gt_docunet.py 가 반자동으로 만든다."}
    for name in names:
        val = approx_all.get(name)
        if val is None:
            out[name] = None
            continue
        img = load(name)
        if name in manual:
            out[name] = np.round(np.asarray(val, float), 1).tolist()
            check_image(img, np.asarray(val, float), os.path.join(OUT, f"{name}.jpg"), None)
            print(f"{name}: manual (no refine) -> {out[name]}")
            continue
        gray = to_gray(img)
        try:
            q = refine(gray, val)
        except Exception as e:  # noqa: BLE001
            print(f"{name}: refine failed {e!r}")
            continue
        shift = float(np.abs(q - np.asarray(val, float)).max())
        if shift > 45:
            print(f"{name}: NEEDS REVIEW (shift {shift:.1f}px) -- approx kept")
            q = np.asarray(val, float)
        out[name] = np.round(q, 1).tolist()
        check_image(img, q, os.path.join(OUT, f"{name}.jpg"), val)
        print(f"{name}: shift {shift:.1f}px -> {out[name]}")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
