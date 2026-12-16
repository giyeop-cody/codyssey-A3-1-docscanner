"""13절(4차) 그림: 종이 전체로 넓히기, 경계 곡선 보정 전후.

python experiments/figures_v4.py -> results/figures/expand_examples.jpg, results/figures/boundary_real.jpg
"""
from __future__ import annotations

import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan.pipeline import ALL_RULES, scan  # noqa: E402

from common import DATA, FIGURES, load_image  # noqa: E402

H = 360


def fit(img, h=H):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (255, 255, 255), -1)
    cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def overlay(img, quad, color):
    v = img.copy()
    cv2.polylines(v, [np.int32(quad)], True, color, max(3, img.shape[0] // 150), cv2.LINE_AA)
    return v


def grid(rows):
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 4, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    return np.vstack(rows)


def expand_figure():
    rows = []
    no_expand = tuple(r for r in ALL_RULES if r != "expand")
    for key in ("ex_d04", "ex_d08", "ex_d09", "ex_d11"):
        f = glob.glob(os.path.join(DATA, "extra", "dewarp", key + ".*"))[0]
        img = cv2.imread(f)
        before = scan(img, level=1, rules=no_expand)
        after = scan(img, level=3)
        rows.append(np.hstack([
            label(fit(overlay(img, before.quad, (0, 0, 255))), f"{key[3:]} before (3rd)"),
            label(fit(overlay(img, after.quad, (0, 200, 0))), "after: expand"),
            label(fit(after.warped), "Level 2 output"),
        ]))
    cv2.imwrite(os.path.join(FIGURES, "expand_examples.jpg"), grid(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def boundary_figure():
    rows = []
    items = [("cv19_02", None), ("ex_d12", "dewarp"), ("ex_d01", "dewarp")]
    for key, sub in items:
        img = load_image(key) if sub is None else cv2.imread(glob.glob(os.path.join(DATA, "extra", sub, key + ".*"))[0])
        r1 = scan(img, level=1)
        r2 = scan(img, level=3)
        b1 = r1.straight_before.get("bow")
        b2 = r2.straight_after.get("bow")
        rows.append(np.hstack([
            label(fit(overlay(img, r1.quad, (0, 0, 255))), key.replace("cv19_", "") + " input"),
            label(fit(r1.warped), "Level 1 (homography)" + (f" bow {b1:.2f}" if b1 else "")),
            label(fit(r2.warped), "Level 2 (boundary+surface)" + (f" bow {b2:.2f}" if b2 else "")),
        ]))
    cv2.imwrite(os.path.join(FIGURES, "boundary_real.jpg"), grid(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    expand_figure()
    boundary_figure()
