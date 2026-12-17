"""14절(5차): 마스크 가설 선택과 외곽 유형 판정 결과.

python experiments/figures_v5.py
  -> results/shape_types.csv     이미지마다 가설 3개의 판정, 고른 가설, 외곽 유형, 사각형을 바꿨는지
  -> results/figures/shape_types.jpg     유형별 예시: 외곽 다각형의 꼭짓점을 화면 테두리 위(파랑) / 화면 안 볼록(초록) /
                                 화면 안 오목(빨강)으로 칠하고, 새 사각형(빨간 선)을 겹친다
  -> results/figures/shape_hyps.jpg      가설 선택 예시: 사각형 / 배경 / 색 마스크와 기각 사유
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan import shape  # noqa: E402
from docscan.pipeline import ALL_RULES, detect_quad  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402
from docscan.region import background_paper_mask, grabcut_paper_mask  # noqa: E402

from common import DATA, FIGURES, RESULTS  # noqa: E402

NO_EXPAND = tuple(r for r in ALL_RULES if r != "expand")
TYPE_EXAMPLES = ["cv19_13", "cv19_03", "ex_p18", "ex_d08", "ex_d09", "ex_d12", "ex_d04", "cv19_10"]
HYP_EXAMPLES = ["ex_d11", "cv19_07", "ex_p10", "ex_p20"]


def files():
    return (sorted(glob.glob(os.path.join(DATA, "images", "*"))) + sorted(glob.glob(os.path.join(DATA, "extra", "persp", "*")))
            + sorted(glob.glob(os.path.join(DATA, "extra", "dewarp", "*"))))


def run(path):
    small, _ = resize_max(cv2.imread(path), 1000)
    q, stage, *_, steps, _ = detect_quad(small, 1, rules=NO_EXPAND)
    if q is None:
        return small, None, None, None, {}
    pm = steps.get("paper_mask")
    q2, m, info = shape.resolve(small, q, None if pm is None else (pm > 0).astype(np.uint8))
    return small, q, q2, m, info


def fit(img, h=300):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def label(img, text, h=26):
    out = np.full((img.shape[0] + h, img.shape[1], 3), 255, np.uint8)
    out[h:] = img
    cv2.putText(out, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def draw_polygon(small, info):
    v = small.copy()
    poly = np.array(info.get("polygon") or [], np.int32)
    if len(poly) < 3:
        return v
    cv2.polylines(v, [poly], True, (255, 0, 255), 2, cv2.LINE_AA)
    onf = shape._on_frame(poly, small.shape)
    pf = poly.astype(np.float64)
    u = pf - np.roll(pf, 1, 0)
    w = np.roll(pf, -1, 0) - pf
    cr = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    sgn = np.sign(np.median(cr))
    for p, on, c in zip(poly, onf, cr):
        col = (255, 120, 0) if on else ((0, 200, 0) if c * sgn > 0 else (0, 0, 255))
        cv2.circle(v, tuple(int(x) for x in p), 9, col, -1, cv2.LINE_AA)
    return v


def grid(rows, cols):
    tiles = [r for r in rows]
    W = max(t.shape[1] for t in tiles)
    H = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, H - t.shape[0]), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    rows, keep = [], {}
    for f in files():
        key = os.path.splitext(os.path.basename(f))[0]
        small, q, q2, m, info = run(f)
        hy = info.get("hyps", {})
        row = {"id": key, "chosen": info.get("chosen"), "type": (info.get("shape") or {}).get("type"),
               "changed": bool(info.get("changed")), "reason": info.get("reason")}
        for n in ("quad", "bg", "color"):
            r = hy.get(n, {})
            row[f"{n}_ok"] = r.get("ok")
            row[f"{n}_why"] = r.get("why")
            row[f"{n}_growth"] = r.get("growth")
            row[f"{n}_contrast"] = r.get("contrast")
            row[f"{n}_ring_paper"] = r.get("ring_paper")
        sh = info.get("shape") or {}
        row.update(touched="/".join(sh.get("touched", [])), n_vertices=sh.get("n_vertices"),
                   n_on_frame=sh.get("n_on_frame"), convex_in=sh.get("convex_in"), reflex_in=sh.get("reflex_in"),
                   n_deep=len(sh.get("deep", [])), solidity=sh.get("solidity"))
        rows.append(row)
        print(row, flush=True)
        if key in TYPE_EXAMPLES or key in HYP_EXAMPLES:
            keep[key] = (small, q, q2, info)
    with open(os.path.join(RESULTS, "shape_types.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tiles = []
    for k in TYPE_EXAMPLES:
        small, q, q2, info = keep[k]
        v = draw_polygon(small, info)
        cv2.polylines(v, [np.int32(q)], True, (0, 200, 0), 3, cv2.LINE_AA)
        if q2 is not None:
            cv2.polylines(v, [np.int32(q2)], True, (0, 0, 255), 4, cv2.LINE_AA)
        sh = info.get("shape") or {}
        tiles.append(label(fit(v), f"{k}: {sh.get('type')} (frame {sh.get('n_on_frame')}, "
                                    f"in {sh.get('convex_in')}+/{sh.get('reflex_in')}-){' CHANGED' if q2 is not None else ''}"))
    cv2.imwrite(os.path.join(FIGURES, "shape_types.jpg"), grid(tiles, 4), [cv2.IMWRITE_JPEG_QUALITY, 85])

    rows_img = []
    colors = {"quad": (0, 200, 0), "bg": (255, 0, 0), "color": (0, 0, 255)}
    for k in HYP_EXAMPLES:
        small, q, q2, info = keep[k]
        ms = {"quad": grabcut_paper_mask(small, q), "bg": background_paper_mask(small),
              "color": shape.color_paper_mask(small, q)}
        v = small.copy()
        cv2.polylines(v, [np.int32(q)], True, (0, 200, 0), 3, cv2.LINE_AA)
        if q2 is not None:
            cv2.polylines(v, [np.int32(q2)], True, (0, 0, 255), 4, cv2.LINE_AA)
        line = [label(fit(v), f"{k}: chosen={info.get('chosen')}{' CHANGED' if q2 is not None else ''}")]
        for n, m in ms.items():
            t = small.copy()
            if m is not None:
                ov = t.copy()
                ov[m > 0] = colors[n]
                t = cv2.addWeighted(t, 0.55, ov, 0.45, 0)
            r = info["hyps"].get(n, {})
            txt = f"{n}: {'OK' if r.get('ok') else r.get('why')} g={r.get('growth')}"
            line.append(label(fit(t), txt))
        rows_img.append(np.hstack([np.pad(x, ((0, 0), (0, 0), (0, 0))) for x in _same_h(line)]))
    W = max(r.shape[1] for r in rows_img)
    rows_img = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows_img]
    cv2.imwrite(os.path.join(FIGURES, "shape_hyps.jpg"), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _same_h(tiles):
    H = max(t.shape[0] for t in tiles)
    return [np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]


if __name__ == "__main__":
    main()
