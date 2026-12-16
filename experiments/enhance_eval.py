"""(7차) 후처리 평가: 깨끗한 합성 문서에 열화를 하나씩 입히고, 기존 출력(평탄화 + 적응형 이진화)과
새 후처리(docscan.enhance)를 정답과 비교한다. 실제 사진 예시 그림도 만든다.

출력: results/enhance_eval.csv, results/figures/enhance_synthetic.jpg, results/figures/enhance_examples.jpg
"""
from __future__ import annotations

import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.enhance import enhance  # noqa: E402
from docscan.pipeline import scan  # noqa: E402
from docscan.preprocess import resize_max, scan_binarize  # noqa: E402

H, W = 1400, 1000
WORDS = "scanner shadow crease noise paper document edge light corner fold text line page".split()


def clean_page(seed: int = 0):
    """흰 종이 + 글자(크기 3종) + 색 상자 + 회색 사진 블록. (bgr, ink 정답 마스크, 내용 경계 상자)"""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 250, np.uint8)
    y = 120
    cv2.putText(img, "DOCUMENT TITLE", (110, y), cv2.FONT_HERSHEY_DUPLEX, 1.6, (20, 20, 20), 3, cv2.LINE_AA)
    y += 70
    while y < 1200:
        scale, th, gap = [(0.9, 2, 42), (0.6, 1, 32), (0.45, 1, 26)][int(rng.integers(0, 3))]
        x = 110
        line = []
        while x < W - 220:
            wd = WORDS[int(rng.integers(0, len(WORDS)))]
            line.append(wd)
            x += int(cv2.getTextSize(wd + " ", cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0])
        cv2.putText(img, " ".join(line), (110, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), th, cv2.LINE_AA)
        y += gap
        if 640 < y < 700:
            cv2.rectangle(img, (110, y), (420, y + 150), (60, 60, 200), -1)        # 색 상자 (빨강)
            cv2.rectangle(img, (480, y), (880, y + 150), (150, 150, 150), -1)      # 회색 사진 블록
            y += 190
    ink = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    ys, xs = np.nonzero(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 240)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    return img, ink, box


def shadow(img, rng):
    """날카로운 대각선 그림자 + 부드러운 조명 기울기, 그림자는 푸른 기."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0.3, 0.7)
    edge = (xx * np.cos(a) + yy * np.sin(a)) - rng.uniform(0.35, 0.6) * (W * np.cos(a) + H * np.sin(a))
    m = 1 / (1 + np.exp(edge / rng.uniform(3, 30)))
    depth = rng.uniform(0.35, 0.6)
    gain = 1 - (1 - depth) * m
    grad = 0.85 + 0.15 * xx / W
    tint = np.stack([1.0 + 0.08 * m, np.ones_like(m), 1 - 0.08 * m], -1)  # B 조금 높게, R 조금 낮게
    out = img.astype(np.float32) * (gain * grad)[..., None] * tint
    return np.clip(out, 0, 255).astype(np.uint8), None


def crease(img, rng):
    """구김 자국: 옅은 가는 선(반사율 0.82~0.92) + 접힌 그늘(한쪽이 약간 어두운 띠)."""
    f = np.ones((H, W), np.float32)
    marks = np.zeros((H, W), np.uint8)
    for _ in range(14):
        pts = [(rng.uniform(0, W), rng.uniform(0, H))]
        for _ in range(4):
            x, y = pts[-1]
            pts.append((x + rng.normal(0, 120), y + rng.normal(0, 120)))
        p = np.array(pts, np.int32)
        v = rng.uniform(0.82, 0.92)
        tmp = np.ones((H, W), np.float32)
        cv2.polylines(tmp, [p], False, v, int(rng.integers(1, 3)), cv2.LINE_AA)
        f = np.minimum(f, tmp)
        cv2.polylines(marks, [p], False, 1, 3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x0 = rng.uniform(0.3, 0.7) * W
    f *= 1 - 0.12 * np.exp(-np.maximum(xx - x0, 0) / 60) * (xx > x0)  # 접힌 선 오른쪽 그늘
    return np.clip(img.astype(np.float32) * f[..., None], 0, 255).astype(np.uint8), marks


def noise(img, rng):
    out = img.astype(np.float32) + rng.normal(0, 10, img.shape)
    sp = rng.random(img.shape[:2]) < 0.002
    out[sp] = 40
    return np.clip(out, 0, 255).astype(np.uint8), None


def blur(img, rng):
    return cv2.GaussianBlur(img, (0, 0), 1.3), None


def border(img, rng):
    """dewarp 뒤 남은 배경 띠: 왼쪽과 아래에 나뭇결 띠. 종이 마스크도 돌려준다."""
    out = img.copy()
    wood = np.zeros((H, W, 3), np.uint8)
    wood[:] = (60, 110, 160)
    wood = np.clip(wood.astype(np.float32) + 25 * np.sin(np.arange(W) / 7.0)[None, :, None]
                   + rng.normal(0, 8, wood.shape), 0, 255).astype(np.uint8)
    bw, bh = int(rng.uniform(0.04, 0.08) * W), int(rng.uniform(0.03, 0.06) * H)
    paper = np.ones((H, W), np.uint8)
    paper[:, :bw] = 0
    paper[H - bh:, :] = 0
    out[paper == 0] = wood[paper == 0]
    return out, paper


DEGS = {"shadow": shadow, "crease": crease, "noise": noise, "blur": blur, "border": border}


def metrics(binary, gray, ink, marks=None, region=None, fills=None):
    """binary: 0=글자. ink: 정답 글자. region: 평가할 영역 (배경 띠 제외).

    fills: 칠해진 면(회색 블록). 종이 얼룩(paper_std)·구김 대비는 면을 뺀 빈 종이에서만 잰다.
    """
    region = np.ones_like(ink, bool) if region is None else region.astype(bool)
    pred = (binary == 0) & region
    gt = (ink > 0) & region
    tp = float((pred & gt).sum())
    prec = tp / max(pred.sum(), 1)
    rec = tp / max(gt.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    far = cv2.dilate(ink, np.ones((7, 7), np.uint8)) == 0
    if fills is not None:
        far &= cv2.dilate(fills, np.ones((9, 9), np.uint8)) == 0
    paper = far & region
    out = {"f1": round(f1, 3), "precision": round(prec, 3), "recall": round(rec, 3),
           "false_ink": round(float(pred[paper].mean()), 4),
           "paper_std": round(float(gray[paper].std()), 1)}
    if marks is not None:
        mk = (marks > 0) & far & region
        # 구김 선이 주변 종이보다 얼마나 어두운가 (밝기 차, 0 이면 보이지 않음)
        out["crease_contrast"] = round(float(np.median(gray[paper]) - gray[mk].mean()), 1)
    # 선명도: 정답 글자 경계에서의 평균 기울기
    e = cv2.morphologyEx(ink, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    g = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1) ** 2
    out["edge_grad"] = round(float(np.sqrt(g[e & region]).mean()), 1)
    return out


def run_synthetic(seeds=(0, 1, 2)):
    rows = []
    panels = []
    for seed in seeds:
        rng = np.random.default_rng(100 + seed)
        img, ink, box = clean_page(seed)
        g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fills = ((g0 > 128) & (g0 < 200)).astype(np.uint8)   # 회색 블록 (150)
        fills = cv2.morphologyEx(fills, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        for name, fn in list(DEGS.items()) + [("all", None)]:
            marks, paper = None, None
            if fn is None:
                d = img
                for k in ("shadow", "crease", "noise", "blur", "border"):
                    d, extra = DEGS[k](d, rng)
                    if k == "crease":
                        marks = extra
                    if k == "border":
                        paper = extra
            else:
                d, extra = fn(img, rng)
                marks = extra if name == "crease" else None
                paper = extra if name == "border" else None
            region = paper
            # 기존: 평탄화 + 적응형 이진화 (배경 띠는 지우지 않는다)
            t0 = time.time()
            b_old = scan_binarize(d)
            g_old = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
            t1 = time.time()
            clean, b_new, info = enhance(d, paper_mask=paper, crop=False)
            t2 = time.time()
            g_new = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
            m_old = metrics(b_old, g_old, ink, marks, region, fills)
            m_new = metrics(b_new, g_new, ink, marks, region, fills)
            # 회색 블록(반사율 0.6)이 남았는가: 펴진 결과에서 블록 안 밝기의 중앙값 (원본 150)
            row_fill = float(np.median(g_new[fills > 0]))
            row = {"seed": seed, "degradation": name, "gray_block": round(row_fill, 1)}
            row.update({f"old_{k}": v for k, v in m_old.items()})
            row.update({f"new_{k}": v for k, v in m_new.items()})
            if paper is not None:
                bg = paper == 0
                row["old_border_left"] = round(float((b_old[bg] == 0).mean()), 3)
                row["new_border_left"] = round(float((b_new[bg] == 0).mean()), 3)
            # 여백 자르기: 내용 경계 상자 대비 출력 크기
            _, _, info_c = enhance(d, paper_mask=paper, crop=True)
            if info_c.crop is not None:
                x0, y0, x1, y1 = info_c.crop
                bx0, by0, bx1, by1 = box
                row["crop_area"] = round((x1 - x0) * (y1 - y0) / (W * H), 3)
                row["crop_keeps_content"] = int(x0 <= bx0 and y0 <= by0 and x1 >= bx1 and y1 >= by1)
            row["old_sec"] = round(t1 - t0, 3)
            row["new_sec"] = round(t2 - t1, 3)
            rows.append(row)
            if seed == seeds[0]:
                panels.append((name, d, b_old, clean))
    return rows, panels


def summarize(rows):
    out = {}
    for name in list(DEGS) + ["all"]:
        rs = [r for r in rows if r["degradation"] == name]
        s = {}
        for k in rs[0]:
            if k in ("seed", "degradation"):
                continue
            vals = [r[k] for r in rs if k in r]
            if vals:
                s[k] = round(float(np.mean(vals)), 3)
        out[name] = s
    return out


def synthetic_figure(panels, path):
    tiles = []
    for name, d, b_old, clean in panels:
        row = [cv2.resize(x if x.ndim == 3 else cv2.cvtColor(x, cv2.COLOR_GRAY2BGR), (300, 420))
               for x in (d, b_old, clean)]
        lab = np.full((30, 300 * 3, 3), 255, np.uint8)
        cv2.putText(lab, f"{name}: input | old binarize | new clean", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        tiles.append(np.vstack([lab, np.hstack(row)]))
    grid = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.full_like(tiles[i], 255)])
            for i in range(0, len(tiles), 2)]
    cv2.imwrite(path, np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 88])


REAL = ["data/images/cv19_13.png", "data/images/cv19_18.png", "data/extra/dewarp/ex_d14.png",
        "data/extra/dewarp/ex_d12.png", "data/extra/docunet/25_1.*", "data/extra/docunet/57_1.*"]


def real_figure(path, height=520):
    rows, times = [], []
    for pat in REAL:
        fs = glob.glob(os.path.join(ROOT, pat))
        if not fs:
            continue
        img = cv2.imread(fs[0])
        res = scan(img, 2, enhance_output=False)
        if res.warped is None:
            continue
        old = scan_binarize(res.warped)
        t = time.time()
        res2 = scan(img, 2)
        times.append(time.time() - t)
        tiles = []
        for x in (res.warped, old, res2.clean, res2.scan):
            x = x if x.ndim == 3 else cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
            x, _ = resize_max(x, 2000)
            tiles.append(cv2.resize(x, (int(x.shape[1] * height / x.shape[0]), height)))
        lab = np.full((28, sum(t.shape[1] for t in tiles) + 8 * 3, 3), 255, np.uint8)
        cv2.putText(lab, os.path.basename(fs[0]) + ": warped | old binarize | new clean | new binary",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        sep = np.full((height, 8, 3), 255, np.uint8)
        body = np.hstack([tiles[0], sep, tiles[1], sep, tiles[2], sep, tiles[3]])
        rows.append(np.vstack([lab, body]))
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 6, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(rows)


if __name__ == "__main__":
    rows, panels = run_synthetic()
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(ROOT, "results", "enhance_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for k, v in summarize(rows).items():
        print(k, v)
    synthetic_figure(panels, os.path.join(ROOT, "results", "figures", "enhance_synthetic.jpg"))
    print("real examples:", real_figure(os.path.join(ROOT, "results", "figures", "enhance_examples.jpg")))
