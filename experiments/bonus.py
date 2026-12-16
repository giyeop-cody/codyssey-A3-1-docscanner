"""보너스 과제 1~3.

1) 컨볼루션 직접 구현: 4중 for / 2중 for+패치 내적 / 벡터화 / stride+einsum / 분리형 / OpenCV 속도 비교
2) 종횡비 자동 보정: 실제 비율을 아는 문서(A4 = 1:1.414, 명함 = 50:90)에서 '변 길이' 방식과 '사영 추정' 방식의 오차
3) PDF 내보내기: 성공한 스캔본을 한 PDF 로 묶는다
출력: results/bonus_convolution.csv, results/bonus_aspect.csv, results/figures/bonus_convolution.png, results/scans/scans_success.pdf
"""
from __future__ import annotations

import csv
import os
import time

import cv2
import numpy as np

from common import FIGURES, OUTPUT, RESULTS, load_gt, load_image, setup_matplotlib
from docscan.convolution import (conv2d_loop, conv2d_loop_patch, conv2d_strided, conv2d_vectorized,
                                 gaussian_blur_separable, gaussian_kernel)
from docscan.geometry import estimate_aspect_ratio, output_size, output_size_from_edges
from docscan.pdf_export import save_pdf


def bench(fn, *args, repeat=3):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best


def convolution():
    gray = cv2.cvtColor(load_image("cv19_05"), cv2.COLOR_BGR2GRAY)
    rows = []
    for size in (64, 128, 256):
        img = cv2.resize(gray, (size, size))
        for k in (3, 7, 15):
            kern = gaussian_kernel(k, 0.3 * ((k - 1) * 0.5 - 1) + 0.8)
            ref = cv2.GaussianBlur(img.astype(np.float64), (k, k), 0.3 * ((k - 1) * 0.5 - 1) + 0.8)
            r = {"size": size, "k": k}
            if size <= 64:  # 4중 for 는 너무 느려서 작은 크기만
                r["loop4_s"] = bench(conv2d_loop, img, kern, repeat=1)
            if size <= 128:
                r["loop2_patch_s"] = bench(conv2d_loop_patch, img, kern, repeat=1)
            r["vectorized_s"] = bench(conv2d_vectorized, img, kern)
            r["strided_einsum_s"] = bench(conv2d_strided, img, kern)
            r["separable_s"] = bench(gaussian_blur_separable, img, k)
            r["opencv_s"] = bench(cv2.GaussianBlur, img.astype(np.float64), (k, k), 0.0)
            r["max_abs_diff_vs_opencv"] = float(np.abs(conv2d_vectorized(img, kern) - ref).max())
            rows.append(r)
            print(r)
    keys = ["size", "k", "loop4_s", "loop2_patch_s", "vectorized_s", "strided_einsum_s", "separable_s", "opencv_s",
            "max_abs_diff_vs_opencv"]
    with open(os.path.join(RESULTS, "bonus_convolution.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sel = [r for r in rows if r["k"] == 7]
    names = [("loop4_s", "4중 for"), ("loop2_patch_s", "2중 for + 패치 내적"), ("vectorized_s", "벡터화 (k² 이동 합)"),
             ("strided_einsum_s", "stride + einsum"), ("separable_s", "분리형 1D×2"), ("opencv_s", "OpenCV")]
    for key, label in names:
        xs = [r["size"] for r in sel if key in r]
        ys = [r[key] * 1000 for r in sel if key in r]
        ax.plot(xs, ys, "o-", label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("이미지 한 변 (px), 커널 7x7")
    ax.set_ylabel("시간 (ms, 로그)")
    ax.set_title("가우시안 블러 구현별 속도", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "bonus_convolution.png"))
    plt.close(fig)


TRUE_RATIO = {  # 짧은 변 / 긴 변
    "cv19_03": 210 / 297, "cv19_04": 210 / 297, "cv19_05": 210 / 297, "cv19_09": 210 / 297,
    "cv19_11": 210 / 297, "cv19_13": 210 / 297, "cv19_16": 210 / 297, "cv19_18": 210 / 297,
    "cv19_19": 210 / 297, "cv19_14": 50 / 90,
}


def aspect():
    gt = load_gt()
    rows = []
    for key, true in TRUE_RATIO.items():
        img = load_image(key)
        q = np.array(gt[key], np.float32)
        w1, h1 = output_size_from_edges(q)
        w2, h2 = output_size(q, img.shape, "auto")
        r_est = estimate_aspect_ratio(q, img.shape)
        e1 = min(w1, h1) / max(w1, h1)
        e2 = min(w2, h2) / max(w2, h2)
        rows.append({"id": key, "true_short_long": round(true, 4),
                     "edges_ratio": round(e1, 4), "edges_err_pct": round(100 * (e1 - true) / true, 1),
                     "auto_ratio": round(e2, 4), "auto_err_pct": round(100 * (e2 - true) / true, 1),
                     "projective_solved": r_est is not None})
        print(rows[-1])
    with open(os.path.join(RESULTS, "bonus_aspect.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    m1 = np.mean([abs(r["edges_err_pct"]) for r in rows])
    m2 = np.mean([abs(r["auto_err_pct"]) for r in rows])
    print(f"mean |error|: edges {m1:.1f}%  auto {m2:.1f}%")


def pdf():
    import json

    summary = list(csv.DictReader(open(os.path.join(RESULTS, "levels.csv"), encoding="utf-8")))
    ok = [r["id"] for r in summary if r["level"] == "2" and r["success"] == "True"]
    pages = [cv2.imread(os.path.join(OUTPUT, f"{k}_scanned.png"), cv2.IMREAD_GRAYSCALE) for k in ok]
    path = save_pdf([p for p in pages if p is not None], os.path.join(OUTPUT, "scans_success.pdf"))
    print("pdf:", path, json.dumps(ok))


if __name__ == "__main__":
    convolution()
    aspect()
    pdf()
