"""이미지 탐색적 분석 (EDA).

1) 20장 밝기 히스토그램과 통계 (평균, 표준편차, Otsu 분리도, 어두운 픽셀 비율)
2) 쉬운 5장 vs 어려운 15장 히스토그램 비교
3) 문서 경계 위 그래디언트 크기 M 을 Canny 임계값(50/150)과 비교
4) 같은 이미지를 점점 어둡게 만들며 경계 그래디언트와 검출 성공이 어떻게 무너지는지 확인

출력: results/eda_stats.csv, results/eda_darkening.csv, results/figures/eda_*.png
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np

from common import FIGURES, RESULTS, load_conditions, load_gt, load_image, setup_matplotlib
from docscan.metrics import corner_error
from docscan.pipeline import scan
from docscan.preprocess import histogram_stats, resize_max, to_gray

LOW, HIGH = 50, 150


def canny_gradient(gray_blur: np.ndarray) -> np.ndarray:
    """OpenCV Canny 기본값과 같은 L1 그래디언트 |Gx| + |Gy| (Sobel 3x3)."""
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)


def boundary_gradient(gray: np.ndarray, quad: np.ndarray, band: int = 3) -> np.ndarray:
    """정답 경계를 따라 법선 방향 ±band 픽셀 안의 최대 그래디언트 (화면 안 샘플만)."""
    M = canny_gradient(cv2.GaussianBlur(gray, (5, 5), 0))
    h, w = gray.shape
    q = np.asarray(quad, float)
    vals = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        n = np.array([-d[1], d[0]])
        for t in np.linspace(0.05, 0.95, int(L / 4)):
            p = a + t * (b - a)
            best = None
            for o in range(-band, band + 1):
                x, y = np.round(p + o * n).astype(int)
                if 0 <= x < w and 0 <= y < h:
                    best = M[y, x] if best is None else max(best, M[y, x])
            if best is not None:
                vals.append(best)
    return np.array(vals)


def main():
    plt = setup_matplotlib()
    conds = load_conditions()
    gt = load_gt()
    rows, hists = [], {}
    for c in conds:
        key = c["id"]
        img = load_image(key)
        small, s = resize_max(img, 1000)
        gray = to_gray(small)
        st = histogram_stats(gray)
        hist = np.bincount(gray.ravel(), minlength=256) / gray.size
        hists[key] = hist
        row = {"id": key, "condition": c["condition"], "difficulty": c["difficulty"]}
        row.update({k: round(v, 3) for k, v in st.items()})
        if gt[key] is not None and c["gt_status"] == "ok":
            M = boundary_gradient(gray, np.array(gt[key]) * s)
            row.update(bnd_grad_median=round(float(np.median(M)), 1),
                       bnd_frac_ge_high=round(float((M >= HIGH).mean()), 3),
                       bnd_frac_lt_low=round(float((M < LOW).mean()), 3))
        rows.append(row)
    keys = list(next(r for r in rows if "bnd_grad_median" in r).keys())
    with open(os.path.join(RESULTS, "eda_stats.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    # --- 그림 1: 20장 히스토그램 격자
    color = {"단순 배경 + 정면": "#2e7d32", "그림자": "#6a1b9a", "45도 이상 기울어짐": "#1565c0", "복잡한 배경": "#ef6c00"}
    fig, axes = plt.subplots(4, 5, figsize=(13, 8), sharex=True)
    for ax, r in zip(axes.ravel(), rows):
        ax.fill_between(np.arange(256), hists[r["id"]], color=color[r["condition"]], alpha=0.8, lw=0)
        ax.axvline(r["mean"], color="k", lw=0.8)
        ax.set_title(f"{r['id'][-2:]} μ={r['mean']:.0f} σ={r['std']:.0f} η={r['otsu_eta']:.2f}", fontsize=8)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in color.values()]
    fig.legend(handles, list(color.keys()), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("밝기 히스토그램 (작업 해상도 그레이스케일, μ 평균, σ 표준편차, η Otsu 분리도)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(FIGURES, "eda_histograms.png"))
    plt.close(fig)

    # --- 그림 2: 쉬운 vs 어려운 평균 히스토그램 + 통계 상자그림
    easy = [r["id"] for r in rows if r["difficulty"] == "easy"]
    hard = [r["id"] for r in rows if r["difficulty"] == "hard"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    for ids, name, col in ((easy, "easy (5)", "#2e7d32"), (hard, "hard (15)", "#c62828")):
        H = np.array([hists[i] for i in ids])
        ax.plot(H.mean(0), color=col, label=name)
        ax.fill_between(np.arange(256), np.percentile(H, 25, 0), np.percentile(H, 75, 0), color=col, alpha=0.15)
    ax.set_title("평균 히스토그램 (음영: 25~75%)", fontsize=10)
    ax.set_xlabel("밝기")
    ax.legend(frameon=False)
    for ax, k, title in ((axes[1], "std", "표준편차 σ (대비)"), (axes[2], "dark_frac", "어두운 픽셀(<64) 비율")):
        data = [[r[k] for r in rows if r["difficulty"] == d] for d in ("easy", "hard")]
        ax.boxplot(data, tick_labels=["easy", "hard"], widths=0.5)
        for j, d in enumerate(data):
            ax.scatter(np.full(len(d), j + 1) + np.random.default_rng(0).uniform(-0.08, 0.08, len(d)), d, s=14, alpha=0.7)
        ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "eda_easy_vs_hard.png"))
    plt.close(fig)

    # --- 그림 3: 경계 그래디언트 vs Canny 임계값
    bnd = [r for r in rows if "bnd_grad_median" in r]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter([r["mean"] for r in bnd], [r["bnd_grad_median"] for r in bnd],
               c=[color[r["condition"]] for r in bnd], s=40)
    for r in bnd:
        ax.annotate(r["id"][-2:], (r["mean"], r["bnd_grad_median"]), fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.axhline(HIGH, color="#c62828", ls="--", lw=1)
    ax.axhline(LOW, color="#ef6c00", ls="--", lw=1)
    ax.text(ax.get_xlim()[0], HIGH + 5, " Canny high=150", color="#c62828", fontsize=8)
    ax.text(ax.get_xlim()[0], LOW + 5, " Canny low=50", color="#ef6c00", fontsize=8)
    ax.set_xlabel("평균 밝기 μ")
    ax.set_ylabel("문서 경계 그래디언트 M (중앙값, L1)")
    ax.set_title("문서 경계의 그래디언트 크기는 이미지마다 3배 이상 다르다", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "eda_boundary_gradient.png"))
    plt.close(fig)

    # --- 실험 4: 어둡게 만들기 (쉬운 이미지 05, 19)
    dark_rows = []
    for key in ("cv19_05", "cv19_19"):
        img = load_image(key)
        g = np.array(gt[key])
        for f in (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08):
            rng = np.random.default_rng(0)
            # 저조도 촬영: 신호는 f 배, 센서 잡음은 그대로(σ=2) -> 신호 대 잡음비가 떨어진다.
            dark = np.clip(img.astype(np.float32) * f + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
            small, s = resize_max(dark, 1000)
            gray = to_gray(small)
            M = boundary_gradient(gray, g * s)
            r0 = scan(dark, level=0)
            r1 = scan(dark, level=1)
            e0 = corner_error(r0.quad, g, img.shape)[0] if r0.quad is not None else None
            e1 = corner_error(r1.quad, g, img.shape)[0] if r1.quad is not None else None
            dark_rows.append({"id": key, "factor": f, "mean": round(float(gray.mean()), 1),
                              "bnd_grad_median": round(float(np.median(M)), 1),
                              "frac_ge_high": round(float((M >= HIGH).mean()), 3),
                              "L0_error": None if e0 is None else round(e0, 4), "L0_ok": e0 is not None and e0 <= 0.02,
                              "L1_error": None if e1 is None else round(e1, 4), "L1_ok": e1 is not None and e1 <= 0.02})
            print(dark_rows[-1])
    with open(os.path.join(RESULTS, "eda_darkening.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(dark_rows[0].keys()))
        w.writeheader()
        w.writerows(dark_rows)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for key, col in (("cv19_05", "#1565c0"), ("cv19_19", "#2e7d32")):
        rs = [r for r in dark_rows if r["id"] == key]
        ax.plot([r["mean"] for r in rs], [r["bnd_grad_median"] for r in rs], "o-", color=col, label=f"{key[-2:]} boundary M")
        for r in rs:
            ax.scatter(r["mean"], r["bnd_grad_median"], s=90, facecolors="none",
                       edgecolors="#2e7d32" if r["L0_ok"] else "#c62828", lw=1.5)
    ax.axhline(HIGH, color="#c62828", ls="--", lw=1)
    ax.axhline(LOW, color="#ef6c00", ls="--", lw=1)
    ax.set_xlabel("평균 밝기 μ (원본에 0.08~1.0 을 곱함)")
    ax.set_ylabel("경계 그래디언트 M (중앙값)")
    ax.set_title("어두워지면 경계 그래디언트가 비례해 줄어 고정 임계값 아래로 내려간다\n(원: Level 0 성공=초록, 실패=빨강)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "eda_darkening.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
