"""파라미터 딜레마 실험 (6.3).

이미지 i 마다 (블러 k, Canny low, Canny high) 조합 theta 를 격자 탐색해 성공 여부 s_i(theta) 를 기록한다.
  S(theta)  = 평균_i s_i(theta)
  S_single  = max_theta S(theta)           -> 모든 이미지에 같은 값을 쓸 때의 최선
  S_oracle  = 평균_i max_theta s_i(theta)  -> 이미지마다 최적값을 고를 수 있을 때
  Delta     = S_oracle - S_single          -> 파라미터 딜레마의 크기 (= 입력에 따라 파라미터를 고르는 방법이 얻을 수 있는 여지)

Level 0 파이프라인(블러 -> Canny -> 윤곽선 -> approxPolyDP)으로 돈다. 이 세 파라미터가 직접 작용하는 곳이 Level 0 이기 때문이다.
출력: results/param_grid.csv, results/param_grid_summary.json, results/figures/param_heatmap.png, results/figures/param_dilemma_pair.png
"""
from __future__ import annotations

import csv
import itertools
import json
import os

import numpy as np

from common import FIGURES, RESULTS, load_conditions, load_gt, load_image, setup_matplotlib
from docscan.metrics import TAU, corner_error
from docscan.detect import detect_level0
from docscan.preprocess import resize_max

KS = [1, 3, 5, 7, 9, 11, 15]
LOWS = [5, 10, 20, 35, 50, 75, 100, 150]
HIGHS = [20, 40, 70, 100, 150, 200, 250, 300]
EPS = [0.01, 0.02, 0.04, 0.07]   # approxPolyDP 허용 오차 비율 (둘레 대비)
COMBOS = [(k, lo, hi, e) for k, lo, hi, e in itertools.product(KS, LOWS, HIGHS, EPS) if hi > lo]
DEFAULT = (5, 50, 150, 0.02)


def main():
    plt = setup_matplotlib()
    conds = load_conditions()
    gt = load_gt()
    ids = [c["id"] for c in conds]
    S = np.zeros((len(ids), len(COMBOS)), bool)
    E = np.full((len(ids), len(COMBOS)), np.nan)
    for i, key in enumerate(ids):
        if gt[key] is None:
            continue  # 정답 정의 불가 -> 모든 조합에서 실패
        img = load_image(key)
        small, s = resize_max(img, 1000)
        g = np.array(gt[key]) * s
        for j, (k, lo, hi, eps) in enumerate(COMBOS):
            q = detect_level0(small, k, lo, hi, eps_ratio=eps)[0]
            if q is not None:
                e = corner_error(q, g, small.shape)[0]
                E[i, j] = e
                S[i, j] = e <= TAU
        print(key, int(S[i].sum()), "/", len(COMBOS))

    per_combo = S.mean(0)
    best_j = int(np.argmax(per_combo))
    S_single = float(per_combo[best_j])
    S_oracle = float(S.any(1).mean())
    defined = np.array([gt[k] is not None for k in ids])
    summary = {
        "n_images": len(ids), "n_combos": len(COMBOS), "tau": TAU,
        "S_single": round(S_single, 3), "best_single_combo": dict(zip(("blur_k", "low", "high", "eps"), COMBOS[best_j])),
        "S_default(5,50,150,0.02)": round(float(per_combo[COMBOS.index(DEFAULT)]), 3),
        "S_oracle": round(S_oracle, 3), "Delta": round(S_oracle - S_single, 3),
        "defined_only": {
            "n": int(defined.sum()),
            "S_single": round(float(S[defined].mean(0).max()), 3),
            "S_oracle": round(float(S[defined].any(1).mean()), 3),
        },
        "images_never_solved": [k for k, ok in zip(ids, S.any(1)) if not ok],
        "per_image_n_success": {k: int(v) for k, v in zip(ids, S.sum(1))},
        "all_success_combo_exists": bool(S[S.any(1)].all(0).any()),
        "n_combos_solving_all_solvable": int(S[S.any(1)].all(0).sum()),
    }
    summary["defined_only"]["Delta"] = round(summary["defined_only"]["S_oracle"] - summary["defined_only"]["S_single"], 3)
    # 서로 겹치지 않는 '성공 조합'을 가진 이미지 쌍 (A 의 최적이 B 에서 실패)
    solvable = [i for i in range(len(ids)) if S[i].any()]
    pairs = []
    for a, b in itertools.combinations(solvable, 2):
        inter = int((S[a] & S[b]).sum())
        pairs.append((inter, ids[a], ids[b], int(S[a].sum()), int(S[b].sum())))
    pairs.sort()
    summary["disjoint_pairs"] = [p[1:] for p in pairs if p[0] == 0]
    with open(os.path.join(RESULTS, "param_grid_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    with open(os.path.join(RESULTS, "param_grid.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["id"] + [f"k{k}_l{lo}_h{hi}_e{e}" for k, lo, hi, e in COMBOS])
        for key, row in zip(ids, S.astype(int)):
            w.writerow([key] + row.tolist())
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image_n_success"}, ensure_ascii=False, indent=1))

    # --- 히트맵: 이미지 x 조합 (조합은 성공 이미지 수 순으로 정렬)
    order = np.argsort(-per_combo, kind="stable")
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.imshow(S[:, order], aspect="auto", cmap="Greens", interpolation="nearest", vmin=0, vmax=1.3)
    ax.set_yticks(range(len(ids)), [f"{k[-2:]} ({conds[i]['condition']})" for i, k in enumerate(ids)], fontsize=7)
    ax.set_xlabel(f"(blur k, Canny low, high, eps) 조합 {len(COMBOS)}개 — 왼쪽일수록 더 많은 이미지에서 성공")
    ax.set_title(f"이미지 x 파라미터 성공 행렬 (Level 0).  S_single={S_single:.2f}  S_oracle={S_oracle:.2f}  Δ={S_oracle - S_single:.2f}")
    ax.set_xticks([])
    ax2 = ax.twinx()
    ax2.plot(per_combo[order] * len(ids), color="#c62828", lw=1)
    ax2.set_ylabel("성공 이미지 수", color="#c62828")
    ax2.set_ylim(0, len(ids))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "param_heatmap.png"))
    plt.close(fig)

    # --- 쌍 비교: 성공 조합이 겹치지 않는(또는 가장 적게 겹치는) 두 이미지의 (low, high) 지도
    inter, a_id, b_id, _, _ = pairs[0]
    a, b = ids.index(a_id), ids.index(b_id)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, i, title in ((axes[0], a, a_id), (axes[1], b, b_id)):
        M = np.full((len(LOWS), len(HIGHS)), np.nan)
        for j, (k, lo, hi, eps) in enumerate(COMBOS):
            li, hi_i = LOWS.index(lo), HIGHS.index(hi)
            M[li, hi_i] = float(S[i, j]) if np.isnan(M[li, hi_i]) else max(M[li, hi_i], float(S[i, j]))
        ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, origin="lower")
        ax.set_xticks(range(len(HIGHS)), HIGHS, fontsize=7)
        ax.set_yticks(range(len(LOWS)), LOWS, fontsize=7)
        ax.set_xlabel("Canny high")
        ax.set_ylabel("Canny low")
        ax.set_title(f"{title}: 성공 조합 {int(S[i].sum())}개 (어떤 k, eps 로든 성공=초록)", fontsize=9)
    ax = axes[2]
    both = S[a] & S[b]
    ax.bar(["A only", "B only", "both"], [int((S[a] & ~S[b]).sum()), int((S[b] & ~S[a]).sum()), int(both.sum())],
           color=["#1565c0", "#ef6c00", "#2e7d32"])
    ax.set_title(f"A={a_id[-2:]} 과 B={b_id[-2:]} 의 성공 조합 교집합 = {int(both.sum())}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "param_dilemma_pair.png"))
    plt.close(fig)




# ---------------------------------------------------------------------------
# 추가 1: 이미지 A 의 최적 파라미터를 이미지 B 에 그대로 쓰면? (교차 적용 행렬)
# 추가 2: Level 1 게이트 임계값도 같은 딜레마를 갖는가? (후보를 한 번만 만들고 게이트만 바꿔 재판정)
# ---------------------------------------------------------------------------
def cross_and_gate():
    import cv2

    from docscan import detect
    from docscan.pipeline import _paper_like_frame

    plt = setup_matplotlib()
    conds = load_conditions()
    gt = load_gt()
    ids = [c["id"] for c in conds]
    import csv as _csv

    rows = list(_csv.reader(open(os.path.join(RESULTS, "param_grid.csv"), encoding="utf-8")))
    S = np.array([[int(x) for x in r[1:]] for r in rows[1:]], bool)

    # θ*_i: 이미지 i 에서 꼭짓점 오차가 가장 작은 조합 (성공 영역의 '가장 좋은 점')
    solv = [i for i in range(len(ids)) if S[i].any()]
    theta_star, errs = {}, {}
    for i in solv:
        img = load_image(ids[i])
        small, s = resize_max(img, 1000)
        g = np.array(gt[ids[i]]) * s
        best = (9, None)
        for j in np.nonzero(S[i])[0]:
            k, lo, hi, eps = COMBOS[j]
            q = detect_level0(small, k, lo, hi, eps_ratio=eps)[0]
            e = corner_error(q, g, small.shape)[0]
            if e < best[0]:
                best = (e, j)
        theta_star[i] = best[1]
        errs[i] = best[0]
    C = np.array([[S[j, theta_star[i]] for j in solv] for i in solv])
    cross = {
        "theta_star": {ids[i]: dict(zip(("blur_k", "low", "high", "eps"), COMBOS[theta_star[i]])) for i in solv},
        "cross_success_rate_offdiag": round(float((C.sum() - np.trace(C)) / (C.size - len(C))), 3),
        "failures": [(ids[solv[a]], ids[solv[b]]) for a in range(len(solv)) for b in range(len(solv)) if not C[a, b]],
    }
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(C, cmap="RdYlGn", vmin=0, vmax=1)
    lab = [ids[i][-2:] for i in solv]
    ax.set_xticks(range(len(solv)), lab)
    ax.set_yticks(range(len(solv)), [f"θ*({x})" for x in lab])
    for a in range(len(solv)):
        for b in range(len(solv)):
            ax.text(b, a, "O" if C[a, b] else "X", ha="center", va="center", fontsize=9)
    ax.set_xlabel("적용 대상 이미지 B")
    ax.set_title("이미지 A 의 최적 θ* 를 B 에 적용 (Level 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "param_cross.png"))
    plt.close(fig)

    # --- 게이트 임계값 스윕 (Level 1)
    gates = [round(x, 2) for x in np.arange(0.45, 1.0, 0.05)]
    G = np.zeros((len(ids), len(gates)), bool)
    for i, key in enumerate(ids):
        if gt[key] is None:
            continue
        img = load_image(key)
        small, s = resize_max(img, 1000)
        g = np.array(gt[key]) * s
        q0, _ = detect.detect_level0(small)
        scorer = detect.QuadScorer(small)
        c0 = scorer.evaluate(detect.Candidate(q0, "contour")) if q0 is not None else None
        cands, _ = detect.level1_candidates(small, scorer=scorer)
        for c in cands:
            scorer.evaluate(c)
        valid = [c for c in cands if c.valid]
        paper = _paper_like_frame(small)
        h, w = small.shape[:2]
        for j, gate in enumerate(gates):
            q = None
            if c0 is not None and c0.valid and c0.quality >= gate:
                q = c0.quad
            else:
                ranked = sorted(valid, key=lambda c: (1 + c.quality + 0.25 * c.area_ratio) if c.quality >= gate else c.quality,
                                reverse=True)
                if ranked and ranked[0].quality >= gate:
                    q = ranked[0].quad
                elif paper:
                    q = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
            G[i, j] = q is not None and corner_error(q, g, small.shape)[0] <= TAU
        print("gate", key, G[i].astype(int).tolist())
    per_gate = G.mean(0)
    gate_summary = {
        "gates": gates, "success_per_gate": [int(x) for x in G.sum(0)],
        "S_single": round(float(per_gate.max()), 3), "best_gate": gates[int(np.argmax(per_gate))],
        "S_oracle": round(float(G.any(1).mean()), 3),
        "Delta": round(float(G.any(1).mean() - per_gate.max()), 3),
        "per_image_ok_gates": {ids[i]: [gates[j] for j in np.nonzero(G[i])[0]] for i in range(len(ids)) if G[i].any()},
    }
    fig, ax = plt.subplots(figsize=(8, 4.4))
    show = [i for i in range(len(ids)) if gt[ids[i]] is not None]
    ax.imshow(G[show], cmap="Greens", vmin=0, vmax=1.3, aspect="auto")
    ax.set_yticks(range(len(show)), [ids[i][-2:] for i in show], fontsize=8)
    ax.set_xticks(range(len(gates)), gates, fontsize=8)
    ax.set_xlabel("Level 1 게이트 임계값 (지지율+색대비)/2")
    ax.set_title(f"게이트 하나로 고정: 최대 {int(G.sum(0).max())}장 / 이미지별 최적: {int(G.any(1).sum())}장", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "param_gate.png"))
    plt.close(fig)

    with open(os.path.join(RESULTS, "param_grid_summary.json"), encoding="utf-8") as fp:
        summary = json.load(fp)
    summary["cross_application"] = cross
    summary["gate_sweep_level1"] = gate_summary
    with open(os.path.join(RESULTS, "param_grid_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    print(json.dumps(cross, ensure_ascii=False))
    print(json.dumps(gate_summary, ensure_ascii=False))


if __name__ == "__main__":
    import sys as _sys

    if "--skip-grid" not in _sys.argv:
        main()
    cross_and_gate()
