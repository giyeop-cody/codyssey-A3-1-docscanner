"""20장 x Level 0/1/2 정량 평가 + 규칙 누적(ablation) 실험.

출력
  results/levels.csv               이미지 x 레벨 상세 (단계, 오차, 직선도, 시간)
  results/summary_by_condition.csv 조건 x 레벨 성공률 (보고서 표)
  results/ablation.csv             Level 1 규칙을 하나씩 더할 때의 성공률
  results/summary.json
  output/<id>_*.{jpg,png}          최종 레벨 결과물 (스캔본, 펴진 컬러, 단계 몽타주)
  results/figures/gallery_L*.jpg, results/figures/levels_by_condition.png, results/figures/corner_error.png, results/figures/ablation.png
"""
from __future__ import annotations

import csv
import json
import os
import time

import cv2
import numpy as np

from common import (CONDITIONS, CONDITIONS_EN, FIGURES, OUTPUT, RESULTS, load_conditions, load_gt,
                    load_gt_fixed, load_image, setup_matplotlib)
from docscan.metrics import TAU, corner_error
from docscan.pipeline import ALL_RULES, scan
from docscan.preprocess import resize_max
from docscan.visualize import montage, step_images

STRAIGHT_THR = 2.0  # 텍스트 라인 처짐(bow) 허용치, 높이 1000 기준 px (쉬운 5장 최댓값 0.7 의 약 3배)


def judge(res, gt, shape):
    if gt is None:
        return None, None, False, "gt_undefined"
    if res.quad is None:
        return None, None, False, "not_found"
    e, same = corner_error(res.quad, gt, shape)
    ok_corner = e <= TAU
    bow = (res.straight_after or {}).get("bow")
    ok_straight = bow is None or bow <= STRAIGHT_THR
    if not ok_corner:
        return e, same, False, "corner_error"
    if not ok_straight:
        return e, same, False, "curved_text_lines"
    return e, same, True, "ok"


def run_levels(conds, gt, gt_fixed=None):
    gt_fixed = gt_fixed or gt
    rows = []
    for c in conds:
        key = c["id"]
        img = load_image(key)
        for level in (0, 1, 2):
            t0 = time.time()
            res = scan(img, level=level)
            dt = time.time() - t0
            e, same, ok, why = judge(res, gt[key], img.shape)
            ef, _, okf, _ = judge(res, gt_fixed[key], img.shape)
            sb, sa = res.straight_before or {}, res.straight_after or {}
            rows.append({
                "id": key, "condition": c["condition"], "level": level, "stage": res.stage,
                "gate_quality": round(res.support, 3), "valid": res.valid, "reason": res.reason,
                "corner_error": None if e is None else round(e, 4), "order_ok": same,
                "bow_before": sb.get("bow") and round(sb["bow"], 2), "bow_after": sa.get("bow") and round(sa["bow"], 2),
                "n_lines": sa.get("n_lines"), "dewarp": json.dumps(res.dewarp_info, ensure_ascii=False) if res.dewarp_info else "",
                "success": ok, "fail_type": why, "time_s": round(dt, 2),
                "corner_error_fixed_gt": None if ef is None else round(ef, 4), "success_fixed_gt": okf,
            })
            print(f"{key} L{level} {res.stage:32s} e={'-' if e is None else f'{e:.3f}'} {why}")
            if level == 2:
                save_outputs(key, img, res, gt[key], e, ok)
            yield_gallery(key, img, res, gt[key], e, ok, level)
    return rows


_gallery: dict[int, list] = {0: [], 1: [], 2: []}


def _overlay(img, res, gt, e, ok, key):
    small, s = resize_max(img, 700)
    vis = small.copy()
    if gt is not None:
        cv2.polylines(vis, [np.int32(np.array(gt) * s)], True, (0, 220, 0), 3, cv2.LINE_AA)
    if res.quad is not None:
        cv2.polylines(vis, [np.int32(res.quad * s)], True, (0, 0, 255), 2, cv2.LINE_AA)
    color = (0, 170, 0) if ok else (0, 0, 230)
    label = f"{key[-2:]} {'OK' if ok else 'FAIL'}" + ("" if e is None else f" e={e:.3f}")
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(vis, label, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return vis


def yield_gallery(key, img, res, gt, e, ok, level):
    _gallery[level].append(_overlay(img, res, gt, e, ok, key))


def save_gallery():
    for level, tiles in _gallery.items():
        th = 260
        ts = [cv2.resize(t, (int(t.shape[1] * th / t.shape[0]), th)) for t in tiles]
        rows, cur, width = [], [], 0
        for t in ts:
            if width + t.shape[1] > 1800 and cur:
                rows.append(cur)
                cur, width = [], 0
            cur.append(t)
            width += t.shape[1] + 4
        rows.append(cur)
        W = max(sum(t.shape[1] + 4 for t in r) for r in rows)
        canvas = []
        for r in rows:
            line = np.hstack([np.hstack([t, np.full((th, 4, 3), 255, np.uint8)]) for t in r])
            line = cv2.copyMakeBorder(line, 0, 4, 0, W - line.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            canvas.append(line)
        cv2.imwrite(os.path.join(FIGURES, f"gallery_L{level}.jpg"), np.vstack(canvas), [cv2.IMWRITE_JPEG_QUALITY, 85])


def save_outputs(key, img, res, gt, e, ok):
    cv2.imwrite(os.path.join(OUTPUT, f"{key}_steps.jpg"), montage(step_images(img, res), height=300),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    if res.scan is not None:
        sc, _ = resize_max(res.scan, 1400)
        wp, _ = resize_max(res.warped, 1400)
        cv2.imwrite(os.path.join(OUTPUT, f"{key}_scanned.png"), sc)
        cv2.imwrite(os.path.join(OUTPUT, f"{key}_warped.jpg"), wp, [cv2.IMWRITE_JPEG_QUALITY, 85])


def summarize(rows, conds, key="success"):
    table = []
    for cond in CONDITIONS + ["전체"]:
        r = {"condition": cond}
        for level in (0, 1, 2):
            sel = [x for x in rows if x["level"] == level and (cond == "전체" or x["condition"] == cond)]
            n = len(sel)
            s = sum(x[key] for x in sel)
            r[f"L{level}_success"] = s
            r[f"L{level}_fail"] = n - s
            r[f"L{level}_rate"] = round(100 * s / n, 1)
            r["n"] = n
        table.append(r)
    return table


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


ABLATION_STEPS = [
    ("L0 기본 (검증 없음)", None),
    ("+ 사각형 검증·게이트", ()),
    ("+ 평탄화 A/B 윤곽", ("flatten",)),
    ("+ 밝은 종이 마스크", ("flatten", "mask")),
    ("+ Hough 직선 교점", ("flatten", "mask", "hough")),
    ("+ LSD 선분 투표", ("flatten", "mask", "hough", "lsd")),
    ("+ 전체 프레임 폴백", ("flatten", "mask", "hough", "lsd", "full_frame")),
    ("+ GrabCut 영역 재선택", tuple(r for r in ALL_RULES if r != "expand")),
    ("+ 종이 전체로 넓히기", ALL_RULES),
]


def run_ablation(conds, gt, gt_fixed=None):
    gt_fixed = gt_fixed or gt
    out = []
    for name, rules in ABLATION_STEPS:
        succ, succ_f = [], []
        for c in conds:
            img = load_image(c["id"])
            res = scan(img, level=0) if rules is None else scan(img, level=1, rules=rules)
            _, _, ok, _ = judge(res, gt[c["id"]], img.shape)
            _, _, okf, _ = judge(res, gt_fixed[c["id"]], img.shape)
            succ.append(ok)
            succ_f.append(okf)
        out.append({"step": name, "success": int(sum(succ)), "n": len(succ),
                    "rate": round(100 * sum(succ) / len(succ), 1),
                    "solved_ids": " ".join(c["id"][-2:] for c, ok in zip(conds, succ) if ok),
                    "success_fixed_gt": int(sum(succ_f))})
        print("ablation", name, sum(succ))
    return out


# 규칙 하나가 새로 들여오는 '손으로 정한 숫자'(임계값, 비율, 커널) 개수. 코드에서 직접 센 값.
NEW_PARAMS = {
    "L0 기본 (검증 없음)": 6,       # blur k, Canny low/high, 팽창, 최소 면적 비율, eps 비율
    "+ 사각형 검증·게이트": 9,      # 면적 상/하한, 내각 상/하한, 변 비율, 지지 tol, 대비 offset/thr/L가중, 게이트
    "+ 평탄화 A/B 윤곽": 4,         # 배경 sigma 비율, eps, 적응형 block 비율, C
    "+ 밝은 종이 마스크": 5,        # 채도 상한, 밝기 분위수/하한, 모폴로지 커널, eps 목록
    "+ Hough 직선 교점": 5,         # 투표 임계, 중복 각/거리, 경계점수 하한, 군집당 직선 수
    "+ LSD 선분 투표": 4,           # 최소 선분 길이, 병합 각/거리, 상위 직선 수
    "+ 전체 프레임 폴백": 3,        # 테두리 폭, 채도/밝기 기준, 비율
    "+ GrabCut 영역 재선택": 9,     # 침식 비율, 반복 수, 색도 배율, 해상도 배율, 마스크 Hough 투표/중복 기준,
                                    # 재적합 밴드, 재적합 후보 수, (품질, IoU) 결합 가중
    "+ 종이 전체로 넓히기": 6,      # 테두리 띠, 덮음 비율, 성장 배율, 사진 비율 상한, 외곽 IoU, 경계 안팎 ΔE
}


def plots(rows, table, ablation):
    plt = setup_matplotlib()
    # 1) 조건 x 레벨 성공률
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(CONDITIONS) + 1)
    colors = ["#9aa5b1", "#3b82c4", "#1f4e79"]
    for i, level in enumerate((0, 1, 2)):
        vals = [r[f"L{level}_rate"] for r in table]
        b = ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=f"Level {level}", color=colors[i])
        ax.bar_label(b, labels=[f"{r[f'L{level}_success']}/{r['n']}" for r in table], fontsize=7, padding=2)
    ax.set_xticks(x, [CONDITIONS_EN.get(c, "total") for c in CONDITIONS] + ["total"])
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"Corner success (e <= {TAU}) by condition and level")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "levels_by_condition.png"))
    plt.close(fig)

    # 2) 꼭짓점 오차 분포 + 임계값 민감도
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for i, level in enumerate((0, 1)):
        es = [r["corner_error"] for r in rows if r["level"] == level]
        ids = [r["id"][-2:] for r in rows if r["level"] == level]
        vals = [0.6 if e is None else min(e, 0.6) for e in es]
        ax.scatter(np.arange(len(vals)) + (i - 0.5) * 0.25, vals, s=22, color=colors[i + 1 if i else 0],
                   label=f"Level {level}", zorder=3)
    ax.axhline(TAU, color="#c0392b", lw=1, ls="--")
    ax.text(0, TAU * 1.15, f"tau={TAU}", color="#c0392b", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ids)), ids, fontsize=7)
    ax.set_xlabel("image (none / undefined GT plotted at 0.6)")
    ax.set_ylabel("max corner error / diagonal")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    taus = np.linspace(0.005, 0.1, 40)
    for i, level in enumerate((0, 1)):
        es = [r["corner_error"] for r in rows if r["level"] == level]
        ax.plot(taus, [sum(e is not None and e <= t for e in es) for t in taus], color=colors[i * 2], label=f"Level {level}")
    ax.axvline(TAU, color="#c0392b", lw=1, ls="--")
    ax.set_xlabel("tau (success threshold)")
    ax.set_ylabel("# successes / 20")
    ax.set_title("threshold sensitivity", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "corner_error.png"))
    plt.close(fig)

    # 3) 규칙 누적: 성공 수 vs 누적 파라미터 수
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [a["step"] for a in ablation]
    succ = [a["success"] for a in ablation]
    cum = np.cumsum([NEW_PARAMS[n] for n in names])
    ax.plot(range(len(names)), succ, "o-", color="#1f4e79", label="successes (of 20)")
    for i, s in enumerate(succ):
        ax.annotate(str(s), (i, s), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(range(len(names)), cum, color="#d9e2ec", zorder=0, label="cumulative hand-set parameters")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xticks(range(len(names)), [f"R{i}" for i in range(len(names))])
    ax.set_ylabel("successes / 20")
    ax2.set_ylabel("cumulative hand-set parameters")
    ax.set_ylim(0, 20)
    ax.set_title("Adding rules: successes vs. number of hand-set parameters")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "ablation.png"))
    plt.close(fig)


def main():
    conds = load_conditions()
    gt = load_gt()
    gt_fixed = load_gt_fixed()
    rows = run_levels(conds, gt, gt_fixed)
    save_gallery()
    write_csv(os.path.join(RESULTS, "levels.csv"), rows)
    table = summarize(rows, conds)
    write_csv(os.path.join(RESULTS, "summary_by_condition.csv"), table)
    table_fixed = summarize(rows, conds, key="success_fixed_gt")
    ablation = run_ablation(conds, gt, gt_fixed)
    for a in ablation:
        a["new_params"] = NEW_PARAMS[a["step"]]
    write_csv(os.path.join(RESULTS, "ablation.csv"), ablation)
    plots(rows, table, ablation)
    summary = {"tau": TAU, "straight_thr": STRAIGHT_THR, "by_condition": table,
               "by_condition_fixed_gt": table_fixed, "ablation": ablation}
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
