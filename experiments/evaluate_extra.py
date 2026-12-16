"""추가 이미지 평가 (보고서 11절). 먼저 python scripts/fetch_extra.py --docunet 로 이미지를 받는다.

A) 원근 예제 (data/extra/persp, 정답 26장): 규칙과 숫자를 하나도 바꾸지 않은 채 Level 0/1 을 돌린다.
   표준 20장으로 만든 파이프라인이 처음 보는 이미지에서 얼마나 통하는지 보는 '검증셋' 역할.
B) 곡률 예제 (page_dewarp 예제, 논문 레포 예제 15장 + DocUNet 벤치마크 원본 사진 130장):
   Level 1 로 펴고 Level 2 dewarp 를 적용해 텍스트 라인 처짐(bow)을 잰다.
   논문 레포에 함께 있는 학습 기반 결과물(DewarpNet, DocTr, DocScanner)도 같은 지표로 잰다.
출력: results/extra_persp.csv, results/extra_dewarp.csv, results/extra_summary.json,
      results/figures/extra_gallery_persp.jpg, results/figures/extra_dewarp_examples.jpg, results/figures/extra_dewarp_bow.png
"""
from __future__ import annotations

import csv
import glob
import json
import os
import time

import cv2
import numpy as np

from common import DATA, FIGURES, RESULTS, setup_matplotlib
from docscan.dewarp import dewarp_surface, straightness
from docscan.metrics import TAU, corner_error
from docscan.pipeline import detect_quad, scan
from docscan.preprocess import resize_max, scan_binarize

EXTRA = os.path.join(DATA, "extra")


def find(set_name, key):
    fs = glob.glob(os.path.join(EXTRA, set_name, key + ".*"))
    return fs[0] if fs else None


def r(x, n=3):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------- A) 원근
def persp():
    gt = json.load(open(os.path.join(DATA, "extra_gt_corners.json"), encoding="utf-8"))
    fix_path = os.path.join(DATA, "extra_gt_corrections.json")  # (6차) 확대 검수로 찾은 라벨 오류 교정
    fix = json.load(open(fix_path, encoding="utf-8")) if os.path.exists(fix_path) else {}
    rows, tiles = [], []
    for key in sorted(k for k in gt if not k.startswith("_")):
        if gt[key] is None:
            continue
        img = cv2.imread(find("persp", key))
        small, s = resize_max(img, 1000)
        g = np.array(gt[key]) * s
        row = {"id": key, "source": gt["_source"].get(key, "")}
        for level in (0, 1):
            t = time.perf_counter()
            if level == 0:
                q, stage, qual, valid, reason, _, _ = detect_quad(small, level)
            else:  # Level 1 은 파이프라인 그대로 (원본 해상도 변 정밀화, 종이 전체로 넓히기 포함)
                rs = scan(img, level=1)
                q, stage = (None if rs.quad is None else rs.quad * s), rs.stage
            dt = time.perf_counter() - t
            e = None if q is None else corner_error(q, g, small.shape)[0]
            row[f"L{level}_err"] = r(e)
            row[f"L{level}_ok"] = e is not None and e <= TAU
            row[f"L{level}_stage"] = stage
            row[f"L{level}_sec"] = round(dt, 2)
            if level == 1:
                q1, e1, stage1 = q, e, stage
                gf = np.array(fix[key]["corners"]) * s if key in fix else g
                ef = None if q is None else corner_error(q, gf, small.shape)[0]
                row["L1_err_fixed_gt"] = r(ef)
                row["L1_ok_fixed_gt"] = ef is not None and ef <= TAU
        rows.append(row)
        print(row)
        v = small.copy()
        cv2.polylines(v, [np.int32(g)], True, (0, 220, 0), 4, cv2.LINE_AA)
        if q1 is not None:
            cv2.polylines(v, [np.int32(q1)], True, (0, 0, 255), 2, cv2.LINE_AA)
        v, _ = resize_max(v, 300)
        c = np.full((330, 300, 3), 255, np.uint8)
        c[:v.shape[0], :v.shape[1]] = v
        ok = e1 is not None and e1 <= TAU
        txt = f"{key[3:]} {'OK' if ok else 'FAIL'} e={'-' if e1 is None else f'{e1:.3f}'}"
        cv2.putText(c, txt, (4, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0) if ok else (0, 0, 220), 1, cv2.LINE_AA)
        tiles.append(c)
    with open(os.path.join(RESULTS, "extra_persp.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    while len(tiles) % 7:
        tiles.append(np.full((330, 300, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)])
    cv2.imwrite(os.path.join(FIGURES, "extra_gallery_persp.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    n = len(rows)
    return {"n": n, "L0_success": sum(x["L0_ok"] for x in rows), "L1_success": sum(x["L1_ok"] for x in rows),
            "L1_fail": [x["id"] for x in rows if not x["L1_ok"]],
            "L1_success_fixed_gt": sum(x["L1_ok_fixed_gt"] for x in rows)}


# ---------------------------------------------------------------- B) 곡률
def bow_of(img):
    s = straightness(scan_binarize(img))
    return s["bow"], s["n_lines"]


def dewarp_set():
    items = [(os.path.splitext(os.path.basename(f))[0], f, "repo") for f in sorted(glob.glob(os.path.join(EXTRA, "dewarp", "*")))]
    items += [("docunet_" + os.path.splitext(os.path.basename(f))[0], f, "docunet")
              for f in sorted(glob.glob(os.path.join(EXTRA, "docunet", "*")))]
    rows, examples = [], {}
    for key, path, src in items:
        img = cv2.imread(path)
        t = time.perf_counter()
        res = scan(img, level=3)
        dt = time.perf_counter() - t
        row = {"id": key, "source": src, "stage": res.stage, "found": res.quad is not None, "sec": round(dt, 2)}
        if res.quad is not None:
            l1 = scan(img, level=1)
            b0, n0 = bow_of(l1.warped)
            fixed, info = dewarp_surface(l1.warped)  # 임계값과 상관없이 강제로 적용해 본 결과
            b1, n1 = bow_of(fixed) if info.get("applied") else (None, None)
            row.update({"n_lines": n0, "bow_L1": r(b0, 2), "bow_forced_dewarp": r(b1, 2),
                        "L2_triggered": bool(res.dewarp_info.get("applied")),
                        "L2_accepted": bool(res.dewarp_info.get("accepted")),
                        "L2_cv_gain": res.dewarp_info.get("cv_gain"),   # (10차) 보지 않은 라인의 곧기 이득
                        "L2_cv_ok": res.dewarp_info.get("cv_ok"),
                        "boundary": ("accepted" if res.boundary_info.get("accepted") else
                                     "rejected" if res.boundary_info.get("applied") else "skipped"),
                        "bow_L2": r(res.straight_after.get("bow"), 2)})
            if src == "repo":
                examples[key] = (img, l1.warped, fixed if info.get("applied") else None, res.quad)
        ref = find("ref", key.replace("ex_", "ref_"))
        if ref:
            rb, rn = bow_of(cv2.imread(ref))
            row["bow_learned_ref"] = r(rb, 2)
            row["ref_lines"] = rn
        rows.append(row)
        print(row)
    keys = ["id", "source", "stage", "found", "sec", "n_lines", "bow_L1", "bow_forced_dewarp", "L2_triggered",
            "L2_accepted", "L2_cv_gain", "L2_cv_ok", "boundary", "bow_L2", "bow_learned_ref", "ref_lines", "measured_with"]
    for x in rows:
        x["measured_with"] = "current"
    # DocUNet 원본이 없으면 (서버 인증서 만료 등으로 받지 못함) 이전 측정 행을 지우지 않고 남긴다.
    old_csv = os.path.join(RESULTS, "extra_dewarp.csv")
    if not any(src == "docunet" for _, _, src in items) and os.path.exists(old_csv):
        for x in csv.DictReader(open(old_csv, encoding="utf-8")):
            if x["source"] == "docunet":
                x["measured_with"] = x.get("measured_with") or "previous_code"
                rows.append(x)
    with open(os.path.join(RESULTS, "extra_dewarp.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for x in rows:
            w.writerow({k: x.get(k, "") for k in keys})
    figure_examples(examples)


def figure_examples(examples):
    rows = []
    for key in sorted(examples):
        img, l1, fixed, quad = examples[key]
        ref = find("ref", key.replace("ex_", "ref_"))
        vis = img.copy()
        cv2.polylines(vis, [np.int32(quad)], True, (0, 0, 255), max(3, img.shape[0] // 300), cv2.LINE_AA)
        panels = [(vis, f"{key} input + L1 quad"), (l1, "L1 (homography)"),
                  (fixed, "L2 dewarp (forced)"), (cv2.imread(ref) if ref else None, "learned (paper repo)")]
        H = 300
        tiles = []
        for im, title in panels:
            if im is None:
                t = np.full((H, 220, 3), 235, np.uint8)
                cv2.putText(t, "n/a", (90, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
            else:
                t = cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H))
                b, n = bow_of(im) if title != f"{key} input + L1 quad" else (None, None)
                if b is not None:
                    title += f"  bow {b:.1f}"
            cv2.rectangle(t, (0, 0), (t.shape[1], 20), (0, 0, 0), -1)
            cv2.putText(t, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.hstack([t, np.full((H, 6, 3), 255, np.uint8)]))
        row = np.hstack(tiles)
        rows.append(row)
    W = max(x.shape[1] for x in rows)
    rows = [cv2.copyMakeBorder(x, 0, 6, 0, W - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in rows]
    cv2.imwrite(os.path.join(FIGURES, "extra_dewarp_examples.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])


def figure_bow():
    """CSV + 눈 판정으로 그린다: (왼) 페이지 전체를 잡은 경우의 처짐 전후, (오) DocUNet 130장 분류."""
    def num(v):
        return None if v in ("", "None", "False") else float(v)

    judge = {x["id"]: x["whole_page"] == "1" for x in
             csv.DictReader(open(os.path.join(DATA, "extra_dewarp_judgement.csv"), encoding="utf-8"))}
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "extra_dewarp.csv"), encoding="utf-8")))
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for src, color, label in (("docunet", "#4C72B0", "DocUNet 원본 사진"), ("repo", "#DD8452", "예제 레포")):
        rs = [x for x in rows if x["source"] == src and judge.get(x["id"])
              and num(x["bow_L1"]) is not None and num(x["bow_forced_dewarp"]) is not None]
        axes[0].scatter([num(x["bow_L1"]) for x in rs], [num(x["bow_forced_dewarp"]) for x in rs],
                        s=16, c=color, label=f"{label} ({len(rs)})", alpha=0.75)
    lim = 12
    axes[0].plot([0, lim], [0, lim], "k--", lw=0.8)
    axes[0].axvline(2.0, color="gray", lw=0.6)
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_xlabel("Level 1 (호모그래피만) 처짐")
    axes[0].set_ylabel("dewarp 적용 후 처짐")
    axes[0].set_title("페이지 전체를 잡은 경우만. 대각선 아래 = 줄어듦", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    ds = [x for x in rows if x["source"] == "docunet"]
    whole = [x for x in ds if judge.get(x["id"])]
    cats = {"일부·엉뚱한\n영역을 잡음": len(ds) - len(whole),
            "전체 잡음\n이미 곧음 (≤2)": sum(num(x["bow_L1"]) is not None and num(x["bow_L1"]) <= 2 for x in whole),
            "전체 잡음\nL2 채택": sum(x["L2_accepted"] == "True" for x in whole),
            "전체 잡음\nL2 기각": sum(num(x["bow_L1"]) is not None and num(x["bow_L1"]) > 2
                                     and x["L2_accepted"] != "True" for x in whole)}
    axes[1].bar(list(cats.keys()), list(cats.values()), color=["#C44E52", "#4C72B0", "#55A868", "#8C8C8C"])
    for i, v in enumerate(cats.values()):
        axes[1].text(i, v + 1, str(v), ha="center", fontsize=9)
    axes[1].set_title(f"DocUNet {len(ds)}장: Level 1 검출을 눈으로 판정", fontsize=10)
    axes[1].tick_params(axis="x", labelsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "extra_dewarp_bow.png"))
    plt.close(fig)


def summary_from_csv():
    """CSV + 눈 판정(data/extra_dewarp_judgement.csv)으로 요약을 다시 계산한다 (재실행 없이)."""
    def num(v):
        return None if v in ("", "None", "False") else float(v)

    pr = list(csv.DictReader(open(os.path.join(RESULTS, "extra_persp.csv"), encoding="utf-8")))
    persp_s = {"n": len(pr), "L0_success": sum(x["L0_ok"] == "True" for x in pr),
               "L1_success": sum(x["L1_ok"] == "True" for x in pr),
               "L1_fail": [x["id"] for x in pr if x["L1_ok"] != "True"],
               "L1_success_fixed_gt": sum(x.get("L1_ok_fixed_gt") == "True" for x in pr)}
    judge = {x["id"]: x["whole_page"] == "1" for x in
             csv.DictReader(open(os.path.join(DATA, "extra_dewarp_judgement.csv"), encoding="utf-8"))}
    dr = list(csv.DictReader(open(os.path.join(RESULTS, "extra_dewarp.csv"), encoding="utf-8")))
    out = {}
    for src in ("repo", "docunet"):
        rs = [x for x in dr if x["source"] == src]
        whole = [x for x in rs if judge.get(x["id"])]
        meas = [x for x in whole if num(x["bow_L1"]) is not None]
        forced = [x for x in meas if num(x["bow_forced_dewarp"]) is not None]
        med = lambda xs: r(np.median(xs), 2) if xs else None  # noqa: E731
        out[src] = {
            "n": len(rs), "quad_returned": sum(x["found"] == "True" for x in rs),
            "whole_page_by_eye": len(whole),
            "whole_page_measurable": len(meas),
            "median_bow_L1": med([num(x["bow_L1"]) for x in meas]),
            "bow_L1_over_2": sum(num(x["bow_L1"]) > 2 for x in meas),
            "L2_accepted": sum(x["L2_accepted"] == "True" for x in whole),
            "median_bow_L2": med([num(x["bow_L2"]) for x in meas if num(x["bow_L2"]) is not None]),
            "forced_applied": len(forced),
            "forced_improved": sum(num(x["bow_forced_dewarp"]) < num(x["bow_L1"]) for x in forced),
            "median_bow_forced": med([num(x["bow_forced_dewarp"]) for x in forced]),
            "learned_ref_median_bow": med([num(x["bow_learned_ref"]) for x in rs if num(x.get("bow_learned_ref") or "") is not None]),
        }
    return {"persp": persp_s, "dewarp": out}


if __name__ == "__main__":
    import sys

    if "--summary-only" not in sys.argv:
        persp()
        dewarp_set()
    figure_bow()
    summary = summary_from_csv()
    with open(os.path.join(RESULTS, "extra_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
