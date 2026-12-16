"""열화 유형 자동 진단(docscan/diagnose.py) 평가.

1) 합성: 깨끗한 페이지 + 열화 하나씩(enhance_eval.py 와 같은 생성기) → 정답 유형이 정확히 하나.
   진단에 따른 규칙 조절(adaptive) 을 켜고 끈 이진 F1 도 함께 잰다.
2) 실제 20장: data/conditions.csv 의 조명(lighting)·특이사항(extra) 설명에서 유형 정답을 뽑는다.
   그림자 ← lighting 에 '그림자', 구김 ← extra 에 '구겨짐',
   물체 ← extra 에 '가림'·'클립'·'집게'·'옆면'·'다중' 또는 background 에 '펜'·'키보드'·'문구류'·'지갑'·'필통'.

출력: results/enhance_types.csv (영상별 점수·진단·정답), results/enhance_types_summary.csv (유형별 정밀도·재현율)
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import enhance_eval as EV  # noqa: E402
from docscan.enhance import enhance  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

TYPES = ["shadow", "crease", "noise", "blur", "object", "background", "fills"]


def synthetic():
    rows = []
    for seed in (0, 1, 2):
        img, ink, _ = EV.clean_page(seed)
        for name in ["clean"] + list(EV.DEGS):
            rng = np.random.default_rng(100 + seed)
            d, extra = (img, None) if name == "clean" else EV.DEGS[name](img, rng)
            paper = extra if name == "border" else None
            truth = {"clean": set(), "border": {"background"}}.get(name, {name})
            truth.add("fills")   # 합성 페이지에는 회색 블록이 있다
            f1 = {}
            for ad in (False, True):
                c, b, info = enhance(d, paper_mask=paper, crop=False, adaptive=ad)
                f1[ad] = EV.metrics(b, cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), ink, None, paper)["f1"]
            rows.append(dict(source="synthetic", id=f"s{seed}_{name}", truth=truth, pred=set(info.types),
                             scores=info.scores, f1_fixed=round(f1[False], 3), f1_adaptive=round(f1[True], 3)))
    return rows


FIG_IDS = ("cv19_17", "cv19_19", "cv19_14", "cv19_18", "cv19_10", "cv19_13")


def real():
    rows, tiles = [], []
    with open(os.path.join(ROOT, "data", "conditions.csv"), encoding="utf-8") as fh:
        for c in csv.DictReader(fh):
            img = cv2.imread(os.path.join(ROOT, "data", "images", c["id"] + ".png"))
            res = scan(img, 2)
            if res.warped is None:
                continue
            info = res.enhance_info
            truth = set()
            if "그림자" in c["lighting"]:
                truth.add("shadow")
            if "구겨짐" in c["extra"]:
                truth.add("crease")
            # 물체: 진단은 '화면 테두리에 닿은 문서 아닌 물체'를 찾는다. 종이 위 가림(손, 클립, 집게)과
            # 배경 설명에 적힌 소품(펜, 키보드, 문구류, 지갑), 명함 옆면, 다중 문서 콜라주가 정답이다.
            if (any(k in c["extra"] for k in ("가림", "클립", "집게", "옆면", "다중"))
                    or any(k in c["background"] for k in ("펜", "키보드", "문구류", "지갑", "필통"))):
                truth.add("object")
            rows.append(dict(source="real", id=c["id"], truth=truth, pred=set(info.types), scores=info.scores,
                             f1_fixed="", f1_adaptive=""))
            print(c["id"], sorted(info.types), sorted(truth), flush=True)
            if c["id"] in FIG_IDS:
                tiles.append(_tile(c["id"], res.warped, res.clean, info.types))
    if tiles:
        W, Hm = max(t.shape[1] for t in tiles), max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, Hm - t.shape[0] + 8, 0, W - t.shape[1] + 8, cv2.BORDER_CONSTANT,
                                    value=(255, 255, 255)) for t in tiles]
        rows_ = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
        cv2.imwrite(os.path.join(ROOT, "results", "figures", "enhance_types.jpg"), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows


def _tile(name, warped, clean, types, H=420, W=860):
    parts = [cv2.resize(p, (int(p.shape[1] * H / p.shape[0]), H), interpolation=cv2.INTER_AREA) for p in (warped, clean)]
    body = np.hstack([parts[0], np.full((H, 6, 3), 255, np.uint8), parts[1]])
    if body.shape[1] > W:
        body = cv2.resize(body, (W, int(body.shape[0] * W / body.shape[1])), interpolation=cv2.INTER_AREA)
    lab = np.full((28, body.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, f"{name[-2:]}: warped | clean   types = {', '.join(types) or '-'}", (4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return np.vstack([lab, body])


def summarize(rows):
    out = []
    for src, types in (("synthetic", ["shadow", "crease", "noise", "blur", "background"]),
                       ("real", ["shadow", "crease", "object"])):
        rs = [r for r in rows if r["source"] == src]
        for t in types:
            tp = sum(t in r["pred"] and t in r["truth"] for r in rs)
            fp = sum(t in r["pred"] and t not in r["truth"] for r in rs)
            fn = sum(t not in r["pred"] and t in r["truth"] for r in rs)
            out.append(dict(source=src, type=t, n=len(rs), positives=tp + fn, tp=tp, fp=fp, fn=fn,
                            precision=round(tp / max(tp + fp, 1), 2), recall=round(tp / max(tp + fn, 1), 2)))
    return out


def main():
    rows = synthetic() + real()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "enhance_types.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "id", "pred", "truth"] + [f"score_{t}" for t in TYPES] + ["f1_fixed", "f1_adaptive"])
        for r in rows:
            w.writerow([r["source"], r["id"], ";".join(sorted(r["pred"])), ";".join(sorted(r["truth"]))]
                       + [round(r["scores"].get(t, 0), 4) for t in TYPES] + [r["f1_fixed"], r["f1_adaptive"]])
    summ = summarize(rows)
    with open(os.path.join(ROOT, "results", "enhance_types_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print(s)
    syn = [r for r in rows if r["source"] == "synthetic"]
    for name in ["clean"] + list(EV.DEGS):
        rs = [r for r in syn if r["id"].endswith("_" + name)]
        print(name, "F1 fixed", round(np.mean([r["f1_fixed"] for r in rs]), 3),
              "adaptive", round(np.mean([r["f1_adaptive"] for r in rs]), 3))


if __name__ == "__main__":
    main()
