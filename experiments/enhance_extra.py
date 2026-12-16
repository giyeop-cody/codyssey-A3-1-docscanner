"""(9차) 외부 데이터셋에 후처리(enhance) 적용: DocUNet 130장 + page_dewarp 15장.

정답 이진 영상이 없으므로 '어떤 규칙이 몇 번 발동했나' 와 '검출 성공 여부별' 로 나눠 본다.
- 검출 성공 여부: data/docunet_judgement.csv 의 v6_whole_page (6차 육안 판정, 1 = 페이지 전체를 잡음)
- 규칙 발동: EnhanceInfo.notes / types / graphic, dark_islands 가 살린 면적 (계측용으로 감싼다)

출력: results/enhance_extra.csv (영상별), results/enhance_extra_summary.csv (묶음별),
      results/figures/enhance_extra_dewarp.jpg, results/figures/enhance_extra_docunet_rules.jpg (규칙이 발동한 예)
데이터(data/extra) 는 라이선스 때문에 저장소에 올리지 않는다: 먼저 받아 둬야 한다.
"""
from __future__ import annotations

import csv
import glob
import os
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import docscan.enhance as E  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "results", "figures")
EXTRA = os.path.join(ROOT, "data", "extra")

_island = {"frac": 0.0}
_orig_islands = E.dark_islands


def _spy_islands(bg, small):
    out = _orig_islands(bg, small)
    _island["frac"] = max(_island["frac"], float((out > 0).mean()))
    return out


E.dark_islands = _spy_islands


def judgement() -> dict:
    p = os.path.join(ROOT, "data", "docunet_judgement.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fp:
        return {r["image"]: int(r["v6_whole_page"]) for r in csv.DictReader(fp)}


def tile(img, clean, label, H=260, W=560):
    parts = [cv2.resize(x, (max(1, int(x.shape[1] * H / x.shape[0])), H), interpolation=cv2.INTER_AREA)
             for x in (img, clean)]
    t = np.hstack([parts[0], np.full((H, 4, 3), 128, np.uint8), parts[1]])
    if t.shape[1] > W:
        t = cv2.resize(t, (W, int(t.shape[0] * W / t.shape[1])), interpolation=cv2.INTER_AREA)
    t = cv2.copyMakeBorder(t, 22, 4, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, label, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    return t


def sheet(tiles, path, cols=3):
    if not tiles:
        return
    Hm = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, Hm - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    blank = np.full_like(tiles[0], 255)
    rows = [np.hstack(tiles[i:i + cols] + [blank] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    judge = judgement()
    files = [("dewarp", f) for f in sorted(glob.glob(os.path.join(EXTRA, "dewarp", "*")))]
    files += [("docunet", f) for f in sorted(glob.glob(os.path.join(EXTRA, "docunet", "*")))]
    if not files:
        sys.exit("data/extra/{dewarp,docunet} 가 없다")
    rows, tiles_dw, tiles_rule = [], [], []
    for ds, f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        if img is None:
            continue
        _island["frac"] = 0.0
        res = scan(img, 2)
        inf = res.enhance_info
        notes = inf.notes if inf else []
        r = dict(dataset=ds, image=stem, stage=res.stage,
                 whole_page=judge.get(stem, "") if ds == "docunet" else "",
                 types="|".join(inf.types) if inf else "",
                 graphic=round(inf.graphic, 3) if inf else "",
                 graphic_mode=int(any(n.startswith("graphic") for n in notes)),
                 faint_text=int(any(n.startswith("faint text") for n in notes)),
                 paper_ignored=int(any(n.startswith("paper mask") for n in notes)),
                 island_frac=round(_island["frac"], 4),
                 crease_frac=round(inf.crease_frac, 4) if inf else "",
                 objects_frac=round(inf.objects_frac, 4) if inf else "",
                 fill_frac=round(inf.fill_frac, 4) if inf else "",
                 cells=inf.cells if inf else 0,
                 border_frac=round(inf.border_frac, 4) if inf else "",
                 notes=" / ".join(notes))
        rows.append(r)
        print(ds, stem, r["stage"], r["types"], r["notes"], flush=True)
        if res.clean is None or res.warped is None:
            continue
        rules = [k for k in ("graphic_mode", "faint_text", "paper_ignored") if r[k]]
        if r["island_frac"] > 0:
            rules.append("island")
        label = f"{stem} {','.join(inf.types)} {'+'.join(rules)}"
        if ds == "dewarp":
            tiles_dw.append(tile(res.warped, res.clean, label))
        elif rules and r["whole_page"] == 1 and len(tiles_rule) < 18:
            tiles_rule.append(tile(res.warped, res.clean, label))

    keys = list(rows[0].keys())
    with open(os.path.join(RESULTS, "enhance_extra.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, keys)
        w.writeheader()
        w.writerows(rows)

    groups = {"dewarp": [r for r in rows if r["dataset"] == "dewarp"],
              "docunet": [r for r in rows if r["dataset"] == "docunet"],
              "docunet_whole_page": [r for r in rows if r["dataset"] == "docunet" and r["whole_page"] == 1],
              "docunet_detect_fail": [r for r in rows if r["dataset"] == "docunet" and r["whole_page"] == 0]}
    summ = []
    for g, rs in groups.items():
        if not rs:
            continue
        tc = Counter(t for r in rs for t in r["types"].split("|") if t)
        s = dict(group=g, n=len(rs),
                 graphic_mode=sum(r["graphic_mode"] for r in rs),
                 faint_text=sum(r["faint_text"] for r in rs),
                 paper_ignored=sum(r["paper_ignored"] for r in rs),
                 island=sum(1 for r in rs if r["island_frac"] > 0),
                 cells_images=sum(1 for r in rs if r["cells"]),
                 objects_images=sum(1 for r in rs if (r["objects_frac"] or 0) > 0),
                 median_crease=round(float(np.median([r["crease_frac"] or 0 for r in rs])), 4))
        s.update({f"type_{t}": tc.get(t, 0) for t in ("shadow", "crease", "noise", "blur", "object",
                                                       "background", "fills")})
        summ.append(s)
        print(s)
    with open(os.path.join(RESULTS, "enhance_extra_summary.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    sheet(tiles_dw, os.path.join(FIGURES, "enhance_extra_dewarp.jpg"))
    sheet(tiles_rule, os.path.join(FIGURES, "enhance_extra_docunet_rules.jpg"))


if __name__ == "__main__":
    main()
