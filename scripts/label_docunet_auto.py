#!/usr/bin/env python3
"""DocUNet 130장의 윤곽 정답(네 꼭짓점)을 만든다.

사람이 130장의 네 꼭짓점을 하나씩 찍는 대신, 이미 덤프해 둔 후보(.tmp/cands_all.json) 에서
'종이 색으로 믿을 수 있는 후보'(`_select_key`) 를 고르고, 그 결과를 **눈으로 검수** 한다.
   1) 이 스크립트가 후보 중 하나를 고르고 신뢰도(fill·점수·2위와의 격차)를 함께 기록한다.
   2) 검수용 시트(한 장에 20장, 사각형을 그려 넣음)를 그린다.
   3) 검수에서 틀린 것은 data/docunet_gt_fix.json 에 적으면 다음 실행에서 덮어쓴다.

    python3 scripts/label_docunet_auto.py             # 라벨 + 시트
    python3 scripts/label_docunet_auto.py --sheets    # 시트만 다시 그리기
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.detect import MIN_AREA, gate_for_area  # noqa: E402
from docscan.geometry import order_points  # noqa: E402
from docscan.pipeline import PAPER_MIN_FILL, SELECT_FILL, _select_key  # noqa: E402

REC = os.path.join(ROOT, "data", "images_recovered")
DUMP = os.path.join(ROOT, ".tmp", "cands_all.json")
GT = os.path.join(ROOT, "data", "docunet_gt_corners_full.json")
FIX = os.path.join(ROOT, "data", "docunet_gt_fix.json")
SHEET = os.path.join(ROOT, "results", "figures", "docunet_label")


def pick_for(cands: list[dict]) -> dict | None:
    """후보 중 하나를 고른다. 신뢰도도 함께."""
    # 종이 색이 거의 없는 사각형(가방·풀밭·표 셀)은 애초에 후보로 보지 않는다.
    good = [c for c in cands if c["valid"] and c.get("fill", 1.0) >= PAPER_MIN_FILL]
    if not good:
        return None
    for c in good:
        c.setdefault("fill", 0.0)
    passing = [c for c in good if c["combined"] >= gate_for_area(c["area"])]
    if passing:
        ranked = sorted(passing, key=lambda c: c["combined"], reverse=True)
        pick, how = ranked[0], "gate"
    else:
        pool = [c for c in good if c["area"] >= MIN_AREA] or good
        ranked = sorted(pool, key=_select_key_proxy, reverse=True)
        pick, how = ranked[0], "fill"
    others = [c for c in ranked[1:] if c is not pick]
    margin = (_key(pick) - max((_key(c) for c in others), default=0.0))
    return {"quad": pick["quad"], "method": pick["method"], "how": how,
            "fill": round(pick["fill"], 3), "quality": pick["quality"],
            "area": pick["area"], "margin": round(margin, 3)}


def _key(c: dict) -> float:
    return c["quality"] * (1.0 if c["fill"] >= SELECT_FILL else 0.5)


def _select_key_proxy(c: dict) -> float:
    return _key(c)


def sheet(items: list[tuple[str, dict, np.ndarray]], path: str, cols: int = 5, cell: int = 300):
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for i, (name, info, im) in enumerate(items):
        r, c = divmod(i, cols)
        k = cell / max(im.shape[:2])
        t = cv2.resize(im, (max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k))))
        q = np.round(np.asarray(info["quad"], np.float64) * [t.shape[1] / im.shape[1],
                                                             t.shape[0] / im.shape[0]]).astype(np.int32)
        cv2.polylines(t, [q], True, (0, 0, 255), 2)
        lab = f"{name} {info['fill']:.2f}"
        cv2.rectangle(t, (0, 0), (t.shape[1] - 1, 18), (255, 255, 255), -1)
        cv2.putText(t, lab, (3, 13), 0, 0.42, (0, 0, 0), 1)
        y, x = r * cell, c * cell
        h, w = t.shape[:2]
        canvas[y:y + h, x:x + w] = t
    cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", action="store_true")
    a = ap.parse_args()

    dump = json.load(open(DUMP))
    fix = json.load(open(FIX)) if os.path.exists(FIX) else {}
    jobs = {k: v for k, v in dump.items() if k.startswith("docunet:")}
    print(f"{len(jobs)} docunet images")

    if not a.sheets:
        out = {}
        for key, v in jobs.items():
            name = key.split(":")[1]
            if "error" in v:
                continue
            p = pick_for(v["cands"])
            if p is None:
                continue
            if name in fix:
                if fix[name] is None:      # 검수에서 틀렸다고 적힌 것은 정답에서 뺀다
                    continue
                p["quad"] = fix[name]
                p["how"] = "manual"
            out[name] = p
        # 예전에 정밀하게 만든 라벨(label_gt_docunet.py·수동) 은 자동 결과보다 우선한다.
        old = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners.json")))
        for k, v in old.items():
            if str(k).startswith("_") or v is None:
                continue
            out[k] = {"quad": v, "method": "label_gt_docunet.py", "how": "manual",
                      "fill": out.get(k, {}).get("fill", 1.0), "quality": 1.0, "area": 0.0,
                      "margin": 1.0}
        json.dump(out, open(GT, "w"), ensure_ascii=False, indent=1)
        n_fill = sum(1 for v in out.values() if v.get("how") == "fill")
        n_man = sum(1 for v in out.values() if v.get("how") == "manual")
        print(f"-> {GT}  {len(out)} labels (자동 fill {n_fill}, 수동 {n_man})")

    # 검수 시트
    items = []
    for name, info in sorted(json.load(open(GT)).items()):
        if str(name).startswith("_"):
            continue
        im = cv2.imread(os.path.join(REC, f"docunet_{name}.png"))
        if im is None:
            continue
        items.append((name, info, im))
    os.makedirs(SHEET, exist_ok=True)
    for i in range(0, len(items), 20):
        sheet(items[i:i + 20], os.path.join(SHEET, f"sheet_{i // 20:02d}.jpg"))
    print(f"-> {SHEET}  {(len(items) + 19) // 20} sheets")


if __name__ == "__main__":
    main()
