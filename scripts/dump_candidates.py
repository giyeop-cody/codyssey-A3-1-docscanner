#!/usr/bin/env python3
"""모든 이미지의 사각형 후보를 한 파일에 덤프한다 (선택 규칙 최적화·자동 라벨용).

detect_quad 가 고른 것과, 고르지 않았지만 후보 목록에 있던 것을 함께 남긴다.
선택이 병목이라는 것을 이미 확인했으므로(후보 안에 정답이 있다), '후보 중 무엇을 고를까' 만
바꿔서 다시 잰다.

    python3 scripts/dump_candidates.py                 # 145장 (cv19 15 + DocUNet 130)
    python3 scripts/dump_candidates.py --out .tmp/cands.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.pipeline import detect_quad, paper_fill  # noqa: E402

REC = os.path.join(ROOT, "data", "images_recovered")


def load(p: str) -> np.ndarray:
    im = cv2.imread(p)
    h, w = im.shape[:2]
    k = 1000.0 / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, ".tmp", "cands_all.json"))
    a = ap.parse_args()

    rows = [r for r in __import__("csv").DictReader(
        open(os.path.join(ROOT, "results", "compare", "index.csv")))]
    seen, jobs = set(), []
    for r in rows:
        key = (r["dataset"], r["image"])
        if key in seen or r["dataset"] == "dewarp":
            continue
        seen.add(key)
        jobs.append((r["dataset"], r["image"]))
    print(f"{len(jobs)} images")

    out = {}
    t0 = time.time()
    for i, (ds, name) in enumerate(jobs):
        p = os.path.join(REC, f"{ds}_{name}.png")
        im = load(p)
        try:
            q, stage, sup, valid, reason, steps, cands = detect_quad(im)
        except Exception as e:  # noqa: BLE001
            out[f"{ds}:{name}"] = {"error": repr(e)}
            continue
        cs = []
        for c in cands:
            try:
                cs.append({"quad": np.round(np.asarray(c.quad, np.float64), 2).tolist(),
                           "method": c.method, "quality": round(float(c.quality), 4),
                           "combined": round(float(c.combined), 4),
                           "area": round(float(c.area_ratio), 4), "valid": bool(c.valid),
                           "fill": round(paper_fill(im, c.quad), 3)})
            except Exception:  # noqa: BLE001
                continue
        out[f"{ds}:{name}"] = {"pick": None if q is None else np.round(np.asarray(q, np.float64), 2).tolist(),
                               "stage": stage, "valid": bool(valid), "reason": reason,
                               "cands": cs}
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(f"-> {a.out}  {len(out)} images  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
