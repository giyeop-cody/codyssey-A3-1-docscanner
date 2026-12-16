"""안드로이드(Kotlin) 포팅 1단계 검증: Python 의 같은 설정 결과와 꼭짓점을 비교한다.

1단계 설정 = Level 1 검출 (외곽 유형 판정 'expand' 제외) + 원본 해상도 정밀화.
    python experiments/android_parity.py ref      # Python 기준값 -> results/android/python.jsonl
    (android) gradle :verify:run --args="../results/android/kotlin.jsonl ../results/android/kt ../data/images/cv19_01.png ..."
    python experiments/android_parity.py compare  # 비교표 -> results/android/parity.csv
OpenCV 버전이 다르면 GrabCut 결과가 달라진다 (5.1 과 4.9). PC 검증 라이브러리(openpnp)는 4.9 뿐이므로
포팅 자체의 검증은 opencv-python-headless==4.9.0.80 환경에서 만든 기준값으로 한다:
    <4.9 venv>/bin/python experiments/android_parity.py ref python49
    python experiments/android_parity.py compare python49
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from docscan.pipeline import ALL_RULES, WORK_SIDE, detect_quad  # noqa: E402
from docscan.geometry import order_points  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402
from docscan.refine import refine_quad_fullres  # noqa: E402

OUT = "results/android"
RULES = tuple(r for r in ALL_RULES if r != "expand")


def images():
    return sorted(glob.glob("data/images/cv19_*.png"))


def ref(name="python"):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for p in images():
            img = cv2.imread(p)
            t0 = time.time()
            small, s = resize_max(img, WORK_SIDE)
            q, stage, qual, valid, reason, _, _ = detect_quad(small, 1, rules=RULES)
            quad = None
            if q is not None:
                quad, _ = refine_quad_fullres(img, order_points(np.asarray(q) / s))
                quad = np.round(np.asarray(quad, float), 2).tolist()
            rec = dict(opencv=cv2.__version__, id=os.path.splitext(os.path.basename(p))[0], stage=stage, valid=bool(valid),
                       quality=round(float(qual), 4), quad=quad, ms=int(1000 * (time.time() - t0)))
            f.write(json.dumps(rec) + "\n")
            print(rec["id"], stage, rec["ms"], "ms")


def compare(name="python"):
    load = lambda fn: {r["id"]: r for r in map(json.loads, open(fn))}
    py, kt = load(f"{OUT}/{name}.jsonl"), load(f"{OUT}/kotlin.jsonl")
    rows = []
    for k in sorted(py):
        a, b = py[k], kt.get(k)
        img = cv2.imread(f"data/images/{k}.png")
        diag = float(np.hypot(*img.shape[:2]))
        if b is None or a["quad"] is None or b["quad"] is None:
            d = None
        else:
            d = float(np.max(np.linalg.norm(np.array(a["quad"]) - np.array(b["quad"]), axis=1)))
        rows.append(dict(id=k, py_stage=a["stage"], kt_stage=b["stage"] if b else "", max_corner_px=None if d is None else round(d, 2),
                         max_corner_pct=None if d is None else round(100 * d / diag, 3),
                         py_quality=a["quality"], kt_quality=b["quality"] if b else None,
                         py_ms=a["ms"], kt_ms=b["ms"] if b else None))
    with open(f"{OUT}/parity_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    ds = [r["max_corner_pct"] for r in rows if r["max_corner_pct"] is not None]
    print("same(<0.5% diag):", sum(d < 0.5 for d in ds), "/", len(rows), " median %:", np.median(ds))


def enhance_cmp(kt_dir):
    """후처리 비교: Kotlin 이 저장한 펴진 영상·종이 마스크를 Python enhance 에 같은 설정으로 넣는다.

    1단계 설정 = 칠해진 면·표 칸 보존 끔 (keep_fills=False), 진단·그림 모드 끔 (adaptive=False), 검은 섬 끔.
    (Kotlin 은 --parity 로 흐린 글씨 완화를 끈다: adaptive=False 와 같다.)
    """
    from docscan import enhance as E
    E.dark_islands = lambda bg, small: np.zeros(bg.shape[:2], np.uint8)
    rows = []
    for p in sorted(glob.glob(f"{kt_dir}/*_warped.png")):
        k = os.path.basename(p)[:-len("_warped.png")]
        w = cv2.imread(p)
        pm = f"{kt_dir}/{k}_paper.png"
        paper = (cv2.imread(pm, 0) > 127).astype(np.uint8) if os.path.exists(pm) else None
        clean, binary, info = E.enhance(w, paper_mask=paper, keep_fills=False, adaptive=False)
        kc, kb = cv2.imread(f"{kt_dir}/{k}_clean.png"), cv2.imread(f"{kt_dir}/{k}_scan.png", 0)
        same_size = kc.shape == clean.shape
        r = dict(id=k, size_py="x".join(map(str, clean.shape[:2])), size_kt="x".join(map(str, kc.shape[:2])))
        if same_size:
            r["binary_agree_pct"] = round(100 * float((kb == binary).mean()), 3)
            r["clean_mean_abs"] = round(float(np.abs(kc.astype(int) - clean.astype(int)).mean()), 3)
            r["clean_p99_abs"] = int(np.percentile(np.abs(kc.astype(int) - clean.astype(int)), 99))
        rows.append(r)
        print(r)
    with open(f"{OUT}/parity_enhance.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "size_py", "size_kt", "binary_agree_pct", "clean_mean_abs", "clean_p99_abs"])
        wr.writeheader()
        wr.writerows(rows)
    ag = [r["binary_agree_pct"] for r in rows if "binary_agree_pct" in r]
    print("same size:", len(ag), "/", len(rows), " binary agree min/median %:", min(ag), np.median(ag))


if __name__ == "__main__":
    {"ref": ref, "compare": compare, "enhance": enhance_cmp}[sys.argv[1]](*sys.argv[2:])
