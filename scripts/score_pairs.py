"""채점식(40T+35S+25G)을 실제 정답 쌍으로 검증한다 (질문 22).

데이터: Google Drive `실제_사진과_스캔` 의 DocUNet(사진 130 ↔ 스캔 65) 과 Book100(200 ↔ 100).
받은 부분집합만 쓴다 (`data/pairs/<dataset>/{scan,photo}`).

조건(제출 종류) — 채점식이 '좋은 제출' 과 '나쁜 제출' 을 가려내는지 보기 위한 것이다.
  gt      제출 = 정답 (상한: 100 점이 나와야 한다)
  L4      현 파이프라인 최고 단계
  L1      현 파이프라인 기본 단계
  raw     아무 처리도 하지 않은 사진 (실패 기준선)
  badcrop L1 사각형을 15% 크게 벌려 잘못 자른 제출 (검출 오류를 흉내)

사용:
  PYTHONPATH=.venv python3 scripts/score_pairs.py --dataset docunet --conds L1,L4
"""
from __future__ import annotations

import argparse
import re
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

if os.environ.get("DOCSCAN_THREADS"):
    cv2.setNumThreads(int(os.environ["DOCSCAN_THREADS"]))   # 병렬 실행 때 스레드 억제 (2 코어에서 경합 방지)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan import pipeline, scoring                      # noqa: E402
from docscan.geometry import order_points, warp            # noqa: E402
from docscan.preprocess import resize_max                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".tmp", "score_cache")
INPUT_SIDE = 2000        # 파이프라인 입력 해상도 (모든 조건 공통)

# (스캔 파일, 사진 파일 목록)
DATASETS = {
    "docunet": ([(f"{i}.png", [f"{i}_1.jpg", f"{i}_2.jpg"]) for i in range(1, 9)]),
    "book100": ([(f"{i:02d}.png", [f"{i:02d}.jpg"]) for i in range(1, 4)]),
}
IMG_EXT = (".png", ".jpg", ".jpeg")


def _page_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def discover(dataset):
    """받아 둔 파일만으로 쌍을 만든다 (전체 테스트셋). 스캔 X.png <-> 사진 X_*.jpg|X.jpg."""
    d = os.path.join(ROOT, "data", "pairs", dataset)
    def names(sub):
        p = os.path.join(d, sub)
        if not os.path.isdir(p):
            return []
        return sorted((f for f in os.listdir(p) if f.lower().endswith(IMG_EXT)), key=_page_key)
    scans, photos = names("scan"), names("photo")
    out = []
    for sc in scans:
        page = sc.rsplit(".", 1)[0]
        ph = [f for f in photos
              if f.rsplit(".", 1)[0] == page or f.rsplit(".", 1)[0].startswith(page + "_")]
        if ph:
            out.append((sc, ph))
    return out
CONDS = ("gt", "L4", "L1", "raw", "badcrop")


def load_gt(dataset, scan):
    p = os.path.join(ROOT, "data", "pairs", dataset, "scan", scan)
    im = cv2.imread(p)
    if im is None:
        raise SystemExit(f"정답 이미지를 읽을 수 없다: {p}")
    return im


def load_photo(dataset, photo):
    p = os.path.join(ROOT, "data", "pairs", dataset, "photo", photo)
    im = cv2.imread(p)
    if im is None:
        raise SystemExit(f"사진을 읽을 수 없다: {p}")
    return resize_max(im, INPUT_SIDE)[0]


def make_submission(cond, photo, gt, cache_key):
    """조건에 맞는 제출 영상을 만든다 (있으면 캐시). 사각형·단계도 함께 저장한다."""
    out = os.path.join(CACHE, cond, cache_key + ".png")
    side = os.path.join(CACHE, cond, cache_key + ".json")
    if os.path.exists(out):
        im = cv2.imread(out)
        if im is not None:
            info = ""
            if os.path.exists(side):
                with open(side) as f:
                    d = json.load(f)
                info = d.get("stage", "")
                return im, info, d.get("quad")
            return im, "", None
    os.makedirs(os.path.dirname(out), exist_ok=True)
    info, quad = "", None
    if cond == "gt":
        sub = gt.copy()
    elif cond == "raw":
        sub = photo.copy()
    elif cond in ("L1", "L4"):
        res = pipeline.scan(photo, level=int(cond[1]))
        sub = res.clean if res.clean is not None else res.warped
        info = res.stage
        if not res.valid:
            info += "|" + res.reason
        quad = None if res.quad is None else np.asarray(res.quad).tolist()
    elif cond == "badcrop":
        res = pipeline.scan(photo, level=1)
        if res.quad is None:
            sub = photo.copy()
            info = "noquad"
        else:
            q = order_points(res.quad).astype(np.float64)
            c = q.mean(axis=0)
            q2 = c + (q - c) * 1.15          # 15% 크게 (잘못 자른 제출)
            sub, _ = warp(photo, q2, mode="auto")
            sub, _ = resize_max(sub, 2000)
            info = "expanded15|" + res.stage
            quad = q2.tolist()
    else:
        raise SystemExit(f"모르는 조건: {cond}")
    cv2.imwrite(out, sub)
    with open(side, "w") as f:
        json.dump({"stage": info, "quad": quad}, f)
    return sub, info, quad


def gt_ocr_cached(gt, key):
    p = os.path.join(CACHE, "gt_ocr", key + ".json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        return d["text"], d["n"]
    text, n = scoring.ocr_text(gt)
    with open(p, "w") as f:
        json.dump({"text": text, "n": n}, f, ensure_ascii=False)
    return text, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="docunet", choices=sorted(DATASETS))
    ap.add_argument("--all", action="store_true", help="받아 둔 전체 파일을 쓴다 (기본 예시 목록 대신)")
    ap.add_argument("--shard", default="", help="i/n: 쌍을 n 조각으로 나눠 i 번째만 돈다 (병렬 실행용)")
    ap.add_argument("--conds", default="gt,L4,L1,raw,badcrop")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--s-mode", default="gray", choices=("gray", "bin"))
    ap.add_argument("--g-mode", default="feat", choices=("feat", "corner"))
    args = ap.parse_args()
    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    labels = {}
    lp = os.path.join(ROOT, "data", "docunet_gt_corners_full.json")
    if args.g_mode == "corner":
        if not os.path.exists(lp):
            raise SystemExit("꼭짓점 정답이 없다: data/docunet_gt_corners_full.json")
        with open(lp) as f:
            labels = json.load(f)
    rows = []
    t0 = time.time()
    pairs = discover(args.dataset) if args.all else DATASETS[args.dataset]
    if not pairs:
        raise SystemExit(f"쌍이 없다: data/pairs/{args.dataset}/{{scan,photo}}")
    if args.limit:
        pairs = pairs[:args.limit]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        pairs = pairs[i::n]
    for scan, photos in pairs:
        gt = load_gt(args.dataset, scan)
        gto = gt_ocr_cached(scoring.normalize(gt), f"{args.dataset}_{scan}")
        for photo in photos:
            ph = load_photo(args.dataset, photo)
            key = f"{args.dataset}_{photo}"
            for cond in conds:
                t = time.time()
                sub, info, quad = make_submission(cond, ph, gt, f"{key}_{cond}")
                corner = None
                if args.g_mode == "corner":
                    lab = labels.get(photo.rsplit(".", 1)[0])
                    if not (lab and quad):
                        corner = (None, None)      # 자르지 않았거나 라벨이 없는 제출
                    if lab and quad:
                        ph_full = cv2.imread(os.path.join(ROOT, "data", "pairs", args.dataset,
                                                          "photo", photo))
                        H, W = ph_full.shape[:2]
                        q = np.asarray(quad, dtype=np.float64) * (max(H, W) / INPUT_SIDE)
                        g = np.asarray(lab["quad"], dtype=np.float64) * (max(H, W) / 1000.0)
                        corner = scoring.corner_g(q, g, (H, W))
                r = scoring.score_pair(gt, sub, gt_ocr=gto, s_mode=args.s_mode, corner=corner)
                rows.append(dict(dataset=args.dataset, scan=scan, photo=photo, cond=cond,
                                 score=None if r["score"] is None else round(r["score"], 2),
                                 T=None if r["T"] is None else round(r["T"], 4),
                                 S=None if r["S"] is None else round(r["S"], 4),
                                 G=None if r["G"] is None else round(r["G"], 4),
                                 d=None if r["d"] is None or np.isnan(r["d"]) else round(r["d"], 3),
                                 cer=None if r["cer"] is None else round(r["cer"], 4),
                                 inliers=r["inliers"], matches=r["matches"],
                                 coverage=None if r.get("coverage") is None else round(r["coverage"], 3),
                                 gt_chars=r.get("gt_chars", 0), sub_chars=r.get("sub_chars", 0),
                                 notes=r["notes"], stage=info,
                                 sec=round(time.time() - t, 1)))
                print(f"{photo:8s} {cond:8s} score={rows[-1]['score']} T={rows[-1]['T']} "
                      f"S={rows[-1]['S']} G={rows[-1]['G']} d={rows[-1]['d']} "
                      f"cer={rows[-1]['cer']} inl={r['inliers']} {r['notes']}", flush=True)
    tag = "" if (args.s_mode == "gray" and args.g_mode == "feat") else f"_{args.s_mode}_{args.g_mode}"
    out = args.out or os.path.join(ROOT, "results", "figures", f"scoring_{args.dataset}{tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 조건별 요약
    print("\n== 조건별 평균 ==")
    summary = {}
    for cond in conds:
        sub = [r for r in rows if r["cond"] == cond]
        s = scoring.score_table(sub)
        summary[cond] = {k: (None if v[0] is None else round(v[0], 4)) for k, v in s.items()}
        print(f"{cond:8s} n={len(sub):3d} score={summary[cond]['score']} "
              f"T={summary[cond]['T']} S={summary[cond]['S']} G={summary[cond]['G']} "
              f"d={summary[cond]['d']} cer={summary[cond]['cer']}")
    with open(out.replace(".csv", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n총 {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
