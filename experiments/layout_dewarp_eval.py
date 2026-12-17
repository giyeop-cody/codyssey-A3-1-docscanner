"""(26차) 레이아웃을 펴기에 쓰면 나아지는가: 정답(평평한 페이지)을 아는 합성 휜 페이지로 잰다.

평평한 페이지 (1000x1400): 두 단 글 (오른쪽 단은 줄 높이가 반 줄 어긋날 수 있다), 선 그래프(축 + 곡선 2~3개),
표(가로선·세로선 + 칸 글자). 이를 scripts/make_synth_bookwarp.py 의 휨(curl) + 원근 + 배경으로 사진처럼 만들고
펴기 단계만 떼어 잰다: 정답 사각형으로 원근 보정한 뒤 dewarp_surface 만 돌린다 (scripts/probe_dewarp.py 와 같은 방식.
전체 파이프라인 scan(level=4) 은 이 장면에서 한 번에 60~100 초라 `--full` 일 때만 쓴다). 지표는 scripts/eval_dewarp.py 의 잉크 IoU (배율·이동을 훑어 맞춘 뒤 정답 페이지와의 잉크 겹침)와
펴진 결과의 '정답 글 줄 곧음' 대신 쓰는 bow(글 줄 처짐, px).

변형 (docscan.dewarp 의 스위치)
  base      지금 파이프라인
  figures   그림·그래프·사진 안쪽 잉크를 글 줄 찾기에서 뺀다
  rules     + 표·그림 안쪽도 빼고, 길게 곧은 가로선(표 선, 그래프 축)을 곧아야 할 선으로 더한다
  columns   단 사이 여백에서 줄을 끊는다
  all       셋 다
python experiments/layout_dewarp_eval.py [N] [--full] [--resume]   -> results/layout_dewarp_eval.csv
"""
from __future__ import annotations

import csv
import time
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
import make_synth_bookwarp as B  # noqa: E402
import eval_dewarp as E  # noqa: E402
from common import RESULTS  # noqa: E402
import docscan.dewarp as D  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

WORDS = ("the of and to in is for that with as on by this be are from at an or which data page "
         "model image line text table figure result method paper value scan shadow light curve").split()


def _text(img, x0, x1, y0, y1, pitch, rng, scale=0.55):
    """양쪽 맞춤 조판: 단어 사이를 넓혀 줄이 단 끝까지 닿게 한다 (실제 다단 조판처럼 단 사이 여백이 곧 줄 끝)."""
    y = y0
    while y < y1:
        words, widths, x = [], [], x0
        while True:
            wd = WORDS[int(rng.integers(len(WORDS)))]
            (tw, _), _ = cv2.getTextSize(wd, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            if x + tw > x1:
                break
            words.append(wd)
            widths.append(tw)
            x += tw + 10
        gap = (x1 - x0 - sum(widths)) / max(1, len(words) - 1)
        x = float(x0)
        for wd, tw in zip(words, widths):
            cv2.putText(img, wd, (int(round(x)), y), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), 1, cv2.LINE_AA)
            x += tw + gap
        y += pitch


def _graph(img, x0, y0, x1, y1, rng):
    cv2.line(img, (x0, y1), (x1, y1), (30, 30, 30), 2)          # x 축
    cv2.line(img, (x0, y0), (x0, y1), (30, 30, 30), 2)          # y 축
    for k in range(5):
        xt = x0 + (x1 - x0) * (k + 1) // 6
        cv2.line(img, (xt, y1), (xt, y1 + 6), (30, 30, 30), 1)
    xs = np.arange(x0 + 4, x1 - 4)
    cols = [(200, 60, 30), (30, 120, 200), (40, 40, 40)]
    for c in range(int(rng.integers(2, 4))):
        a = rng.uniform(0.08, 0.2) * (y1 - y0)
        f = rng.uniform(1.0, 2.5)
        ph = rng.uniform(0, 6.28)
        base = y0 + (y1 - y0) * rng.uniform(0.3, 0.7)
        tr = rng.uniform(-0.25, 0.25) * (y1 - y0)
        t = (xs - x0) / (x1 - x0)
        ys = base + a * np.sin(2 * np.pi * f * t + ph) + tr * (t - 0.5)
        pts = np.stack([xs, ys], 1).astype(np.int32)[:, None]
        cv2.polylines(img, [pts], False, cols[c], 2, cv2.LINE_AA)
    cv2.putText(img, "Figure 1. response", (x0, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)


def _table(img, x0, y0, x1, rows, rh, rng):
    cols = 4
    for r in range(rows + 1):
        cv2.line(img, (x0, y0 + r * rh), (x1, y0 + r * rh), (30, 30, 30), 2 if r in (0, 1, rows) else 1)
    for c in range(cols + 1):
        x = x0 + (x1 - x0) * c // cols
        cv2.line(img, (x, y0), (x, y0 + rows * rh), (30, 30, 30), 1)
    for r in range(rows):
        for c in range(cols):
            x = x0 + (x1 - x0) * c // cols + 10
            cv2.putText(img, f"{rng.integers(10, 999)}.{rng.integers(0, 9)}", (x, y0 + r * rh + rh - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)


def render(seed: int):
    """평평한 페이지. 반환: (페이지, 구성 기록)."""
    rng = np.random.default_rng(seed)
    W, H = B.W, B.H
    img = np.full((H, W, 3), 250, np.uint8)
    pitch = int(rng.integers(24, 30))
    gut = int(rng.integers(18, 40))              # 단 사이 여백 (text_lines 의 닫힘 w/35 ≈ 28px 의 위아래)
    mid = W // 2
    lx0, lx1, rx0, rx1 = 70, mid - gut // 2, mid + gut // 2, W - 70
    off = int(rng.choice([0, pitch // 2]))       # 오른쪽 단 줄 높이 어긋남
    cv2.putText(img, "Layout aware dewarping test page", (70, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    kind = ["graph_left", "graph_right", "graph_full"][seed % 3]
    gy0, gy1 = 420, 720
    if kind == "graph_full":
        _text(img, lx0, lx1, 150, gy0 - 40, pitch, rng)
        _text(img, rx0, rx1, 150 + off, gy0 - 40, pitch, rng)
        _graph(img, 120, gy0, W - 120, gy1, rng)
        ty = gy1 + 80
        _text(img, lx0, lx1, ty, ty + 160, pitch, rng)
        _text(img, rx0, rx1, ty + off, ty + 160, pitch, rng)
        tab_y = ty + 200
    else:
        gx0, gx1 = (lx0 + 30, lx1 - 10) if kind == "graph_left" else (rx0 + 30, rx1 - 10)
        _graph(img, gx0, gy0, gx1, gy1, rng)
        if kind == "graph_left":
            _text(img, lx0, lx1, 150, gy0 - 40, pitch, rng)
            _text(img, lx0, lx1, gy1 + 70, 1000, pitch, rng)
            _text(img, rx0, rx1, 150 + off, 1000, pitch, rng)
        else:
            _text(img, rx0, rx1, 150 + off, gy0 - 40, pitch, rng)
            _text(img, rx0, rx1, gy1 + 70, 1000, pitch, rng)
            _text(img, lx0, lx1, 150, 1000, pitch, rng)
        tab_y = 1040
    _table(img, 70, tab_y, W - 70, 6, 34, rng)
    return img, {"kind": kind, "gutter": gut, "offset": off, "pitch": pitch}


VARIANTS = {"base": (False, False, False), "figures": (True, False, False), "rules": (True, True, False),
            "columns": (False, False, True), "all": (True, True, True)}


def main(n=24, only=None, full=False, resume=False):
    from docscan.geometry import order_points, warp
    rows = []
    path = os.path.join(RESULTS, "layout_dewarp_eval.csv")
    if resume and os.path.exists(path):   # 중단된 실행 이어 하기 (쪽마다 저장한 CSV 에서)
        with open(path) as fi:
            rows = [{k: (v if k in ("kind",) or k.endswith("_lay") else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(fi)]
    done = {int(r["i"]) for r in rows}
    for i in (range(n) if only is None else only):
        if i in done:
            continue
        page, meta = render(i)
        rng = np.random.default_rng(100 + i)
        amp = float(rng.uniform(18, 46)); amp_y = float(rng.uniform(10, 40))
        photo, q = B.compose(B.curl(page, amp, amp_y), seed=i)
        gt_ink = E.normalize(E.ink(page))
        row = {"i": i, **meta, "amp": round(amp, 1)}
        t0 = time.time()
        wr = warp(photo, order_points(np.asarray(q, np.float64)), size=(page.shape[1], page.shape[0]))[0]
        row["flat"] = round(E.ink_iou(E.normalize(E.ink(wr)), gt_ink), 4)
        row["flat_bow"] = round(E.bow_of(wr), 2)
        for v, (f, r, c) in VARIANTS.items():
            D.LAYOUT_FIGURES, D.LAYOUT_RULES, D.LAYOUT_COLUMNS = f, r, c
            tv = time.time()
            if full:
                res = scan(photo, level=4, enhance_output=False)
                out = res.warped if res.warped is not None else photo
            else:
                out, info = D.dewarp_surface(wr)
                lay = info.get("layout") or {}
                row[v + "_applied"] = int(bool(info.get("applied")))
                row[v + "_lines"] = info.get("n_lines", 0)
                row[v + "_lay"] = f'{lay.get("figures", "")}/{lay.get("rules", "")}/{lay.get("cuts", "")}'
            row[v + "_sec"] = round(time.time() - tv, 1)
            row[v] = round(E.ink_iou(E.normalize(E.ink(out)), gt_ink), 4)
            row[v + "_bow"] = round(E.bow_of(out), 2)
        D.LAYOUT_FIGURES = D.LAYOUT_RULES = D.LAYOUT_COLUMNS = False
        rows.append(row)
        print(i, meta["kind"], meta["offset"], f"flat={row['flat']:.3f}", " ".join(f"{v}={row[v]:.3f}" for v in VARIANTS),
              f"{time.time() - t0:.0f}s", flush=True)
        with open(os.path.join(RESULTS, "layout_dewarp_eval.csv"), "w", newline="") as fo:   # 쪽마다 저장
            wr = csv.DictWriter(fo, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    vs = ["flat", *VARIANTS]
    print("mean ink IoU:", {v: round(float(np.mean([r[v] for r in rows])), 4) for v in vs})
    print("mean bow    :", {v: round(float(np.mean([r[v + '_bow'] for r in rows])), 2) for v in vs})
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:12s} n={len(sub)}", {v: round(float(np.mean([r[v] for r in sub])), 4) for v in vs})
    base = np.array([r["base"] for r in rows])
    for v in VARIANTS:
        d = np.array([r[v] for r in rows]) - base
        print(f"  {v:8s} vs base: better {int((d > 0.005).sum())}, worse {int((d < -0.005).sum())}, mean {d.mean():+.4f}")
    return rows


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else 24, full="--full" in sys.argv, resume="--resume" in sys.argv)
