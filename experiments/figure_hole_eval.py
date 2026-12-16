"""(24차) 그림 자리 보간 평가: 글줄이 없는 영역(그림·사진·표)의 휨을 주변 글줄과 종이 외곽선으로 얼마나 맞히는가.

정답이 있는 곳은 글줄뿐이므로 글줄로 '그림 구멍'을 흉내 낸다. 휜 페이지(Level 4 가 실제로 쓰는 글줄·외곽선)에서
가로 띠 하나를 구멍으로 정하고 그 안의 글줄을 빼고 곡면을 맞춘 뒤, 빠진 글줄이 펴진 뒤 얼마나 곧은지 잰다
(줄마다 중앙 |잔차|, 픽셀; 펴지 않으면 그 줄의 휨 그대로).

구멍 종류: mid (가운데 30% 높이, 전체 폭 — 위아래에 글줄이 있다: 내삽), bottom (아래 30% — 외삽),
           half (가운데 30% 높이, 왼쪽 절반 — 오른쪽에는 같은 높이의 글줄이 지나간다: 단 하나짜리 그림).
방법:
  flat      펴지 않음
  global    전역 곡면 (글줄만, 차수는 교차검증) — 지금 파이프라인의 글줄 곡면
  global+o  전역 곡면 + 종이 위/아래 외곽선 (11차) — 지금 파이프라인이 외곽선이 있을 때
  local     구멍 위아래로 가장 가까운 글줄 K 개씩만으로 낮은 차수 곡면 (인근 문단으로 보간)
  blend     구멍 바로 위·아래 줄(외삽이면 외곽선)의 휨을 세로 거리로 선형 보간 (가장 단순한 보간)
사용: python experiments/figure_hole_eval.py capture [n]   # 장면(글줄·외곽선) 저장
      python experiments/figure_hole_eval.py eval
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import RESULTS  # noqa: E402

CACHE = os.path.join(os.path.dirname(__file__), "..", "output", "figure_hole")
HOLE = 0.3
LOCAL_K = 3


class _Done(Exception):
    pass


def capture(limit=None):
    import cv2
    import docscan.dewarp as D
    import docscan.pipeline as PL
    from docscan.preprocess import scan_binarize
    os.makedirs(CACHE, exist_ok=True)
    files = sorted(glob.glob("data/extra/docunet/*.jpg")) + sorted(glob.glob("data/extra/dewarp/*.jpg"))
    if limit:
        files = files[:int(limit)]
    orig = PL.dewarp_surface  # 글줄·외곽선만 기록하고 그 뒤 계산은 건너뛴다
    for f in files:
        key = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(CACHE, key + ".json")
        if os.path.exists(out):
            continue
        rec = {}

        def spy(img, *a, outlines=None, line_region=None, **k):
            binary = scan_binarize(img)
            if line_region is not None:
                binary = np.where(line_region > 0, binary, 255).astype(np.uint8)
            lines = D.text_lines(binary)
            if D.LINE_EXTEND:
                lines = D.extend_lines(lines, img.shape[1])
            if D.FLOW_REJECT:
                lines, _ = D.reject_flow_outliers(lines, img.shape, 4, witnesses=outlines)
            outl = list(outlines or [])
            if outl and len(lines) >= 3:
                outl, _ = D.check_outlines(lines, outl, img.shape)
            rec.update(shape=list(img.shape[:2]), lines=[[l[0].tolist(), l[1].tolist()] for l in lines],
                       outlines=[[o[0].tolist(), o[1].tolist()] for o in outl])
            raise _Done

        PL.dewarp_surface = spy
        try:
            PL.scan(cv2.imread(f), level=4, enhance_output=False)
        except _Done:
            pass
        except Exception as e:
            rec["error"] = repr(e)
        PL.dewarp_surface = orig
        json.dump(rec, open(out, "w"))
        print(key, len(rec.get("lines", [])), "lines", len(rec.get("outlines", [])), "outlines", flush=True)


def _err(xs, ys, pred):
    r = ys - pred
    return float(np.median(np.abs(r - np.median(r))))


def _global(train, test, size, extra=()):
    from docscan.dewarp import _basis, _fit_surface, fit_surface_cv
    L, A = size
    fy = fit_surface_cv(list(train) + list(extra), size)
    if fy is None:
        return None
    c, (P, Q), _, _ = fy
    return [_err(x, y, _basis(2 * x / L - 1, 2 * y / A - 1, P, Q) @ c) for x, y in test]


def _local(train, test, size, hole):
    """구멍 위아래 가장 가까운 글줄 LOCAL_K 개씩 (없으면 있는 쪽만)으로 2x1 차 곡면."""
    from docscan.dewarp import _basis, _fit_surface
    L, A = size
    y0, y1 = hole[1], hole[3]
    cy = np.array([np.median(t[1]) for t in train])
    above = [i for i in np.argsort(-cy) if cy[i] < y0][:LOCAL_K]
    below = [i for i in np.argsort(cy) if cy[i] > y1][:LOCAL_K]
    sel = [train[i] for i in above + below]
    if len(sel) < 2:
        return None
    u = np.concatenate([2 * c[0] / L - 1 for c in sel])
    y = np.concatenate([c[1] for c in sel])
    lid = np.concatenate([np.full(len(c[0]), j) for j, c in enumerate(sel)])
    P, Q = 3, (1 if above and below else 0)
    c, _, _ = _fit_surface(u, 2 * y / A - 1, y, lid, len(sel), P, Q)
    return [_err(x, yy, _basis(2 * x / L - 1, 2 * yy / A - 1, P, Q) @ c) for x, yy in test]


def _blend(train, test, size, hole, outlines):
    """구멍 바로 위·아래 줄의 휨(중앙값을 뺀 y(x))을 세로 거리로 선형 보간. 한쪽이 없으면 외곽선, 그것도 없으면 그 줄 그대로."""
    L, A = size
    cands = list(train) + list(outlines)
    cy = np.array([np.median(t[1]) for t in cands])
    y0, y1 = hole[1], hole[3]
    up = [i for i in np.argsort(-cy) if cy[i] < y0][:1]
    dn = [i for i in np.argsort(cy) if cy[i] > y1][:1]
    if not up and not dn:
        return None

    def shape_at(i, x):
        xs, ys = np.asarray(cands[i][0]), np.asarray(cands[i][1])
        o = np.argsort(xs)
        return np.interp(x, xs[o], ys[o] - np.median(ys))

    out = []
    for x, y in test:
        my = np.median(y)
        if up and dn:
            a = np.clip((my - cy[up[0]]) / max(cy[dn[0]] - cy[up[0]], 1), 0, 1)
            pred = (1 - a) * shape_at(up[0], x) + a * shape_at(dn[0], x)
        else:
            pred = shape_at((up or dn)[0], x)
        out.append(_err(x, y, pred))
    return out


def evaluate():
    rows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "*.json"))):
        rec = json.load(open(f))
        if "lines" not in rec:
            continue
        H, W = rec["shape"]
        lines = [(np.array(a), np.array(b)) for a, b in rec["lines"]]
        outl = [(np.array(a), np.array(b)) for a, b in rec["outlines"]]
        if len(lines) < 10:
            continue
        cy = np.array([np.median(l[1]) for l in lines])
        cx = np.array([np.median(l[0]) for l in lines])
        ly0, ly1 = np.percentile(cy, 2), np.percentile(cy, 98)
        span = ly1 - ly0
        holes = {"mid": (0, ly0 + 0.35 * span, W, ly0 + 0.65 * span),
                 "bottom": (0, ly0 + 0.7 * span, W, ly1 + 1),
                 "half": (0, ly0 + 0.35 * span, W / 2, ly0 + 0.65 * span)}
        for name, hb in holes.items():
            inside = (cy >= hb[1]) & (cy <= hb[3]) & (cx < hb[2])
            if name == "half":
                # 단 하나짜리 그림: 왼쪽 절반만 비운다. 오른쪽 절반의 같은 높이 줄은 남는다 (그 줄의 왼쪽 부분만 잘라 낸다)
                test, train = [], []
                for l, ins_y in zip(lines, (cy >= hb[1]) & (cy <= hb[3])):
                    if ins_y:
                        lm, rm = l[0] < W / 2, l[0] >= W / 2
                        if lm.sum() >= 5:
                            test.append((l[0][lm], l[1][lm]))
                        if rm.sum() >= 5:
                            train.append((l[0][rm], l[1][rm]))
                    else:
                        train.append(l)
            else:
                test = [l for l, i in zip(lines, inside) if i]
                train = [l for l, i in zip(lines, inside) if not i]
            if len(test) < 2 or len(train) < 5:
                continue
            res = {"flat": [_err(x, y, np.median(y)) for x, y in test],
                   "global": _global(train, test, (W, H)),
                   "global+o": _global(train, test, (W, H), outl) if outl else None,
                   "local": _local(train, test, (W, H), hb),
                   "blend": _blend(train, test, (W, H), hb, outl if name == "bottom" else [])}
            row = {"page": os.path.basename(f)[:-5], "hole": name, "n_test": len(test), "n_train": len(train),
                   "outlines": len(outl), "page_h": H}
            for k, v in res.items():
                row[k] = round(float(np.mean(v)), 3) if v else ""
            rows.append(row)
    with open(os.path.join(RESULTS, "figure_hole_eval.csv"), "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    meths = ["flat", "global", "global+o", "local", "blend"]
    print(f"{'hole':7s} {'n':>4s} " + " ".join(f"{m:>9s}" for m in meths) + "   (평균 / 중앙값 px, 같은 페이지 묶음)")
    for name in ("mid", "bottom", "half"):
        rs = [r for r in rows if r["hole"] == name and all(r[m] != "" for m in ("flat", "global", "local", "blend"))]
        if not rs:
            continue
        cells = []
        for m in meths:
            v = [r[m] for r in rs if r[m] != ""]
            cells.append(f"{np.mean(v):5.2f}/{np.median(v):4.2f}" if v else "    -    ")
        wins = {m: sum(1 for r in rs if r[m] != "" and r[m] == min(r[k] for k in meths[1:] if r[k] != "")) for m in meths[1:]}
        print(f"{name:7s} {len(rs):4d} " + " ".join(f"{c:>9s}" for c in cells), " best:", wins)
        ro = [r for r in rs if r["global+o"] != ""]
        if ro:
            print(f"        외곽선 있는 {len(ro)}쪽: global {np.mean([r['global'] for r in ro]):.2f}  global+o "
                  f"{np.mean([r['global+o'] for r in ro]):.2f}  local {np.mean([r['local'] for r in ro]):.2f}"
                  f"  blend {np.mean([r['blend'] for r in ro]):.2f}  flat {np.mean([r['flat'] for r in ro]):.2f}")
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        evaluate()
