#!/usr/bin/env python3
"""커밋마다 그 커밋의 코드로 실제로 돌려 보고, 출력이 좋아졌는지 나빠졌는지 잰다.

`output/` 의 비교 그림이 바뀐 커밋은 '출력이 바뀌었다' 는 뜻이지만, 좋아진 건지 나빠진 건지는
그림만으로 알 수 없다. 그래서 각 커밋을 워크트리로 꺼내 **그 커밋의 docscan 코드** 로
지금의 정답 집(검출 37장 + 평탄화 12장)을 다시 돌리고, 같은 지표로 순서를 매긴다.

    python3 scripts/version_sweep.py                     # output/ 를 바꾼 커밋 전부
    python3 scripts/version_sweep.py --refs HEAD~3 HEAD  # 직접 고르기
    python3 scripts/version_sweep.py --detect-only       # 검출만 (빠름)

결과: results/figures/version_sweep.csv + same.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "figures", "version_sweep.csv")
REC = os.path.join(ROOT, "data", "images_recovered")

# 검출 정답: eval_detect.py 와 같은 집합 (cv19 + docunet 37장)
def detect_set() -> list[tuple[str, str, list[float]]]:
    """eval_detect.py 와 같은 37장: (정답 키, 이미지 경로, 정답 꼭짓점)."""
    ap = json.load(open(os.path.join(ROOT, "data", "gt_approx.json"), encoding="utf-8"))
    dg = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners.json"), encoding="utf-8"))
    gt = {k: v for k, v in list(ap.items()) + list(dg.items())
          if not str(k).startswith("_") and v is not None and v != "full_frame"}
    out = []
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "compare", "index.csv"))):
        key = r["image"]
        if key not in gt:
            continue
        p = os.path.join(REC, f"{r['dataset']}_{key}.png")
        if os.path.exists(p):
            out.append((key, p, gt[key]))
    return out


def dewarp_set() -> list[tuple[str, str, str]]:
    """(이름, 휘어진 사진, 평평한 정답)."""
    out = []
    for p in sorted(os.listdir(os.path.join(ROOT, "data", "extra", "dewarpnet", "inp"))) if os.path.isdir(
            os.path.join(ROOT, "data", "extra", "dewarpnet", "inp")) else []:
        st = os.path.splitext(p)[0]
        a = os.path.join(ROOT, "data", "extra", "dewarpnet", "inp", p)
        b = os.path.join(ROOT, "data", "extra", "dewarpnet", "uw", st + ".png")
        if os.path.exists(b):
            out.append(("real_" + st, a, b))
    for p in sorted(os.listdir(os.path.join(ROOT, "data", "synth_bookwarp"))):
        if p.endswith("_gt.png") or not p.endswith(".png"):
            continue
        st = p[:-4]
        out.append(("synth_" + st, os.path.join(ROOT, "data", "synth_bookwarp", p),
                    os.path.join(ROOT, "data", "synth_bookwarp", st + "_gt.png")))
    return out


# 워크트리 안에서 돌아가는 평가자 (그 커밋의 docscan 만 import 한다)
CHILD = r'''
import json, sys, traceback
import numpy as np, cv2
WT, JOB, OUT = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
sys.path.insert(0, WT)
res = {"import_error": None, "detect": {}, "dewarp": {}}
try:
    import docscan.pipeline as P
    from docscan.geometry import order_points
except Exception as e:
    res["import_error"] = repr(e)
    json.dump(res, open(OUT, "w"))
    raise SystemExit(0)


def poly_iou(a, b):
    A, B = order_points(np.asarray(a, np.float32)), order_points(np.asarray(b, np.float32))
    ok, inter = cv2.intersectConvexConvex(A.astype(np.float32), B.astype(np.float32))
    if not ok:
        return 0.0
    ia = float(np.abs(cv2.contourArea(inter))) if inter is not None else 0.0
    aa = float(np.abs(cv2.contourArea(A)))
    ab = float(np.abs(cv2.contourArea(B)))
    return float(ia / max(aa + ab - ia, 1e-6))


def load(p):
    im = cv2.imread(p)
    h, w = im.shape[:2]
    k = 1000.0 / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC)


def run(im, level):
    try:
        return P.scan(im, level=level, enhance_output=False)
    except TypeError:
        return P.scan(im, level=level)


for name, path, gt in JOB["detect"]:
    try:
        r = run(load(path), 1)
        q = getattr(r, "quad", None)
        if q is None:
            res["detect"][name] = {"iou": 0.0, "valid": False, "why": "no_quad"}
        else:
            res["detect"][name] = {"iou": round(poly_iou(q, gt), 4),
                                   "valid": bool(getattr(r, "valid", True))}
    except Exception as e:
        res["detect"][name] = {"iou": 0.0, "valid": False, "why": "error:" + repr(e)[:90]}

for name, photo, flat in JOB["dewarp"]:
    best = None
    for lv in (4, 3, 2, 1):          # 버전마다 '한 장짜리 최고 레벨' 이 다르므로 높은 것부터 시도
        try:
            r = run(load(photo), lv)
        except Exception:
            continue
        w = getattr(r, "warped", None)
        if w is None:
            continue
        best = w
        break
    if best is None:
        res["dewarp"][name] = {"ink_iou": 0.0, "why": "no_warp"}
        continue
    res["dewarp"][name] = {"ink_iou": None, "shape": list(best.shape)}
    cv2.imwrite(OUT + "." + name + ".png", best)

# 후처리까지 켠 결과: 파편(축소)·잉크 손실·크래시를 잡는다 (7차·v0.8.0 의 회귀 유형)
for name, photo, flat in JOB["dewarp"]:
    try:
        r = run(load(photo), 4)
        w = getattr(r, "warped", None)
        clean = getattr(r, "clean", None)
        if w is None:
            res.setdefault("render", {})[name] = {"why": "no_warp"}
            continue
        def ink(im):
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
            m = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255,
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
            return int((m > 0).sum())
        out = clean if clean is not None else w
        res.setdefault("render", {})[name] = {"w": int(out.shape[1]), "h": int(out.shape[0]),
                                              "ink_in": ink(w), "ink_out": ink(out)}
    except Exception as e:
        res.setdefault("render", {})[name] = {"why": "error:" + repr(e)[:80]}
json.dump(res, open(OUT, "w"))
'''

SCORE = r'''
import json, sys, os
import numpy as np, cv2
sys.path.insert(0, sys.argv[1])
import eval_dewarp as E
job = json.load(open(sys.argv[2]))
out = json.load(open(sys.argv[3]))
for name, photo, flat in job["dewarp"]:
    p = sys.argv[3] + "." + name + ".png"
    if not os.path.exists(p):
        out["dewarp"][name]["ink_iou"] = 0.0
        continue
    a = E.ink(cv2.imread(p))
    b = E.ink(cv2.imread(flat))
    out["dewarp"][name]["ink_iou"] = round(E.ink_iou(E.normalize(a), E.normalize(b)), 4)
    out["dewarp"][name]["shape"] = None
    os.remove(p)
json.dump(out, open(sys.argv[3], "w"))
'''


def git(*a: str) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="*", default=None)
    ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    if a.refs:
        refs = a.refs
    else:
        refs = git("log", "--format=%H", "--", "results").split()
        refs = [r for r in refs if r] + ["HEAD"]
        seen, uniq = set(), []
        for r in refs:
            if r not in seen:
                seen.add(r); uniq.append(r)
        refs = uniq
    print(f"{len(refs)} refs")

    job = {"root": ROOT, "detect": detect_set(), "dewarp": [] if a.detect_only else dewarp_set()}
    print(f"detect {len(job['detect'])}  dewarp {len(job['dewarp'])}")

    rows = []
    tmp = tempfile.mkdtemp(prefix="sweep")
    for i, ref in enumerate(refs):
        short = git("log", "-1", "--format=%h %s", ref)[:70]
        wt = os.path.join(tmp, ref[:8])
        subprocess.run(["git", "worktree", "add", "-f", "--detach", wt, ref], cwd=ROOT,
                       check=True, capture_output=True)
        jobf = os.path.join(tmp, f"job{i}.json"); resf = os.path.join(tmp, f"res{i}.json")
        json.dump(job, open(jobf, "w"))
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, ".venv"))
        try:
            subprocess.run([sys.executable, "-c", CHILD, wt, jobf, resf],
                           cwd=ROOT, env=env, capture_output=True, timeout=1800)
            if not a.detect_only:
                subprocess.run([sys.executable, "-c", SCORE, os.path.join(ROOT, "scripts"), jobf, resf],
                               cwd=ROOT, env=env, capture_output=True, timeout=1800)
            res = json.load(open(resf))
        except Exception as e:  # noqa: BLE001
            res = {"import_error": repr(e), "detect": {}, "dewarp": {}}
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", wt], cwd=ROOT,
                           capture_output=True)

        d = [v["iou"] for v in res.get("detect", {}).values() if "iou" in v]
        dw = [v["ink_iou"] for v in res.get("dewarp", {}).values() if v.get("ink_iou") is not None]
        row = {
            "ref": ref[:8], "subject": short.split(" ", 1)[1] if " " in short else short,
            "n_det": len(d), "det_mean": round(float(np.mean(d)), 4) if d else "",
            "det_iou90": sum(1 for x in d if x >= 0.90),
            "det_valid": sum(1 for v in res.get("detect", {}).values() if v.get("valid")),
            "n_dw": len(dw), "dw_mean": round(float(np.mean(dw)), 4) if dw else "",
            "render_min_side": min([min(v["w"], v["h"]) for v in res.get("render", {}).values()
                                    if "w" in v] or [0]),
            "ink_ratio": round(float(np.mean([v["ink_out"] / max(v["ink_in"], 1)
                                              for v in res.get("render", {}).values() if "ink_in" in v])), 3)
            if res.get("render") else "",
            "render_err": sum(1 for v in res.get("render", {}).values() if "why" in v),
            "import_error": res.get("import_error") or "",
        }
        rows.append(row)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        print(f"[{i + 1}/{len(refs)}] {row['ref']} det={row['det_mean']} "
              f"iou90={row['det_iou90']} dw={row['dw_mean']} {row['subject'][:40]}", flush=True)

    OUT = a.out
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(OUT.replace(".csv", ".json"), "w"), ensure_ascii=False, indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
