"""(29차) 단계별 정답 비교: 어느 단계가 종횡비를 바꾸고, 어느 관문이 나쁜 펴기를 통과시키나.

    .venv/bin/python experiments/stage_eval.py run      # 기하가 맞은 장을 Level 4 로 다시 돌리며 단계별 중간 결과를 남긴다
    .venv/bin/python experiments/stage_eval.py run_b    # (선택) 두 번째 작업자: 뒤에서부터
    .venv/bin/python experiments/stage_eval.py score    # 단계별 res·종횡비 -> results/stage_eval.csv
    STAGE_TAG=v30 .venv/bin/python experiments/stage_eval.py run|score   # 다른 폴더·csv 에 (규칙을 바꾼 뒤 다시 잴 때)

29차 결과: results/stage_eval.csv 는 규칙 3·4 를 넣기 전, results/stage_eval_v30.csv 는 넣은 뒤다.

대상: results/docunet_gt_eval.csv 에서 꼭짓점·방향이 맞은 장 (맞음·종횡비 오류·펴기 잔여·펴기가 망침).
단계 (pipeline.TRACE): flat(원근만) -> outline(L2 후보) -> boundary(L3 후보) -> pre_dewarp(L2·L3 관문 뒤)
-> dewarp(L4 후보) -> final(최종).
기록: 관문 판단(채택 여부, cv_ok, bow_ok, cv_gain, 처짐 전후).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from docunet_gt_eval import OUT as EVAL_OUT, PAIRS, RESULTS, metrics, photos  # noqa: E402

TAG = os.environ.get("STAGE_TAG", "")
OUT = os.path.join(EVAL_OUT, "stage" + (f"_{TAG}" if TAG else ""))
CSV = os.path.join(RESULTS, "stage_eval" + (f"_{TAG}" if TAG else "") + ".csv")
KEYS = ("flat", "outline", "boundary", "pre_dewarp", "dewarp", "final")
GOOD = ("맞음", "종횡비 오류", "펴기 잔여(휨·구김)", "펴기가 망침")


def ids():
    rows = csv.DictReader(open(os.path.join(RESULTS, "docunet_gt_eval.csv")))
    return [r["id"] for r in rows if r["cause"] in GOOD]


def _done():
    d = {}
    for f in ("run.jsonl", "run_b.jsonl"):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                d[r["id"]] = r
    return d


def _clean(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items() if not isinstance(x, np.ndarray)}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v if not isinstance(x, np.ndarray)]
    return str(v)


def run(reverse=False):
    import docscan.pipeline as P
    os.makedirs(OUT, exist_ok=True)
    want = set(ids())
    plist = [(i, p) for i, p in photos() if i in want]
    if reverse:
        plist = plist[::-1]
    log = os.path.join(OUT, "run_b.jsonl" if reverse else "run.jsonl")
    for pid, p in plist:
        if pid in _done():
            continue
        P.TRACE = {}
        t = time.time()
        r = P.scan(cv2.imread(p), level=4, enhance_output=False)
        tr, P.TRACE = P.TRACE, None
        tr["final"] = P.resize_max(r.warped, 1000)[0]
        for k, im in tr.items():
            cv2.imwrite(os.path.join(OUT, f"{pid}_{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        di = r.dewarp_info or {}
        rec = {"id": pid, "sec": round(time.time() - t, 1),
               "outline": _clean({k: (r.outline_info or {}).get(k) for k in
                                  ("applied", "accepted", "reason", "bow_before", "bow_after", "after_boundary")}),
               "boundary": _clean({k: (r.boundary_info or {}).get(k) for k in
                                   ("applied", "accepted", "bow_before", "bow_after")}),
               "dewarp": _clean({k: di.get(k) for k in
                                 ("method", "model", "applied", "accepted", "cv_ok", "bow_ok", "flat_ok", "cv_gain", "cv_err",
                                  "flat_err", "n_lines", "crop")}),
               "bow_before": (r.straight_before or {}).get("bow"), "bow_after": (r.straight_after or {}).get("bow"),
               "rot": (r.orient_info or {}).get("rot", 0),
               "aspect_restored": (r.orient_info or {}).get("aspect_restored"), "shapes": {k: list(v.shape[:2]) for k, v in tr.items()}}
        with open(log, "a") as f:
            f.write(json.dumps(_clean(rec), ensure_ascii=False) + "\n")
        print(pid, rec["sec"], rec["outline"].get("accepted"), rec["boundary"].get("accepted"),
              rec["dewarp"].get("accepted"), rec["dewarp"].get("cv_ok"), rec["dewarp"].get("bow_ok"), flush=True)


def score():
    done = _done()
    rows = []
    for pid in ids():
        if pid not in done:
            continue
        rec = done[pid]
        gt = cv2.imread(os.path.join(PAIRS, "scan", pid.split("_")[0] + ".png"))
        row = {"id": pid}
        for k in KEYS:
            fp = os.path.join(OUT, f"{pid}_{k}.jpg")
            if not os.path.exists(fp):
                continue
            m = metrics(cv2.imread(fp), gt)          # 회전은 metrics 가 정답과 맞춰 본다
            row[f"res_{k}"] = m["res"]
            row[f"asp_{k}"] = m["aspect_err"]
            row[f"rot_{k}"] = m["rot"]
        o, b, d = rec["outline"], rec["boundary"], rec["dewarp"]
        row.update(outline_acc=o.get("accepted"), boundary_acc=b.get("accepted"), dewarp_applied=d.get("applied"),
                   dewarp_acc=d.get("accepted"), cv_ok=d.get("cv_ok"), bow_ok=d.get("bow_ok"),
                   cv_gain=d.get("cv_gain"), cv_err=d.get("cv_err"), flat_err=d.get("flat_err"),
                   aspect_restored=bool(rec.get("aspect_restored")), bow_before=rec.get("bow_before"), bow_after=rec.get("bow_after"),
                   model=d.get("model") or d.get("method"))
        rows.append(row)
        print(pid, {k: row.get(f"res_{k}") for k in KEYS}, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "id", k))
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    {"run": run, "run_b": lambda: run(True), "score": score}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
