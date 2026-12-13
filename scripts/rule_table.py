"""(질문 24-②) 전체 테스트셋 결과로 '언제 무엇을 할지' 규칙표를 만든다.

입력: scripts/score_pairs.py 가 만든 CSV (여러 개면 합친다). cond 는 gt / L1 / L4 / raw / badcrop.
출력: 조건별 평균, 검출 상태별·꼭짓점 오차별·OCR 상태별 분포, '원본 반환' 이 이득인 페이지 수.

사용:
  PYTHONPATH=. .venv/bin/python scripts/rule_table.py .tmp/du_gtL1_0.csv .tmp/du_gtL1_1.csv .tmp/du_raw.csv
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    for r in rows:
        for k in ("score", "T", "S", "G", "d", "cer", "coverage", "gt_chars", "sub_chars"):
            v = r.get(k)
            r[k] = None if v in (None, "", "None") else float(v)
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    rows = load(sys.argv[1:])
    by = defaultdict(dict)
    for r in rows:
        by[r["photo"]][r["cond"]] = r
    print(f"사진 {len(by)}장, 행 {len(rows)}개\n")

    print("== 조건별 평균 ==")
    for c in ("gt", "L4", "L1", "raw", "badcrop"):
        sub = [r[c] for r in by.values() if c in r]
        if sub:
            print(f"{c:8s} n={len(sub):3d} score={mean([r['score'] for r in sub])} "
                  f"T={mean([r['T'] for r in sub])} S={mean([r['S'] for r in sub])} "
                  f"G={mean([r['G'] for r in sub])} d={mean([r['d'] for r in sub])} "
                  f"cer={mean([r['cer'] for r in sub])}")

    l1 = {p: r["L1"] for p, r in by.items() if "L1" in r}
    print(f"\n== L1 검출 상태 ==")
    buckets = defaultdict(list)
    for p, r in l1.items():
        st = r["stage"] or ""
        if "noquad" in st or r["G"] is None:
            buckets["꼭짓점 없음"].append(p)
        elif "below_gate" in st or "low" in st:
            buckets["게이트 통과 못함"].append(p)
        else:
            buckets["정상 검출"].append(p)
    for k, ps in buckets.items():
        sc = [l1[p]["score"] for p in ps]
        print(f"{k:14s} n={len(ps):3d} L1={mean(sc)} min={min(sc) if sc else None} max={max(sc) if sc else None}")
        if len(ps) <= 12:
            print("   ", " ".join(sorted(ps)))

    print("\n== 꼭짓점 오차(G) 구간별 L1 점수 ==")
    edges = [(0.95, 1.01), (0.90, 0.95), (0.80, 0.90), (0.60, 0.80), (0.0, 0.60)]
    for lo, hi in edges:
        ps = [p for p, r in l1.items() if r["G"] is not None and lo <= r["G"] < hi]
        if ps:
            print(f"G {lo:.2f}~{hi:.2f} n={len(ps):3d} L1={mean([l1[p]['score'] for p in ps])} "
                  f"raw={mean([by[p]['raw']['score'] for p in ps if 'raw' in by[p]])}")

    print("\n== 글자 점수(T) 상태 ==")
    tnone = [p for p, r in l1.items() if r["T"] is None]
    print(f"T 계산 불가(그림·OCR 실패) n={len(tnone)}: {' '.join(sorted(tnone))}")
    tlow = [p for p, r in l1.items() if r["T"] is not None and r["T"] < 0.5]
    print(f"T<0.5 n={len(tlow)}: {' '.join(sorted(tlow))}")

    if any("raw" in r for r in by.values()):
        print("\n== 원본 반환(raw)이 나은 페이지 ==")
        win = [(p, l1[p]["score"], by[p]["raw"]["score"]) for p in l1
               if "raw" in by[p] and l1[p]["score"] is not None and by[p]["raw"]["score"] is not None
               and by[p]["raw"]["score"] > l1[p]["score"] + 1]
        for p, a, b in sorted(win):
            print(f"  {p:8s} L1={a:6.2f} raw={b:6.2f} diff={b-a:+.2f}")
        print(f"  -> {len(win)} / {len(l1)}장")

    out = sys.argv[1].replace(".csv", "_rules.json") if len(sys.argv) > 1 else None
    if out:
        with open(out, "w") as f:
            json.dump({k: v for k, v in buckets.items()}, f, indent=2, ensure_ascii=False)
        print(f"\n-> {out}")


if __name__ == "__main__":
    main()
