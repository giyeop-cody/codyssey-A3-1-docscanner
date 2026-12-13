"""(질문 30) 윤곽 검출에 3D 문서의 고전 규칙을 적용해 본다 — 먼저 현재 검출기가 어디서 무너지는지 잰다.

3D 문서 모델링의 규칙: 종이의 **바깥 경계는 곡선이지만 네 모서리는 그대로다** (말림은 가장자리에서 0).
그리고 **휜 문서의 실루엣은 다각형이 아니다** — 그래서 approxPolyDP 로 4점을 찾는 지금 방식은
휨이 커질수록 모서리를 잘못 짚는다.

이 스크립트는 휨의 크기를 바꿔 가며 합성 장면을 찍고, 검출된 꼭짓점을 정답과 비교한다.

  PYTHONPATH=. .venv/bin/python scripts/contour_rule_probe.py
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from docscan.pipeline import detect_quad            # noqa: E402
from docscan.geometry import order_points           # noqa: E402
from parallax_meter_probe import render             # noqa: E402


def corner_err(pred, gt, shape):
    """꼭짓점 오차 (대각선 길이로 정규화). 순서는 order_points 로 맞춘다."""
    if pred is None:
        return None
    p = order_points(np.asarray(pred, np.float64))
    g = order_points(np.asarray(gt, np.float64))
    d = np.linalg.norm(p - g, axis=1).max()
    diag = float(np.hypot(*shape[:2]))
    return float(d / diag)


def main():
    out_dir = os.path.join(ROOT, ".tmp")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for amp, lift in ((0.0, 0.0), (12.0, 0.0), (12.0, 20.0), (12.0, 45.0), (20.0, 30.0)):
        for seed in (3, 11):
            img, gt = render(amp, 0.0, seed=seed, lift=lift)
            small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            gt_s = gt * 0.5
            row = {"amp_mm": amp, "lift_mm": lift, "seed": seed}
            for lvl in (0, 1):
                q = detect_quad(small, lvl)[0]
                e = corner_err(q, gt_s, small.shape) if q is not None else None
                row[f"err_L{lvl}"] = round(e, 4) if e is not None else None
                row[f"ok_L{lvl}"] = q is not None
            rows.append(row)
            print(f"휨 {amp:4.0f}mm 들어올림 {lift:4.0f}mm seed {seed:2d}  "
                  f"L0 {row['err_L0']}  L1 {row['err_L1']}", flush=True)
            cv2.imwrite(os.path.join(out_dir, f"det_{int(amp)}_{int(lift)}_{seed}.png"), small)

    ok = lambda k: sum(1 for r in rows if r.get(k) is not None)
    print(f"\n검출 성공  L0 {ok('err_L0')}/{len(rows)}   L1 {ok('err_L1')}/{len(rows)}")
    for lvl in (0, 1):
        v = [r[f"err_L{lvl}"] for r in rows if r.get(f"err_L{lvl}") is not None]
        if v:
            print(f"L{lvl} 꼭짓점 오차  중앙값 {np.median(v):.4f}  최대 {max(v):.4f}  (대각선 비율)")
    json.dump(rows, open(os.path.join(out_dir, "contour_rule_probe.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
