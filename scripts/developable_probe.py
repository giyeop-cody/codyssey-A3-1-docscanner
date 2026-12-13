"""(질문 29) 3D 문서 모델링의 고전 규칙 '가행곡면(K=0)' 을 L5 깊이 곡면에 넣어 본다.

종이는 구기지 않는 한 가행곡면(developable surface) 이다. 가우스 곡률 K = z_xx·z_yy − z_xy² = 0.
이것은 학습과 무관한 미분기하 규칙이고, 3D 문서 쪽에서 종이를 모델링할 때 쓰는 가정이다.

우리 L5 의 깊이 곡면(DepthSurface) 은 지금 2차 차분 '평활' 만 있고 가행성은 없다. 이 스크립트는
그 벌점을 켜고 끈 채로 같은 장면을 펴서 글줄 곧기(bow) 를 비교한다.

  PYTHONPATH=. .venv/bin/python scripts/developable_probe.py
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

import docscan.multiview as mv                                     # noqa: E402
from docscan.dewarp import straightness                             # noqa: E402
from docscan.preprocess import scan_binarize                        # noqa: E402
from docscan.geometry import order_points, warp                     # noqa: E402
from parallax_meter_probe import render                             # noqa: E402


def bow(img):
    return straightness(scan_binarize(img))["bow"]


def main():
    out_dir = os.path.join(ROOT, ".tmp")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    weights = [float(w) for w in os.environ.get("DEV_W", "0.005,0.01,0.02,0.05").split(",")]
    mv.DEVELOP_MODE = os.environ.get("DEV_MODE", "ruling")
    for amp in (8.0, 12.0):
        views = [render(amp, ty) for ty in (0.0, 8.0, 16.0)]
        frames = [v[0] for v in views]
        q = order_points(views[0][1].astype(np.float32))
        l1, _ = warp(frames[0], q)
        row = {"amp_mm": amp, "bow_L1": bow(l1)}
        mv.DEVELOPABLE = False
        out, info, _ = mv.multiview_dewarp(frames, 0, q, return_maps=True)
        row["bow_L5_off"] = bow(out) if out is not None else None
        mv.DEVELOPABLE = True
        for w in weights:
            mv.DEVELOP_W = w
            out, info, _ = mv.multiview_dewarp(frames, 0, q, return_maps=True)
            row[f"bow_L5_w{w}"] = bow(out) if out is not None else None
            row[f"gate_w{w}"] = bool(info.get("ok"))
            if out is not None:
                cv2.imwrite(os.path.join(out_dir, f"dev_{int(amp)}_{w}.png"), out)
        rows.append(row)
        extra = "  ".join(f"w{w}={row[f'bow_L5_w{w}']}" for w in weights)
        print(f"휨 {amp:4.0f}mm  L1 {row['bow_L1']:.4f}  벌점끔 {row['bow_L5_off']}  {extra}", flush=True)

    json.dump(rows, open(os.path.join(out_dir, "developable_probe.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
