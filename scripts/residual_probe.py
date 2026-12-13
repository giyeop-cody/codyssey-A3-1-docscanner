"""(질문 27) "보정 뒤에도 왜곡이 남는데, 다시 불러오면 깔끔해진다" 를 재현한다.

가설: L5(3D 다중 뷰) 의 깊이 모델은 B-spline(SPLINE_N=7) + 24×N 메시라 매끈한 저차만 표현할 수 있다.
그래서 첫 출력에는 고차 휨(철부 근처, 모서리 말림) 이 남는다. 그 출력을 다시 파이프라인에 넣으면
L4(글줄 기반 2D 곡면) 가 **다른 모델** 로 그 잔여 휨을 잡는다 — 그래서 더 깨끗해 보인다.

재현: 합성 장면(높이장 페이지 + 평면 배경) 을 세 카메라 위치에서 찍어 L5 로 편다. 그 출력의
글줄 곧기(bow) 를 재고, 같은 출력을 글줄 기반 2D dewarp(L4) 에 다시 넣어 bow 를 다시 잰다.
정답(평평한 페이지) 의 bow 도 같이 재어 '얼마나 남았는가' 를 잰다.

  PYTHONPATH=. .venv/bin/python scripts/residual_probe.py
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan.multiview import multiview_dewarp                    # noqa: E402
from docscan.dewarp import dewarp_surface, straightness           # noqa: E402
from docscan.preprocess import scan_binarize                       # noqa: E402
from docscan.geometry import order_points, warp                    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from parallax_meter_probe import render                            # noqa: E402


def bow(img) -> float | None:
    b = scan_binarize(img)
    s = straightness(b)
    return s["bow"]


def main():
    out_dir = os.path.join(ROOT, ".tmp")
    os.makedirs(out_dir, exist_ok=True)

    # 세 뷰: 0 / 8 / 16 mm baseline
    views = [render(12.0, ty) for ty in (0.0, 8.0, 16.0)]
    frames = [v[0] for v in views]
    quads = [order_points(v[1].astype(np.float32)) for v in views]
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(out_dir, f"res_in_{i}.png"), f)

    res, info, _ = multiview_dewarp(frames, 0, quads[0], return_maps=True)
    if res is None:
        print("multiview 거부:", info)
        return
    cv2.imwrite(os.path.join(out_dir, "res_l5.png"), res)

    flat = render_page_flat()
    cv2.imwrite(os.path.join(out_dir, "res_gt.png"), flat)

    # 비교 기준: 같은 입력을 L1(원근) 로만 편 경우
    l1, _ = warp(frames[0], quads[0])
    cv2.imwrite(os.path.join(out_dir, "res_l1.png"), l1)
    b_l1 = bow(l1)

    b_l5 = bow(res)
    b_gt = bow(flat)

    # 같은 출력을 글줄 기반 2D dewarp(L4) 에 넣는다 = "다시 갤러리에서 불러오기"
    again, dinfo, _ = dewarp_surface(res, return_maps=True)
    cv2.imwrite(os.path.join(out_dir, "res_l5_l4.png"), again)
    b_l4 = bow(again)

    print("L5 정보:", {k: v for k, v in info.items() if k in
                     ("frames", "tracks", "parallax", "ba_rms", "strain", "aspect", "corner_fit")})
    print(f"bow  정답(평평)   {b_gt if b_gt is None else round(b_gt, 4)}")
    print(f"bow  L1 (원근만)   {b_l1 if b_l1 is None else round(b_l1, 4)}")
    print(f"bow  L5 출력      {b_l5 if b_l5 is None else round(b_l5, 4)}")
    print(f"bow  L5→L4 재처리 {b_l4 if b_l4 is None else round(b_l4, 4)}")
    print(f"L4 적용 여부: {dinfo.get('applied')}  라인 {dinfo.get('n_lines')}  "
          f"최대 변위 {dinfo.get('max_delta')}")
    json.dump({"info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in info.items()},
               "bow_gt": b_gt, "bow_l1": b_l1, "bow_l5": b_l5, "bow_l5_l4": b_l4,
               "l4": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                      for k, v in dinfo.items()}},
              open(os.path.join(out_dir, "residual_probe.json"), "w"), ensure_ascii=False, indent=1)


def render_page_flat():
    from make_synth_bookwarp import render_page
    page = render_page(3)
    return cv2.resize(page, (700, int(700 * page.shape[0] / page.shape[1])), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    main()
