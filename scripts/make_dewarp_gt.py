#!/usr/bin/env python3
"""평탄화 정답 130장을 만든다: AI 로 만든 평평한 페이지 -> 알고 있는 변환으로 휘게 한다.

실제 사진(DocUNet 130장)의 평탄화 정답은 같은 페이지의 평평한 스캔본이 있어야 하는데 구할 수 없다.
그래서 **평평한 페이지를 먼저 만들고** 그것을 알고 있는 변환으로 휘게 한다. 그러면
  - 사진 속 종이 네 꼭짓점(윤곽 정답)과
  - 휘기 전의 평평한 페이지(평탄화 정답)
이 모두 정확하다. 페이지 그림은 generate_image 로 만든 다양한 문서(논문·명세서·잡지·편지·영수증·슬라이드)
를 쓰므로, 글자 줄 간격·표·사진이 섞인 실제 문서처럼 보인다.

    python3 scripts/make_dewarp_gt.py                # data/dewarp_gt_130/ 에 130장
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_synth_bookwarp as B  # noqa: E402  (같은 휨·배경 함수를 쓴다)

OUT = os.path.join(ROOT, "data", "dewarp_gt_130")
PAGES = os.path.join(ROOT, "data", "flat_pages")


def load_page(path: str) -> np.ndarray:
    im = cv2.imread(path)
    return cv2.resize(im, (B.W, B.H), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=130)
    a = ap.parse_args()
    pages = sorted(os.path.join(PAGES, f) for f in os.listdir(PAGES) if f.endswith(".png"))
    if not pages:
        raise SystemExit(f"no flat pages in {PAGES}")
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))

    rng = np.random.default_rng(20261211)
    index = {}
    for i in range(a.n):
        page = load_page(pages[i % len(pages)])
        amp = float(rng.uniform(18, 46))
        amp_y = float(rng.uniform(10, 40))
        curved = B.curl(page, amp, amp_y)
        photo, quad = B.compose(curved, seed=i)
        name = f"sample_{i:03d}"
        cv2.imwrite(os.path.join(OUT, name + ".png"), photo)
        cv2.imwrite(os.path.join(OUT, name + "_gt.png"), page)
        index[name] = {"page": os.path.basename(pages[i % len(pages)]),
                       "amp": [round(amp, 1), round(amp_y, 1)],
                       "quad": np.round(quad, 2).tolist()}
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{a.n}", flush=True)
    json.dump({"_comment": "평평한 페이지(AI 생성)를 알고 있는 변환으로 휘게 한 130장. "
                           "quad = 사진 속 종이 꼭짓점(작업 좌표 아님, 사진 좌표).",
               "pages": index}, open(os.path.join(OUT, "index.json"), "w"), indent=1)
    print(f"-> {OUT}  {a.n} samples from {len(pages)} pages")


if __name__ == "__main__":
    main()
