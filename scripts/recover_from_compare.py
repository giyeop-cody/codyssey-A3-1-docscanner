#!/usr/bin/env python3
"""results/compare/*.jpg (원본 | 결과 비교 그림) 에서 왼쪽 '원본' 만 잘라 복구한다.

원본 테스트 이미지(data/images, 48MB)는 저작권과 용량 때문에 저장소에 없고, 내려받는 서버
(download.codyssey.kr, vision.cs.stonybrook.edu) 는 이 작업 환경에서 막혀 있다. 비교 그림의 왼쪽
절반은 원본 사진이므로 그것을 잘라 내면 파이프라인(작업 해상도 1000px) 을 재현하기에 충분하다.

    python3 scripts/recover_from_compare.py            # results/compare/**.jpg -> data/images_recovered/<id>.png
"""
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "images_recovered")


def content_box(im: np.ndarray):
    """헤더 글자 줄과 흰 여백을 떼고 실제 사진 영역을 찾는다.

    헤더는 글자뿐이라 한 줄에서 비-white 픽셀이 몇 개 안 된다. 사진 줄은 절반 이상이 비-white다.
    """
    h, w = im.shape[:2]
    frac = (im.min(axis=2) < 245).mean(axis=1)
    rows = np.where(frac > 0.5)[0]
    if len(rows) == 0:
        return None
    return rows.min(), rows.max()


def split_x(im: np.ndarray) -> int:
    """두 사진 사이의 밝은 세로 간격을 찾는다. 없으면 절반.

    간격은 순백이 아니라 밝은 회색(JPEG 압축) 인 경우가 있어 min>200 으로 본다.
    사진 안의 밝은 세로줄과 구분하기 위해 '전 높이가 밝은 줄' 중 가운데에 가장 가까운
    것을 고르고, 왼쪽 사진이 오른쪽보다 너무 좁지 않은지(>=15%) 확인한다.
    """
    h, w = im.shape[:2]
    light = (im.min(axis=2) > 200).all(axis=0)
    runs, s = [], None
    for i in range(w):
        if light[i]:
            if s is None:
                s = i
        elif s is not None:
            runs.append((s, i - 1))
            s = None
    if s is not None:
        runs.append((s, w - 1))
    cand = [(a, b) for a, b in runs if 3 <= b - a + 1 <= 60 and (a + b) / 2 <= 0.75 * w]
    if not cand:
        return w // 2
    a, b = min(cand, key=lambda r: abs((r[0] + r[1]) / 2 - w / 2))
    if a < 0.15 * w:            # 너무 왼쪽이면 사진 안의 밝은 줄일 가능성이 크다 -> 다음 후보
        rest = [r for r in cand if r[0] >= 0.15 * w]
        if rest:
            a, b = min(rest, key=lambda r: abs((r[0] + r[1]) / 2 - w / 2))
    return a


def strip_red(im: np.ndarray) -> np.ndarray:
    """compare 그림에 그려진 빨간 감지 사각형을 지운다.

    빨간 선은 검출 결과이므로 그대로 두면 L0 윤곽선이 프레임 경계를 '종이' 로 착각한다.
    선 두께(900px 에서 약 5px) 만큼 마스크를 확장한 뒤 주변색으로 채운다.
    """
    b, g, r = im[:, :, 0].astype(int), im[:, :, 1].astype(int), im[:, :, 2].astype(int)
    red = ((r > 130) & (g < 115) & (b < 115) & (r - np.maximum(g, b) > 60)).astype(np.uint8)
    if not red.any():
        return im
    red = cv2.dilate(red, np.ones((5, 5), np.uint8), iterations=1)
    return cv2.inpaint(im, red, 4, cv2.INPAINT_TELEA)


def trim_white(im: np.ndarray, thr: int = 248) -> np.ndarray:
    """복구 결과 가장자리에 남은 순백 여백(비교 그림의 간격)을 잘라낸다.

    남기면 '사진 | 흰 띠' 경계가 L0 윤곽선에 잡혀 종이로 오인된다 (7_2).
    """
    nonwhite = (im.min(axis=2) < thr)
    rows = np.where(nonwhite.any(axis=1))[0]
    cols = np.where(nonwhite.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return im
    return im[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def main():
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "compare", "*", "*.jpg"))):
        dataset = os.path.basename(os.path.dirname(p))
        name = os.path.splitext(os.path.basename(p))[0]
        im = cv2.imread(p)
        if im is None:
            continue
        x = split_x(im)
        box = content_box(im[:, :x])
        if box is None:
            continue
        y0, y1 = int(box[0]), int(box[1]) + 1
        left = strip_red(im[y0:y1, :x])
        # 빨간 선을 지운 자리는 부드러운 띠가 남아 이미지 테두리가 '종이' 처럼 보인다.
        # 테두리 8px 를 잘라 그 인공 엣지를 없앤다.
        left = left[8:-8, 8:-8]
        left = trim_white(left)
        if left.size == 0:
            continue
        out = os.path.join(OUT, f"{dataset}_{name}.png")
        cv2.imwrite(out, left)
        n += 1
    print(f"{n} originals -> {OUT}")


if __name__ == "__main__":
    main()
