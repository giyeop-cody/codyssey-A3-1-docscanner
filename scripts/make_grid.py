#!/usr/bin/env python3
"""비전 라벨링용 격자 이미지를 만든다 (작업 좌표 = 긴 변 1000px).

    python3 scripts/make_grid.py 10_1 14_2 ...        # .tmp/grid/<name>.jpg
    python3 scripts/make_grid.py --pair 10_1 14_2     # 두 장을 나란히 (좌표 눈금 그대로)
"""
import os
import sys

import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(ROOT, "data", "images_recovered")
OUT = os.path.join(ROOT, ".tmp", "grid")


def top_quad(name: str):
    """현재 파이프라인의 최상위 후보 (비교용, 초록)."""
    sys.path.insert(0, ROOT)
    from docscan.pipeline import detect_quad
    q, stage, sup, valid, reason, steps, cands = detect_quad(load(name))
    if q is None and cands:
        q = cands[0].quad
    return None if q is None else np.asarray(q, np.float64), stage, sup, valid


def load(name: str):
    """docunet_<name>.png (compare 에서 복구, 900px) 을 긴 변 1000 작업 좌표로 올린다."""
    im = cv2.imread(os.path.join(REC, f"docunet_{name}.png"))
    if im is None:
        raise SystemExit(f"no recovered image: {name}")
    h, w = im.shape[:2]
    k = 1000.0 / max(h, w)
    return cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_CUBIC)


def draw_grid(im: np.ndarray, step: int = 50) -> np.ndarray:
    h, w = im.shape[:2]
    out = im.copy()
    for x in range(0, w, step):
        c = (0, 255, 255) if x % 100 == 0 else (0, 180, 180)
        cv2.line(out, (x, 0), (x, h - 1), c, 1)
        if x % 100 == 0:
            cv2.putText(out, str(x), (x + 2, 14), 0, 0.4, (0, 0, 0), 3)
            cv2.putText(out, str(x), (x + 2, 14), 0, 0.4, (0, 255, 255), 1)
    for y in range(0, h, step):
        c = (0, 255, 255) if y % 100 == 0 else (0, 180, 180)
        cv2.line(out, (0, y), (w - 1, y), c, 1)
        if y % 100 == 0:
            cv2.putText(out, str(y), (2, y + 14), 0, 0.4, (0, 0, 0), 3)
            cv2.putText(out, str(y), (2, y + 14), 0, 0.4, (0, 255, 255), 1)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    if args and args[0] == "--pair":
        pair = args[1:3]
        ims = []
        for n in pair:
            im = draw_grid(load(n))
            q, stage, sup, valid = top_quad(n)
            if q is not None:
                cv2.polylines(im, [np.round(q).astype(np.int32)], True, (0, 255, 0), 2)
                cv2.putText(im, f"cur {stage} q={sup:.2f} valid={valid}", (6, im.shape[0] - 10),
                            0, 0.5, (0, 0, 0), 4)
                cv2.putText(im, f"cur {stage} q={sup:.2f} valid={valid}", (6, im.shape[0] - 10),
                            0, 0.5, (0, 255, 0), 1)
            ims.append(im)
        hh = max(i.shape[0] for i in ims)
        ims = [cv2.copyMakeBorder(i, 0, hh - i.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
        out = np.hstack(ims)
        p = os.path.join(OUT, f"pair_{pair[0]}_{pair[1]}.jpg")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p, out.shape)
        return
    for n in args:
        im = draw_grid(load(n))
        q, stage, sup, valid = top_quad(n)
        if q is not None:
            cv2.polylines(im, [np.round(q).astype(np.int32)], True, (0, 255, 0), 2)
        p = os.path.join(OUT, f"{n}.jpg")
        cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p, im.shape)


if __name__ == "__main__":
    main()
