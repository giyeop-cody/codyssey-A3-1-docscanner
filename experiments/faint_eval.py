"""(22차) 옅은 색·옅은 명도 보존 평가: 정답을 아는 합성 페이지로 후처리가 옅은 내용을 얼마나 지우는지 잰다.

페이지: 흰 종이 위 검은 글씨 + 옅은 내용 (형광펜, 옅은 색 면 작은/큰, 옅은 회색 표 칸, 연필 글씨, 옅은 색 글씨,
경계가 무른 메모지 색) 에 조명 기울기와 그림자를 곱한다. 반사율(종이 = 1)의 정답 = 내용의 배율 그대로.

지표 (영역마다, 글자 획 제외):
  보존율 = (1 - 결과) / (1 - 정답) 의 평균 (채널 중 정답이 가장 어두운 채널). 1 = 그대로, 0 = 하얗게 지워짐
  ΔE = Lab 색 차이 (결과 vs 정답)
  종이 = 빈 종이 영역 평균 밝기 (255 에 가까워야 함: 그림자가 남지 않아야)

출력: results/faint_eval.csv, results/figures/faint_eval.jpg, 그리고 Kotlin 비교용 장면 (scratch 폴더, 인자로 줄 때)
사용: python experiments/faint_eval.py [장면_저장_폴더]
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import FIGURES, RESULTS  # noqa: E402
from docscan.enhance import enhance  # noqa: E402

H, W = 1400, 1000
FONT = cv2.FONT_HERSHEY_SIMPLEX

# (이름, 종류, 사각형 x0 y0 x1 y1, BGR 배율, 경계선)
ITEMS = [
    ("highlighter", "rect", (90, 255, 690, 297), (0.55, 0.97, 1.00), False),
    ("pink_small", "rect", (720, 160, 900, 280), (0.88, 0.84, 1.00), True),
    ("blue_large", "rect", (90, 380, 640, 700), (1.00, 0.93, 0.82), True),
    ("gray_cell", "rect", (90, 760, 560, 880), (0.90, 0.90, 0.90), True),
    ("gray_cell_light", "rect", (560, 760, 910, 880), (0.95, 0.95, 0.95), True),
    ("sticky_soft", "soft", (680, 400, 940, 680), (0.72, 0.90, 1.00), False),
    ("yellow_large_soft", "soft", (90, 960, 600, 1180), (0.70, 0.96, 1.00), False),
    ("pencil_text", "text", (90, 1240, 900, 1290), (0.72, 0.72, 0.72), False),
    ("green_text", "text", (90, 1320, 900, 1370), (0.70, 0.90, 0.72), False),
]


def page(rng):
    refl = np.ones((H, W, 3), np.float32)
    masks, textm = {}, np.zeros((H, W), bool)
    for name, kind, (x0, y0, x1, y1), col, line in ITEMS:
        m = np.zeros((H, W), np.float32)
        if kind == "rect":
            m[y0:y1, x0:x1] = 1
        elif kind == "soft":   # 경계가 무른 면 (번진 색, 사진의 옅은 하늘)
            m[y0:y1, x0:x1] = 1
            m = cv2.GaussianBlur(m, (0, 0), 12)
        elif kind == "text":
            t = np.zeros((H, W), np.uint8)
            cv2.putText(t, "faint pencil note 0123 abc" if "pencil" in name else "pale green remark xyz 456",
                        (x0, y1 - 12), FONT, 1.3, 255, 2, cv2.LINE_AA)
            m = t.astype(np.float32) / 255
        refl *= 1 - m[..., None] * (1 - np.array(col, np.float32))
        if line:
            cv2.rectangle(refl, (x0, y0), (x1 - 1, y1 - 1), (0.25, 0.25, 0.25), 2)
        core = m > 0.95 if kind != "text" else m > 0.6
        if kind != "text":
            core = cv2.erode(core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        masks[name] = core
    # 검은 글씨 (형광펜 줄 위, 파란 면 안, 회색 칸 안, 그 외 본문)
    for y in list(range(110, 240, 45)) + [287] + list(range(440, 680, 45)) + [835] + list(range(1010, 1170, 50)):
        t = np.zeros((H, W), np.uint8)
        x0 = 100 if y != 835 else 110
        cv2.putText(t, "The quick brown fox 2024 docs", (x0, y), FONT, 1.0, 255, 2, cv2.LINE_AA)
        a = t.astype(np.float32)[..., None] / 255
        refl = refl * (1 - a) + 0.08 * a
        textm |= cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0
    for k in masks:
        masks[k] &= ~textm
    paper = np.ones((H, W), bool)
    for name, kind, (x0, y0, x1, y1), *_ in ITEMS:
        paper[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
    paper &= ~textm
    masks["paper"] = paper
    # 조명: 왼쪽 위가 어두운 기울기 + 오른쪽 아래의 부드러운 그림자 (색이 약간 푸름)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 0.62 + 0.38 * (0.5 * xx / W + 0.5 * yy / H)
    sh = np.exp(-(((xx - 820) / 260) ** 2 + ((yy - 1150) / 300) ** 2))
    light3 = np.stack([light * (1 - 0.30 * sh), light * (1 - 0.33 * sh), light * (1 - 0.36 * sh)], 2)
    img = 255 * 0.93 * refl * light3
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 1.8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), refl, masks


def measure(out, refl, masks):
    lab_o = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_t = cv2.cvtColor((np.clip(refl, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_o[..., 0] *= 100 / 255
    lab_t[..., 0] *= 100 / 255
    row = {}
    for name, m in masks.items():
        if name == "paper":
            row["paper"] = round(float(out[m].mean()), 1)
            continue
        t = refl[m]
        c = int(np.argmin(t.mean(axis=0)))   # 정답이 가장 어두운 채널
        o = out[m][:, c].astype(np.float32) / 255
        row[f"{name}_keep"] = round(float(np.mean(1 - o) / max(np.mean(1 - t[:, c]), 1e-3)), 2)
        row[f"{name}_dE"] = round(float(np.linalg.norm(lab_o[m] - lab_t[m], axis=1).mean()), 1)
    return row


def main(save=None):
    rng = np.random.default_rng(13)
    img, refl, masks = page(rng)
    if save:
        os.makedirs(save, exist_ok=True)
        cv2.imwrite(os.path.join(save, "page.png"), img)
        np.save(os.path.join(save, "refl.npy"), refl)
        np.savez_compressed(os.path.join(save, "masks.npz"), **masks)
    out, binary, info = enhance(img, crop=False)
    row = {"impl": "python", **measure(out, refl, masks)}
    rows = [row]
    if save and os.path.exists(os.path.join(save, "kotlin.png")):
        rows.append({"impl": "kotlin", **measure(cv2.imread(os.path.join(save, "kotlin.png")), refl, masks)})
    for r in rows:
        print(r)
    with open(os.path.join(RESULTS, "faint_eval.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    tiles = [img, (np.clip(refl, 0, 1) * 255).astype(np.uint8), out]
    if len(rows) > 1:
        tiles.append(cv2.imread(os.path.join(save, "kotlin.png")))
    names = ["input", "truth", "python", "kotlin"]
    tiles = [cv2.putText(t.copy(), names[i], (20, 60), FONT, 2, (0, 0, 255), 3) for i, t in enumerate(tiles)]
    cv2.imwrite(os.path.join(FIGURES, "faint_eval.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.45, fy=0.45),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
