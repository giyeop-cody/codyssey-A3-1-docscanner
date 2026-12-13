"""(24차) 명도 단계(스텝 웨지) 보존 평가: 검정 → 회색 단계 → 흰색 띠가 후처리 뒤에도 단계로 남는가.

장면: 흰 종이 + 본문 글씨 + 명도 단계 띠 (반사율 STEPS) + 그 아래 연속 그라데이션 띠.
변형: 띠 크기 (large = 페이지 폭, small = 작은 띠), 단계 사이 경계선 유무, 조명 (flat / shadow).
지표 (단계마다, 가장자리 제외):
  결과 반사율 (출력 / 종이 출력), 정답과의 차, 단조성 (옆 단계보다 밝아야 함), 합쳐진 단계 수 (옆과 차 < 0.02)
  그라데이션: 정답과의 평균 절대 오차, 단조 위반 비율
사용: python experiments/wedge_eval.py [장면_저장_폴더]   (폴더에 kotlin_<장면>.png 가 있으면 함께 잰다)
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
STEPS = [0.04, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]


def scene(size: str, border: bool, light: str, rng):
    refl = np.ones((H, W), np.float32)
    if size == "large":
        x0, x1, y0, y1, gy0, gy1 = 70, 930, 420, 600, 660, 760
    else:
        x0, x1, y0, y1, gy0, gy1 = 300, 700, 520, 570, 600, 640
    edges = np.linspace(x0, x1, len(STEPS) + 1).round().astype(int)
    boxes = []
    for i, r in enumerate(STEPS):
        refl[y0:y1, edges[i]:edges[i + 1]] = r
        boxes.append((edges[i], y0, edges[i + 1], y1))
    if border:
        for e in edges:
            cv2.line(refl, (int(e), y0), (int(e), y1 - 1), 0.1, 2)
        cv2.rectangle(refl, (x0, y0), (x1 - 1, y1 - 1), 0.1, 2)
    ramp = np.linspace(0.04, 1.0, x1 - x0, dtype=np.float32)
    refl[gy0:gy1, x0:x1] = ramp[None, :]
    textm = np.zeros((H, W), bool)
    for y in list(range(110, 380, 45)) + list(range(820, 1330, 45)):
        t = np.zeros((H, W), np.uint8)
        cv2.putText(t, "The quick brown fox 2024 docs scan", (80, y), FONT, 1.0, 255, 2, cv2.LINE_AA)
        a = t.astype(np.float32) / 255
        refl = refl * (1 - a) + 0.08 * a
        textm |= cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0
    paper = np.zeros((H, W), bool)
    paper[30:80, 80:900] = True
    paper[1350:1390, 80:900] = True
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if light == "flat":
        lt = np.full((H, W), 0.92, np.float32)
    else:   # 왼쪽 위가 어두운 기울기 + 띠에 걸친 부드러운 그림자
        lt = (0.62 + 0.38 * (0.5 * xx / W + 0.5 * yy / H)) * (1 - 0.35 * np.exp(-(((xx - 650) / 300) ** 2 + ((yy - 560) / 260) ** 2)))
    img = 255 * 0.93 * refl[..., None] * lt[..., None] * np.array([1.0, 0.99, 0.97], np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 1.8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), boxes, (x0, x1, gy0, gy1), paper


def measure(out, boxes, ramp_box, paper):
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pw = float(np.median(g[paper]))
    vals = []
    for (a, b, c, d) in boxes:
        m = max(4, (c - a) // 5)
        vals.append(float(np.median(g[b + m:d - m, a + m:c - m])) / max(pw, 1))
    vals = np.array(vals)
    err = np.abs(vals - np.array(STEPS))
    diffs = np.diff(vals)
    merged = int((diffs < 0.02).sum())        # 더 밝은 쪽이 0.02 이상 밝지 않으면 단계가 사라진 것
    x0, x1, gy0, gy1 = ramp_box
    prof = np.median(g[gy0 + 15:gy1 - 15, x0 + 3:x1 - 3], axis=0) / max(pw, 1)
    truth = np.linspace(0.04, 1.0, x1 - x0, dtype=np.float32)[3:-3]
    ps = cv2.blur(prof[None, :], (9, 1))[0]
    return dict(paper=round(pw, 1), steps=[round(v, 2) for v in vals], max_err=round(float(err.max()), 3),
                mean_err=round(float(err.mean()), 3), merged=merged,
                ramp_mae=round(float(np.abs(prof - truth).mean()), 3),
                ramp_nonmono=round(float((np.diff(ps[::8]) < -0.005).mean()), 3))


def main(save=None):
    rng = np.random.default_rng(24)
    rows, tiles = [], []
    for size in ("large", "small"):
        for border in (False, True):
            for light in ("flat", "shadow"):
                name = f"{size}_{'border' if border else 'plain'}_{light}"
                img, boxes, rb, paper = scene(size, border, light, rng)
                out, _, info = enhance(img, crop=False)
                r = measure(out, boxes, rb, paper)
                rows.append(dict(scene=name, impl="python", **r))
                print(name, "python", r)
                if save:
                    os.makedirs(save, exist_ok=True)
                    cv2.imwrite(os.path.join(save, f"{name}.png"), img)
                    kp = os.path.join(save, f"kotlin_{name}.png")
                    if os.path.exists(kp):
                        rk = measure(cv2.imread(kp), boxes, rb, paper)
                        rows.append(dict(scene=name, impl="kotlin", **rk))
                        print(name, "kotlin", rk)
                if size == "large" and not border:
                    cut = slice(380, 800)
                    t = [img[cut], out[cut]]
                    tiles.append(np.vstack([cv2.putText(x.copy(), f"{name} {k}", (10, 30), FONT, 0.9, (0, 0, 255), 2)
                                            for x, k in zip(t, ("input", "python"))]))
    with open(os.path.join(RESULTS, "wedge_eval.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    cv2.imwrite(os.path.join(FIGURES, "wedge_eval.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.6, fy=0.6),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
