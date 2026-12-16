"""(10차) 원본과 최종 결과를 나란히 저장한다: 표준 20장, page_dewarp 15장, DocUNet 130장.

이미지마다 한 장: 원본(빨강 = 검출 사각형) | 최종 결과(펴기 + 후처리, clean). 높이 900px.
출력: results/compare/{cv19,dewarp,docunet}/<id>.jpg, results/compare/index.csv
원본 사진 파일 자체(data/images, data/extra)는 올리지 않는다. 여기에는 줄인 비교 이미지만 저장한다.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.multi import scan_panels, split_panels  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

H = 900
OUT = os.path.join(ROOT, "results", "compare")
SETS = [("cv19", os.path.join(ROOT, "data", "images", "*.png")),
        ("dewarp", os.path.join(ROOT, "data", "extra", "dewarp", "*")),
        ("docunet", os.path.join(ROOT, "data", "extra", "docunet", "*"))]


def fit(img, h):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def label(img, text):
    img = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 160), 2)
    return img


rows = []
for ds, pattern in SETS:
    os.makedirs(os.path.join(OUT, ds), exist_ok=True)
    for f in sorted(glob.glob(pattern)):
        img = cv2.imread(f)
        if img is None:
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        res = scan(img, 2)
        vis = img.copy()
        if res.quad is not None:
            t = max(3, img.shape[0] // 250)
            cv2.polylines(vis, [np.asarray(res.quad, np.int32)], True, (0, 0, 255), t)
        d = res.dewarp_info or {}
        parts = [label(fit(vis, H), "original (red = detected quad)")]
        if len(split_panels(img)) > 1:
            # 콜라주(cv19_20): 패널마다 따로 처리한 최종 결과를 패널 위치 순서로 2줄에 놓는다
            vis = img.copy()
            finals = []
            for (x0, y0, x1, y1), r in scan_panels(img, level=3):
                cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 3)
                if r.quad is not None:
                    cv2.polylines(vis, [(np.asarray(r.quad, np.float32) + [x0, y0]).astype(np.int32)], True,
                                  (0, 0, 255) if r.valid else (0, 200, 255), 3)
                if r.clean is not None:
                    finals.append(fit(r.clean, H // 2 - 4))
            parts = [label(fit(vis, H), "original (magenta = panel, red = quad, orange = gate fail)")]
            top, bot = finals[0::2], finals[1::2]          # scan_panels 는 열 순서로 위·아래를 번갈아 낸다
            rw = max(sum(f.shape[1] + 6 for f in top), sum(f.shape[1] + 6 for f in bot))
            rowimg = lambda fs: cv2.copyMakeBorder(np.hstack([cv2.copyMakeBorder(f, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for f in fs]), 0, 8, 0, rw - sum(f.shape[1] + 6 for f in fs), cv2.BORDER_CONSTANT, value=(255, 255, 255))
            parts.append(label(np.vstack([rowimg(top), rowimg(bot)]), "final per panel"))
        elif res.clean is not None:
            parts.append(label(fit(res.clean, H), "final (text dewarp %s)" % ("on" if d.get("accepted") else "off")))
        hm = max(p.shape[0] for p in parts)
        parts = [cv2.copyMakeBorder(p, 0, hm - p.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for p in parts]
        cv2.imwrite(os.path.join(OUT, ds, stem + ".jpg"), np.hstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 80])
        info = res.enhance_info
        rows.append(dict(dataset=ds, image=stem, stage=res.stage, valid=res.valid,
                         text_dewarp=bool(d.get("accepted")), cv_gain=d.get("cv_gain"),
                         types="|".join(info.types) if info else "", notes=" / ".join(info.notes) if info else ""))
        print(ds, stem, res.stage, flush=True)
with open(os.path.join(OUT, "index.csv"), "w", newline="", encoding="utf-8") as fp:
    w = csv.DictWriter(fp, list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
