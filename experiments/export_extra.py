"""(10차) DocUNet 130장 + page_dewarp 15장의 결과 이미지를 저장한다.

이미지마다 한 장: 입력(빨강 = 검출 사각형, 작게) | 펴진 결과(warped) | 후처리 결과(clean).
출력: output/extra/{dewarp,docunet}/<id>.jpg (높이 900px), output/extra/index.csv
원본 사진(data/extra)은 라이선스 때문에 저장소에 올리지 않는다. 여기 저장하는 것은 줄인 결과물이다.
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

from docscan.pipeline import scan  # noqa: E402

H = 900
OUT = os.path.join(ROOT, "output", "extra")


def fit(img, h):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def label(img, text):
    img = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(img, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 160), 2)
    return img


rows = []
for ds in ("dewarp", "docunet"):
    os.makedirs(os.path.join(OUT, ds), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "extra", ds, "*"))):
        img = cv2.imread(f)
        if img is None:
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        res = scan(img, 2)
        vis = img.copy()
        if res.quad is not None:
            t = max(3, img.shape[0] // 250)
            cv2.polylines(vis, [np.asarray(res.quad, np.int32)], True, (0, 0, 255), t)
        parts = [label(fit(vis, H // 2), "input + quad")]
        d = res.dewarp_info or {}
        if res.warped is not None:
            parts.append(label(fit(res.warped, H), "warped (text dewarp %s)" % ("on" if d.get("accepted") else "off")))
        if res.clean is not None:
            parts.append(label(fit(res.clean, H), "clean"))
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
