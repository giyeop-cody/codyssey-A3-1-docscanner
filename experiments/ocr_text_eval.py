"""(34차) 후처리가 글자를 지우는지 OCR 로 잰다 (평가 전용: tesseract 가 있어야 하고 파이프라인은 쓰지 않는다).

기준 글은 DocUNet 정답 스캔(data/pairs/docunet/scan/<쪽>.png)을 OCR 한 단어들이다. 같은 단어 묶음(다중집합)에
대해 '펴진 영상(후처리 전)' 과 '후처리 결과' 의 단어 재현율을 잰다. 후처리는 펴진 영상보다 재현율을 떨어뜨리면 안 된다.
영문 쪽만 쓴다 (정답 OCR 의 영문 단어가 MIN_WORDS 미만이면 건너뛴다). 글자 배치·자르기와 무관하게 단어 묶음으로 잰다.

  python experiments/ocr_text_eval.py <입력 폴더> <id,...>     # <id>_w.png (+ <id>_pm.png) 를 후처리해 잰다
"""
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
PAIRS = os.path.join(os.path.dirname(__file__), "..", "data", "pairs", "docunet")
CACHE = os.path.join(os.path.dirname(__file__), "..", "output", "ocr_cache.json")
MIN_WORDS = 60
TIMEOUT = 90     # 잡음이 많은 이진 영상에서 tesseract 가 수 분 걸린다: 넘으면 빈 결과(재현율 0)


def ocr_words(img: np.ndarray, scale: float = 2.0) -> list[str]:
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        cv2.imwrite(f.name, img)
        try:
            txt = subprocess.run(["tesseract", f.name, "-", "-l", "eng", "--psm", "3"], capture_output=True, text=True,
                                 timeout=TIMEOUT, env=dict(os.environ, OMP_THREAD_LIMIT="1")).stdout
        except subprocess.TimeoutExpired:
            return []
    return [w for w in re.findall(r"[a-z]{3,}", txt.lower())]


def recall(ref: list[str], got: list[str]) -> float:
    r, g = collections.Counter(ref), collections.Counter(got)
    return sum(min(c, g[w]) for w, c in r.items()) / max(1, sum(r.values()))


def _cache():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def ref_words(page: str) -> list[str]:
    c = _cache()
    if page not in c:
        gt = cv2.imread(os.path.join(PAIRS, "scan", f"{page}.png"))
        s = 1600 / max(gt.shape[:2]) * 2
        c[page] = ocr_words(gt, s)
        json.dump(c, open(CACHE, "w"))
    return c[page]


def main():
    """설정(JSON 목록: enhance 모듈 상수 덮어쓰기)마다 clean 의 재현율을 잰다. 펴진 영상 OCR 은 캐시한다."""
    from docscan import enhance as E
    src, ids = sys.argv[1], sys.argv[2].split(",")
    cfgs = json.loads(sys.argv[3]) if len(sys.argv) > 3 else [{}]
    base = {k: getattr(E, k) for c in cfgs for k in c}
    rows = []
    for k in ids:
        ref = ref_words(k.split("_")[0])
        if len(ref) < MIN_WORDS:
            continue
        w = cv2.imread(os.path.join(src, f"{k}_w.png"))
        pm = cv2.imread(os.path.join(src, f"{k}_pm.png"), 0)
        pm = None if pm is None else (pm > 0).astype(np.uint8)
        c = _cache()
        key = f"warped:{src}:{k}"
        if key not in c:
            c[key] = ocr_words(w)
            json.dump(c, open(CACHE, "w"))
        row = [k, recall(ref, c[key])]
        for cfg in cfgs:
            for a_, v in base.items():
                setattr(E, a_, v)
            for a_, v in cfg.items():
                setattr(E, a_, v)
            out, b_, info = E.enhance(w, paper_mask=pm)
            row.append(recall(ref, ocr_words(out)))
        rows.append(row)
        print(k, f"ref {len(ref)}", " ".join(f"{v:.3f}" for v in row[1:]), flush=True)
    if rows:
        a_ = np.array([r[1:] for r in rows])
        print("mean (warped, cfgs...)", " ".join(f"{v:.3f}" for v in a_.mean(0)))


if __name__ == "__main__":
    main()
