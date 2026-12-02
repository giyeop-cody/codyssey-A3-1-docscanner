"""표준 테스트셋 20장을 내려받아 data/images/cv19_XX.png 로 저장한다.

    python scripts/fetch_images.py                 # 미션 문서의 공개 URL 에서 내려받기
    python scripts/fetch_images.py --zip 경로.zip  # LMS 에서 받은 cv19_test_images.zip 사용

파일명 대응은 data/original_names.csv 에 있다 (원본 한글 파일명 -> cv19_XX).
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import unicodedata
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://download.codyssey.kr/cv19_test_images.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="이미 받은 zip 경로")
    args = ap.parse_args()
    if args.zip:
        data = open(args.zip, "rb").read()
    else:
        print("downloading", URL)
        with urllib.request.urlopen(URL, timeout=120) as r:
            data = r.read()
    names = {}
    with open(os.path.join(ROOT, "data", "original_names.csv"), encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            names[unicodedata.normalize("NFC", row["original_filename"])] = row["id"]
    out_dir = os.path.join(ROOT, "data", "images")
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            for cand in (base, base.encode("cp437", "ignore").decode("utf-8", "ignore")):
                key = names.get(unicodedata.normalize("NFC", cand))
                if key:
                    with open(os.path.join(out_dir, f"{key}.png"), "wb") as fp:
                        fp.write(z.read(info))
                    n += 1
                    break
    print(f"{n}/20 images -> {out_dir}")
    if n != 20:
        print("일부 파일명이 맞지 않습니다. data/original_names.csv 를 확인하세요.")


if __name__ == "__main__":
    main()
