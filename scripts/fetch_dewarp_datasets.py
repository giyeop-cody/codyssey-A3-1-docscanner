#!/usr/bin/env python3
"""문서 평탄화(dewarp)·문서 분할 정답 데이터를 내려받는다.

    python3 scripts/fetch_dewarp_datasets.py              # 둘 다
    python3 scripts/fetch_dewarp_datasets.py --dewarpnet  # 평탄화 GT 4쌍만
    python3 scripts/fetch_dewarp_datasets.py --docbank 40 # DocBank 40쪽만

1) DewarpNet(github.com/cvlab-stonybrook/DewarpNet, MIT) eval/inp + eval/uw
   - inp : 휘어진/기울어진 문서 사진 4장 (DocUNet 벤치마크 원본과 같은 1_1, 4_2, 13_2, 14_2)
   - uw  : 그 사진의 '평탄화 정답' 4장.  -> data/extra/dewarpnet/{inp,uw}/
   사진과 정답이 1:1 로 짝이므로 **실제 사진에 대한 dewarp GT** 로 쓸 수 있다.

2) DocBank(github.com/doc-analysis/DocBank, Apache-2.0) DocBank_samples
   - <id>_ori.jpg : 문서 페이지 원본 (LaTeX 로 렌더한 페이지)
   - <id>_ann.jpg : 색 구역 주석 시각화
   - <id>.txt     : 토큰 단위 라벨 (x0,y0,x1,y1,R,G,B,category)  -> 문서 분할·OCR 구조 평가
   -> data/extra/docbank/

이미지는 저작권과 용량 때문에 저장소에 넣지 않는다 (data/extra_sources.csv 에 출처만 기록).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA = os.path.join(ROOT, "data", "extra")


def get(url: str, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "docscan-fetch",
                                               "Accept": "application/vnd.github.raw"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def api_list(repo: str, path: str) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"
    import json
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "docscan-fetch"}),
                                timeout=60) as r:
        return json.load(r)


def raw(repo: str, path: str) -> str:
    """raw.githubusercontent.com 은 이 환경에서 막혀 있어 GitHub API 의 raw 미디어타입을 쓴다."""
    return f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}"


def fetch_dewarpnet() -> int:
    repo = "cvlab-stonybrook/DewarpNet"
    n = 0
    for sub in ("inp", "uw"):
        out = os.path.join(EXTRA, "dewarpnet", sub)
        os.makedirs(out, exist_ok=True)
        for item in api_list(repo, f"eval/{sub}"):
            name = item["name"].replace(" copy", "").replace(" ", "_")
            dst = os.path.join(out, name)
            if os.path.exists(dst):
                n += 1
                continue
            with open(dst, "wb") as fp:
                fp.write(get(raw(repo, f"eval/{sub}/{item['name']}")))
            print("ok  ", sub, name)
            n += 1
    print(f"{n} files -> {os.path.join(EXTRA, 'dewarpnet')}")
    return n


def fetch_docbank(limit: int) -> int:
    repo = "doc-analysis/DocBank"
    items = api_list(repo, "DocBank_samples/DocBank_samples")
    names = sorted({i["name"].rsplit(".", 1)[0] for i in items})
    out = os.path.join(EXTRA, "docbank")
    os.makedirs(out, exist_ok=True)
    n = 0
    for stem in names[:limit]:
        for suffix in ("_ori.jpg", ".txt"):
            src = f"DocBank_samples/DocBank_samples/{stem}{suffix}"
            dst = os.path.join(out, stem + suffix)
            if os.path.exists(dst):
                n += 1
                continue
            try:
                with open(dst, "wb") as fp:
                    fp.write(get(raw(repo, src)))
                n += 1
            except Exception as e:  # noqa: BLE001
                print("fail", stem, suffix, e)
        print("ok  ", stem)
    print(f"{n} files -> {out}")
    return n


def record_sources(n_dewarp: int, n_docbank: int) -> None:
    p = os.path.join(ROOT, "data", "extra_sources.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    have = {(r["id"], r["set"]) for r in rows}
    add = []
    if n_dewarp:
        add.append(dict(id="dwnet", set="dewarpnet", repo="cvlab-stonybrook/DewarpNet", branch="master",
                        path="eval/{inp,uw}", license="MIT",
                        note="휘어진 문서 사진(inp)과 평탄화 정답(uw) 4쌍. dewarp GT 로 사용"))
    if n_docbank:
        add.append(dict(id="docbank", set="docbank", repo="doc-analysis/DocBank", branch="master",
                        path="DocBank_samples", license="Apache-2.0",
                        note="문서 페이지 원본 + 토큰 단위 구역 라벨. 문서 분할·OCR 구조 평가"))
    for a in add:
        if (a["id"], a["set"]) not in have:
            rows.append(a)
    with open(p, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dewarpnet", action="store_true")
    ap.add_argument("--docbank", type=int, default=0, nargs="?", const=40)
    args = ap.parse_args()
    if not args.dewarpnet and not args.docbank:
        args.dewarpnet, args.docbank = True, 40
    n1 = fetch_dewarpnet() if args.dewarpnet else 0
    n2 = fetch_docbank(args.docbank) if args.docbank else 0
    record_sources(n1, n2)


if __name__ == "__main__":
    main()
