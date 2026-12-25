"""결과 갤러리: 과제 이미지 20장 + DocUNet 130장 중 무작위 30장.

현재 파이프라인(scanner.py 기본값: Level 4, 후처리 켬, 콜라주는 패널마다)으로 돌리고
입력(검출 사각형 표시) · 보정 컬러(clean) · 이진 스캔(scanned) 을 줄여 저장한다.

    .venv/bin/python experiments/gallery.py            # 둘 다
    .venv/bin/python experiments/gallery.py cv19       # 과제 20장만
    .venv/bin/python experiments/gallery.py docunet_all  # DocUNet 130장 전부 (시트는 8장씩)
    --resume 을 붙이면 끊긴 실행을 이어 한다 (이미지마다 CSV 에 기록한다)
    GALLERY_SHARD=i/n GALLERY_OUT=<폴더 i> 로 작업자 n 개가 나눠 돌린 뒤, 낱장과 CSV 를 한 폴더에 모으고 --resume 으로 시트만 만든다
    docunet(30장) 은 docunet_all 을 먼저 돌렸으면 그 낱장과 기록을 그대로 쓴다 (같은 사진을 두 번 돌리지 않는다)
    --from-eval 을 붙이면 DocUNet 은 experiments/docunet_gt_eval.py run 의 저장본(같은 Level 4, 원본 해상도)을 그대로 쓴다

출력: results/gallery/{cv19,docunet}/<id>.jpg (입력|clean|이진 한 장),
      results/gallery/{set}_sheet_*.jpg (모아 보기), results/gallery/gallery.csv
DocUNet 원본은 레포에 넣지 않는다. 여기 저장하는 것은 긴 변 400~900px 로 줄인 미리보기다
(출처: data/extra_sources.csv, DocUNet 벤치마크 — DewarpNet 레포를 통해 받음).
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docscan.pipeline import scan  # noqa: E402
from docscan.multi import split_panels  # noqa: E402
from docscan.metrics import TAU, corner_error  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("GALLERY_OUT") or os.path.join(ROOT, "results", "gallery")   # 긴 실행은 레포 밖에 쓰고 끝나면 옮긴다
SEED = 2026
N_DOCUNET = 30
H = 640  # 한 장 안의 패널 높이


def fit_h(img, h=H):
    if img is None:
        return np.full((h, h * 3 // 4, 3), 235, np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


LABEL_H = 26


def label(img, text):
    """이름표는 그림 위에 따로 붙인다 (그림 위에 덮어 그리면 보정 결과의 맨 윗줄이 가려진다)."""
    head = np.full((LABEL_H, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def load_gts():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import load_gt, load_gt_fixed
    return load_gt(), load_gt_fixed()


def judge(quad, bow, gt, shape):
    """evaluate.py 와 같은 판정: 꼭짓점 오차 <= 대각선 2% 그리고 처짐 <= 2.0."""
    if gt is None:
        return "", False
    if quad is None:
        return "", False
    e, _ = corner_error(quad, gt, shape)
    return round(float(e), 4), bool(e <= TAU and (bow is None or bow <= 2.0))


def run_one(image):
    """콜라주면 패널마다, 아니면 한 번. (입력 미리보기, [(clean, scan)], 기록) 을 돌려준다."""
    boxes = split_panels(image)
    if len(boxes) <= 1:
        boxes = [(0, 0, image.shape[1], image.shape[0])]
    over = image.copy()
    lw = max(3, round(max(image.shape[:2]) / 300))
    outs, rows = [], []
    for x0, y0, x1, y1 in boxes:
        sub = image[y0:y1, x0:x1].copy()
        t = time.time()
        r = scan(sub, level=4)
        dt = time.time() - t
        if len(boxes) > 1:
            cv2.rectangle(over, (x0, y0), (x1 - 1, y1 - 1), (255, 128, 0), lw)
        if r.quad is not None:
            q = (r.quad + [x0, y0]).astype(np.int32)
            cv2.polylines(over, [q], True, (0, 0, 255), lw)
        if r.scan is not None:
            outs.append((r.clean if r.clean is not None else r.warped, r.scan))
        di = r.dewarp_info or {}
        rows.append({"quad": r.quad, "bow": (r.straight_after or {}).get("bow"), "stage": r.stage, "valid": r.valid, "reason": r.reason,
                     "dewarp": di.get("model", di.get("method", "")),
                     "types": ",".join(r.enhance_info.types) if r.enhance_info is not None else "",
                     "sec": round(dt, 1)})
    return over, outs, rows


def tile(over, outs, name):
    parts = [label(fit_h(over), f"{name} input")]
    for i, (clean, binar) in enumerate(outs):
        tag = f" p{i + 1}" if len(outs) > 1 else ""
        parts += [label(fit_h(clean), "clean" + tag), label(fit_h(binar), "binary" + tag)]
    if not outs:
        parts.append(label(fit_h(None), "no result"))
    gap = np.full((H + LABEL_H, 8, 3), 255, np.uint8)
    seq = []
    for p in parts:
        seq += [p, gap]
    img = np.hstack(seq[:-1])
    if img.shape[1] > 4000:   # 콜라주처럼 패널이 많으면 줄인다
        s = 4000 / img.shape[1]
        img = cv2.resize(img, (4000, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def sheets(tiles, set_name, per=5, width=2400):
    os.makedirs(OUT, exist_ok=True)
    paths = []
    for k in range(0, len(tiles), per):
        rows = []
        for t in tiles[k:k + per]:
            s = width / max(t.shape[1], width)
            t = cv2.resize(t, (round(t.shape[1] * s), round(t.shape[0] * s)), interpolation=cv2.INTER_AREA)
            pad = np.full((t.shape[0], width - t.shape[1], 3), 255, np.uint8)
            rows += [np.hstack([t, pad]), np.full((10, width, 3), 255, np.uint8)]
        p = os.path.join(OUT, f"{set_name}_sheet_{k // per + 1}.jpg")
        cv2.imwrite(p, np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 82])
        paths.append(p)
    return paths


def _recovered(kind):
    """원본(과제 20장·DocUNet 130장)은 저작권과 용량 때문에 레포에 없다.
    results/compare/*.jpg 의 왼쪽에서 복구한 data/images_recovered (긴 변 1000) 로 대신한다."""
    d = os.path.join(ROOT, "data", "images_recovered")
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if f.startswith(kind + "_") and f.endswith(".png")]


def sets(which):
    out = []
    if which == "docunet_all":          # 130장 전부 (무작위 표본이 아니라). 원본이 있으면 원본으로
        d = os.path.join(ROOT, "data", "extra", "docunet")
        if os.path.isdir(d):
            return [("docunet_all", [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(".jpg")])]
        return [("docunet_all", _recovered("docunet"))]
    if which in ("all", "cv19"):
        p = [os.path.join(ROOT, "data", "images", f"cv19_{i:02d}.png") for i in range(1, 21)]
        out.append(("cv19", p if os.path.exists(p[0]) else _recovered("cv19")))
    if which in ("all", "docunet"):
        d = os.path.join(ROOT, "data", "extra", "docunet")
        rng = np.random.default_rng(SEED)
        if os.path.isdir(d):
            names = sorted(f for f in os.listdir(d) if f.lower().endswith(".jpg"))
            pick = sorted(rng.choice(len(names), N_DOCUNET, replace=False))
            out.append(("docunet", [os.path.join(d, names[i]) for i in pick]))
        else:
            p = _recovered("docunet")
            pick = sorted(rng.choice(len(p), min(N_DOCUNET, len(p)), replace=False))
            out.append(("docunet", [p[i] for i in pick]))
    return out


FIELDS = ["set", "image", "panel", "stage", "valid", "reason", "dewarp", "types", "sec", "bow",
          "corner_error", "success", "corner_error_fixed", "success_fixed"]


def _from_eval(name):
    """experiments/docunet_gt_eval.py 가 같은 Level 4 로 저장해 둔 결과가 있으면 다시 돌리지 않고 쓴다.
    (입력 미리보기에 사각형, 깨끗한 컬러, 이진본). 없으면 None."""
    d = os.environ.get("DOCUNET_EVAL_OUT") or os.path.join(ROOT, "output", "docunet_eval")
    fs = [os.path.join(d, name + s) for s in ("_in.jpg", "_clean.jpg", "_scan.png")]
    if not all(os.path.exists(f) for f in fs):
        return None
    rows = {}
    for f in ("run.csv", "run_b.csv"):
        if os.path.exists(os.path.join(d, f)):
            with open(os.path.join(d, f)) as fh:
                rows.update({r["id"]: r for r in csv.DictReader(fh)})
    if name not in rows:
        return None
    r = rows[name]
    over, clean, binar = (cv2.imread(f) for f in fs)
    row = {"stage": r["stage"], "valid": r["valid"], "reason": r["reason"], "dewarp": r["dewarp"].split(":")[0],
           "types": r["types"], "sec": r["sec"]}
    return over, [(clean, binar)], [dict(row, quad=None, bow=None)]


def _from_all(name):
    """docunet_all 실행의 낱장과 CSV 줄 (있으면)."""
    t = os.path.join(OUT, "docunet_all", f"{name}.jpg")
    c = os.path.join(OUT, "gallery_docunet_all.csv")
    if not (os.path.exists(t) and os.path.exists(c)):
        return None
    with open(c) as f:
        rws = [r for r in csv.DictReader(f) if r["image"] == name]
    return (cv2.imread(t), rws) if rws else None


def main(which="all", resume=False, from_eval=False):
    path = os.path.join(OUT, "gallery.csv" if which == "all" else f"gallery_{which}.csv")
    log = []
    if resume and os.path.exists(path):   # 중단된 실행 이어 하기: 기록된 이미지는 저장해 둔 낱장을 다시 읽는다
        with open(path) as f:
            log = list(csv.DictReader(f))
    done = {(r["set"], r["image"]) for r in log}
    gt, gtf = load_gts()
    shard = os.environ.get("GALLERY_SHARD")     # "i/n": 작업자 n 개로 나눠 돌릴 때 i 번째 몫만 (시트는 합친 뒤 --resume 으로)
    for set_name, paths in sets(which):
        if shard:
            si, sn = map(int, shard.split("/"))
            paths = paths[si::sn]
        d = os.path.join(OUT, set_name)
        os.makedirs(d, exist_ok=True)
        tiles = []
        for p in paths:
            name = os.path.splitext(os.path.basename(p))[0]
            if name.startswith("cv19_cv19_"):        # 복구본 파일 이름은 '<세트>_<이름>' 이다
                name = name[len("cv19_"):]
            elif name.startswith("docunet_") and name[len("docunet_"):].startswith(tuple("0123456789")):
                name = name[len("docunet_"):]
            if (set_name, name) in done and os.path.exists(os.path.join(d, f"{name}.jpg")):
                tiles.append(cv2.imread(os.path.join(d, f"{name}.jpg")))
                continue
            reuse = _from_all(name) if set_name == "docunet" else None
            if reuse is not None:
                t, rws = reuse
                cv2.imwrite(os.path.join(d, f"{name}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 85])
                tiles.append(t)
                log += [dict(r, set=set_name) for r in rws]
                print(set_name, name, "reused from docunet_all", flush=True)
                continue
            got = _from_eval(name) if from_eval and set_name.startswith("docunet") else None
            if got is not None:
                image, recovered = None, False
                over, outs, rows = got
            else:
                image = cv2.imread(p)
                recovered = "/images_recovered/" in p.replace("\\", "/")   # 미리보기: 원본 해상도가 아니다
                over, outs, rows = run_one(image)
            t = tile(over, outs, name)
            cv2.imwrite(os.path.join(d, f"{name}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 85])
            tiles.append(t)
            for i, r in enumerate(rows):
                quad, bow = r.pop("quad"), r.pop("bow")
                e = ef = ""
                ok = okf = ""
                if set_name == "cv19" and len(rows) == 1 and not recovered:
                    # 정답 꼭짓점(data/gt_corners.json)은 원본 해상도 좌표다. 복구한 미리보기로는
                    # 꼭짓점 오차를 재는 뜻이 없으므로 검출 성공률은 results/levels.csv (원본으로 잰 것) 를 쓴다.
                    e, ok = judge(quad, bow, gt.get(name), image.shape)
                    ef, okf = judge(quad, bow, gtf.get(name), image.shape)
                log.append({"set": set_name, "image": name, "panel": i + 1, **r,
                            "bow": "" if bow is None else round(float(bow), 2),
                            "corner_error": e, "success": ok, "corner_error_fixed": ef, "success_fixed": okf})
            print(set_name, name, log[-1]["corner_error"], log[-1]["success"], log[-1]["success_fixed"],
                  [(r["stage"], r["valid"], r["dewarp"], r["sec"]) for r in rows], flush=True)
            with open(path, "w", newline="") as f:   # 이미지마다 저장 (작업이 끊겨도 --resume 으로 이어 한다)
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(log)
        per = 5 if len(tiles) <= 30 else 8      # 130장은 장당 조금 더 작게 모은다
        for s in sheets(tiles, set_name, per=per, width=2400 if per == 5 else 2200):
            print("sheet:", s)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "all", resume="--resume" in sys.argv, from_eval="--from-eval" in sys.argv)
