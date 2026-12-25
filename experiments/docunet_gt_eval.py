"""DocUNet 130장: 정답 스캔과 비교해 틀린 결과를 찾고 원인을 나눈다.

    .venv/bin/python experiments/docunet_gt_eval.py run      # 파이프라인(Level 4)을 돌려 결과를 저장 (이어 하기 됨)
    .venv/bin/python experiments/docunet_gt_eval.py run_b    # (선택) 두 번째 작업자: 뒤에서부터
    .venv/bin/python experiments/docunet_gt_eval.py score    # 저장본을 정답과 비교 -> results/docunet_gt_eval.csv
    .venv/bin/python experiments/docunet_gt_eval.py aspect   # 종횡비 오류가 어느 단계에서 생기나
    .venv/bin/python experiments/docunet_gt_eval.py figure   # 원인별 대표 사례 그림 -> results/figures/docunet_gt_fail_*.jpg

데이터 (레포에 넣지 않는다, data/extra_sources.csv):
  data/pairs/docunet/photo/<쪽>_<1|2>.jpg  DocUNet 벤치마크 사진 130장 (= data/extra/docunet)
  data/pairs/docunet/scan/<쪽>.png         정답 평평한 스캔 65장 (vision.cs.stonybrook.edu/~kema/docwarp/scan.zip)
  data/docunet_gt_corners_full.json        사진의 정답 꼭짓점 101장 (긴 변 1000 px 좌표)
결과 저장본은 DOCUNET_EVAL_OUT (기본 output/docunet_eval) 에 둔다: <id>_warped.jpg, _flat.jpg, _clean.jpg, _in.jpg, run.csv

지표 (OCR 없이)
  corner_d   꼭짓점 4개 중 가장 나쁜 거리 / 사진 대각선 (정답 꼭짓점이 있을 때). 0.02 넘으면 꼭짓점 오류
  aspect_err 결과 종횡비 / 정답 종횡비 - 1 (방향을 맞춘 뒤)
  rot        정답과 가장 닮은 회전 (0/90/180/270). 0 이 아니면 방향 오류
  ssim       닮은변환(크기·위치·회전)으로만 맞춘 뒤 이진 MS-SSIM (docscan.scoring)
  ld         국소 왜곡: 정답과 같은 넓이(598,400 px, DocUNet 규약)로 줄인 뒤 밀집 광류(Farneback)의 평균 크기 px.
             DocUNet 원 논문은 SIFT flow 를 쓴다. 절대값은 다르지만 순위 비교에는 충분하다.
  res        아핀(6자유도)으로 맞춘 뒤 남는 광류 크기 px. 범위·종횡비 오차를 뺀 '남은 휨·구김' 만 잰다.
  *_flat     같은 사각형으로 원근만 편 결과(펴기·외곽 보정 없음)의 같은 지표 — 펴기 단계가 도왔는지 본다.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.geometry import warp  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402
from docscan.scoring import align_similarity, ms_ssim  # noqa: E402

PAIRS = os.path.join(ROOT, "data", "pairs", "docunet")
OUT = os.environ.get("DOCUNET_EVAL_OUT") or os.path.join(ROOT, "output", "docunet_eval")
RESULTS = os.path.join(ROOT, "results")
SAVE_SIDE = 1400
LD_AREA = 598400
TAU = 0.02


def photos():
    d = os.path.join(PAIRS, "photo")
    names = sorted((f for f in os.listdir(d) if f.lower().endswith(".jpg")),
                   key=lambda f: [int(t) if t.isdigit() else t for t in f.replace(".", "_").split("_")])
    return [(os.path.splitext(f)[0], os.path.join(d, f)) for f in names]


def shrink(img, side=SAVE_SIDE):
    s = side / max(img.shape[:2])
    if s >= 1:
        return img
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ run
RUN_FIELDS = ["id", "stage", "valid", "reason", "quad", "dewarp", "outline", "types", "sec", "h", "w"]


def _run_rows():
    """run.csv(앞에서부터) + run_b.csv(뒤에서부터, 두 번째 작업자) 를 합친다."""
    rows = {}
    for f in ("run.csv", "run_b.csv"):
        fp = os.path.join(OUT, f)
        if os.path.exists(fp):
            for r in csv.DictReader(open(fp)):
                rows[r["id"]] = r
    return rows


def run(reverse=False):
    """reverse=True 는 두 번째 작업자: 뒤에서부터 돌려 run_b.csv 에 적는다. 둘 다 매 장 앞에서 서로의 진행을 본다."""
    from docscan.pipeline import scan
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "run_b.csv" if reverse else "run.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    for pid, p in (photos()[::-1] if reverse else photos()):
        if pid in _run_rows():
            continue
        img = cv2.imread(p)
        t = time.time()
        r = scan(img, level=4)
        dt = time.time() - t
        di = r.dewarp_info or {}
        oi = r.outline_info or {}
        row = {"id": pid, "stage": r.stage, "valid": r.valid, "reason": r.reason,
               "quad": json.dumps(None if r.quad is None else np.round(r.quad, 1).tolist()),
               "dewarp": f'{di.get("method", "")}:{int(bool(di.get("applied")))}',
               "outline": int(bool(oi.get("applied"))),
               "types": ",".join(r.enhance_info.types) if r.enhance_info is not None else "",
               "sec": round(dt, 1), "h": img.shape[0], "w": img.shape[1]}
        small = shrink(img, 900)
        if r.quad is not None:
            q = (r.quad * small.shape[0] / img.shape[0]).astype(np.int32)
            cv2.polylines(small, [q], True, (0, 0, 255), 4)
            flat, _ = warp(img, r.quad)                       # 같은 사각형, 원근만
            cv2.imwrite(os.path.join(OUT, f"{pid}_flat.jpg"), shrink(flat), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(os.path.join(OUT, f"{pid}_in.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if r.warped is not None:
            cv2.imwrite(os.path.join(OUT, f"{pid}_warped.jpg"), shrink(r.warped), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if r.clean is not None:
            cv2.imwrite(os.path.join(OUT, f"{pid}_clean.jpg"), shrink(r.clean), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if r.scan is not None:
            cv2.imwrite(os.path.join(OUT, f"{pid}_scan.png"), shrink(r.scan))
        rows.append(row)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(pid, r.stage, r.valid, row["dewarp"], f"{dt:.0f}s", flush=True)


# ------------------------------------------------------------------ score
def _area_resize(img, area=LD_AREA, shape=None):
    if shape is not None:
        return cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    s = (area / (h * w)) ** 0.5
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _sift_rotation(sub_gray, gt_gray, min_inliers=30):
    """SIFT 특징 대응 + RANSAC 닮은변환으로 회전각을 재고 90도 단위로 반올림한다. 믿을 만하지 않으면 None.

    (33차) 영상 전체 상관(아래 _corr_rotation)은 글줄이 많은 쪽에서 180도·90도를 자주 틀렸다
    (130장 중 31장, 대부분 이미 바로 선 결과를 뒤집음). 대응점이 충분하면 이쪽을 쓴다."""
    def prep(g):
        s = 1000 / max(g.shape)
        return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(prep(sub_gray), None)
    kb, db = sift.detectAndCompute(prep(gt_gray), None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < min_inliers:
        return None
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=8)
    if M is None or int(inl.sum()) < min_inliers:
        return None
    ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    return int(round(-ang / 90)) % 4 * 90


def _corr_rotation(sub_gray, gt_gray):
    """0/90/180/270 중 정답과 가장 닮은 회전 (작게 줄인 이진 영상의 상관)."""
    g = _area_resize(gt_gray, 60000).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    best, scores = 0, {}
    for k in range(4):
        s = np.rot90(sub_gray, k=-k)                       # 시계 방향 k*90
        s = cv2.resize(s, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
        s = (s - s.mean()) / (s.std() + 1e-6)
        scores[k * 90] = float((s * g).mean())
    best = max(scores, key=scores.get)
    return best, scores




def best_rotation(sub_gray, gt_gray):
    """0/90/180/270 중 정답과 맞는 회전 (시계 방향). SIFT 대응이 충분하면 그것, 아니면 영상 상관."""
    best, scores = _corr_rotation(sub_gray, gt_gray)
    r = _sift_rotation(sub_gray, gt_gray)
    if r is not None:
        scores = dict(scores, sift=r)
        best = r
    return best, scores


def local_distortion(sub_gray, gt_gray):
    g = _area_resize(gt_gray)
    s = _area_resize(sub_gray, shape=g.shape)
    flow = cv2.calcOpticalFlowFarneback(g, s, None, 0.5, 5, 25, 5, 7, 1.5, 0)
    return float(np.linalg.norm(flow, axis=2).mean())


def affine_residual(sub_gray, gt_gray):
    """6자유도 아핀으로 맞춘 뒤 남는 국소 왜곡 (px, 넓이 598,400 기준).

    아핀은 위치·크기·회전·종횡비·전단을 흡수한다. 그래서 이 값은 '잘라낸 범위·종횡비가 조금 틀린 것' 과
    섞이지 않은, 펴지지 않고 남은 휨·구김만 잰다. (정합 실패면 None)
    """
    from docscan.scoring import _sift
    g = _area_resize(gt_gray)
    s = _area_resize(sub_gray)
    sift = _sift()
    ka, da = sift.detectAndCompute(s, None)
    kb, db = sift.detectAndCompute(g, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None, 0
    m = cv2.BFMatcher().knnMatch(db.astype(np.float32), da.astype(np.float32), k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 12:
        return None, len(good)
    src = np.float32([ka[a.trainIdx].pt for a in good])
    dst = np.float32([kb[a.queryIdx].pt for a in good])
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=4000)
    if A is None or inl.sum() < 12:
        return None, int(0 if inl is None else inl.sum())
    w = cv2.warpAffine(s, A, (g.shape[1], g.shape[0]), borderValue=255)
    v = cv2.warpAffine(np.ones_like(s), A, (g.shape[1], g.shape[0]), borderValue=0) > 0
    flow = cv2.calcOpticalFlowFarneback(g, w, None, 0.5, 5, 25, 5, 7, 1.5, 0)
    mag = np.linalg.norm(flow, axis=2)
    return float(mag[v].mean()) if v.any() else None, int(inl.sum())


def metrics(sub_bgr, gt_bgr):
    gt_gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
    rot, rs = best_rotation(sub_gray, gt_gray)
    if rot:
        sub_bgr = np.ascontiguousarray(np.rot90(sub_bgr, k=-rot // 90))
        sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
    ar_sub = sub_gray.shape[0] / sub_gray.shape[1]
    ar_gt = gt_gray.shape[0] / gt_gray.shape[1]
    out = {"rot": rot, "rot_margin": round(rs[rot] - rs[0], 3) if rot else 0.0,
           "aspect_err": round(ar_sub / ar_gt - 1, 3), "ld": round(local_distortion(sub_gray, gt_gray), 2)}
    res, n_aff = affine_residual(sub_gray, gt_gray)
    out.update(res=None if res is None else round(res, 2), aff_inl=n_aff)
    g1 = cv2.resize(gt_bgr, None, fx=1000 / max(gt_bgr.shape[:2]), fy=1000 / max(gt_bgr.shape[:2]),
                    interpolation=cv2.INTER_AREA)
    s1 = shrink(sub_bgr, 1000)
    M, n_in, _med, _n = align_similarity(cv2.cvtColor(s1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(g1, cv2.COLOR_BGR2GRAY))
    if M is None:
        out.update(ssim=None, inliers=n_in, scale=None)
    else:
        w = cv2.warpAffine(s1, M, (g1.shape[1], g1.shape[0]), borderValue=(255, 255, 255))
        out.update(ssim=round(ms_ssim(scan_binarize(g1).astype(np.float32), scan_binarize(w).astype(np.float32),
                                      data_range=255.0), 4),
                   inliers=n_in, scale=round(float(np.hypot(M[0, 0], M[0, 1])), 3))
    return out


def corner_d(quad, gt, shape):
    if quad is None or gt is None:
        return None
    p, g = np.asarray(quad, float), np.asarray(gt, float)
    diag = float(np.hypot(*shape[:2]))
    return round(min(np.linalg.norm(np.roll(p, k, axis=0) - g, axis=1).max() for k in range(4)) / diag, 4)


def gt_quad(lab, h, w):
    """정답 꼭짓점은 긴 변 1000 px 좌표로 적혀 있다 (scripts/label_gt_docunet.py)."""
    if not lab or not lab.get("quad"):
        return None
    return np.asarray(lab["quad"], np.float64) * (max(h, w) / 1000.0)


def classify(r):
    """원인 하나를 고른다 (앞 단계의 잘못이 뒤 단계를 낳으므로 앞에서부터)."""
    if r["quad_none"]:
        return "검출 없음"
    if r["corner_d"] is not None and r["corner_d"] > TAU:
        if abs(r["aspect_err"]) > 0.05 or r["corner_d"] > 0.05:
            return "꼭짓점 오류(다른 물체·일부)"
        return "꼭짓점 오류(가장자리 어긋남)"
    if r["corner_d"] is None and (r["res"] is None or abs(r["aspect_err"]) > 0.15):
        return "꼭짓점 오류(정답 꼭짓점 없음, 결과로 추정)"
    if r["rot"]:
        return "방향 오류"
    if r["res"] is None:
        return "정합 실패"
    if abs(r["aspect_err"]) > ASPECT_BAD:
        return "종횡비 오류"
    if r["res_flat"] is not None and r["res"] > r["res_flat"] + 1.0:
        return "펴기가 망침"
    if r["res"] > RES_BAD:
        return "펴기 잔여(휨·구김)"
    return "맞음"


ASPECT_BAD = 0.08
RES_BAD = 6.0   # score() 가 분포를 보고 다시 적는다 (꼭짓점·방향이 맞은 쪽의 상위 25%)


def score():
    run_rows = _run_rows()
    gtc = json.load(open(os.path.join(ROOT, "data", "docunet_gt_corners_full.json")))
    rows = []
    for pid, p in photos():
        if pid not in run_rows:
            continue
        rr = run_rows[pid]
        page = pid.split("_")[0]
        gt = cv2.imread(os.path.join(PAIRS, "scan", f"{page}.png"))
        quad = json.loads(rr["quad"])
        row = {"id": pid, "page": page, "stage": rr["stage"], "valid": rr["valid"], "dewarp": rr["dewarp"],
               "outline": rr["outline"], "types": rr["types"], "quad_none": quad is None,
               "corner_d": corner_d(quad, gt_quad(gtc.get(pid), int(rr["h"]), int(rr["w"])), (int(rr["h"]), int(rr["w"])))}
        for tag, f in (("", "_warped.jpg"), ("_flat", "_flat.jpg")):
            fp = os.path.join(OUT, pid + f)
            if quad is None or not os.path.exists(fp):
                photo = cv2.imread(p)        # 검출이 없으면 사진 그대로가 결과다
                m = metrics(shrink(photo), gt)
            else:
                m = metrics(cv2.imread(fp), gt)
            for k, v in m.items():
                row[k + tag] = v
        rows.append(row)
        print(pid, row["corner_d"], row["rot"], row["aspect_err"], row["ssim"], row["ld"], row["res"], row["res_flat"],
              flush=True)
    global RES_BAD
    ok = [r["res"] for r in rows if not r["quad_none"] and r["corner_d"] is not None and r["corner_d"] <= TAU
          and not r["rot"] and r["res"] is not None]
    RES_BAD = round(float(np.percentile(ok, 75)), 1) if ok else RES_BAD
    for r in rows:
        r["cause"] = classify(r)
    keys = list(rows[0].keys())
    with open(os.path.join(RESULTS, "docunet_gt_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print("RES_BAD", RES_BAD)
    print(Counter(r["cause"] for r in rows).most_common())
    return rows


# ------------------------------------------------------------------ figure
def aspect():
    """종횡비 오류가 어디서 생기나: 꼭짓점 사각형에서 낸 비율(auto/edges) vs 원근만 편 결과 vs 최종 결과,
    그리고 표준 용지 비율로 붙이기(snap) 를 해 보면."""
    from docscan.geometry import output_size
    rows = [r for r in csv.DictReader(open(os.path.join(RESULTS, "docunet_gt_eval.csv")))
            if r["cause"] in ("맞음", "종횡비 오류", "펴기 잔여(휨·구김)", "펴기가 망침")]
    run_rows = _run_rows()
    L = lambda x: max(x, 1 / x)  # noqa: E731
    E = {"edges": [], "auto": [], "flat": [], "out": [], "out_snap": []}
    std = np.array([1.0, 1.294, 1.414, 1.545])
    for r in rows:
        g = cv2.imread(os.path.join(PAIRS, "scan", f"{r['page']}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        gr = max(g.shape) / min(g.shape)
        rr = run_rows[r["id"]]
        q = np.array(json.loads(rr["quad"]))
        sh = (int(rr["h"]), int(rr["w"]))
        for m in ("edges", "auto"):
            w, h = output_size(q, sh, m)
            E[m].append(abs(L(w / h) / gr - 1))
        f = cv2.imread(os.path.join(OUT, r["id"] + "_flat.jpg"))
        E["flat"].append(abs(L(f.shape[0] / f.shape[1]) / gr - 1))
        o = L(gr * (1 + float(r["aspect_err"])))
        E["out"].append(abs(o / gr - 1))
        j = int(np.argmin(np.abs(std / o - 1)))
        E["out_snap"].append(abs((std[j] if abs(std[j] / o - 1) < 0.08 else o) / gr - 1))
    for k, v in E.items():
        v = np.array(v)
        print(f"{k:9s} n={len(v)} mean={v.mean():.3f} median={np.median(v):.3f} >8%={(v > 0.08).sum()}")


SLUG = {"꼭짓점 오류(다른 물체·일부)": "corner_wrong_object", "꼭짓점 오류(정답 꼭짓점 없음, 결과로 추정)": "corner_unlabeled",
        "꼭짓점 오류(가장자리 어긋남)": "corner_edge", "방향 오류": "orientation", "종횡비 오류": "aspect",
        "펴기 잔여(휨·구김)": "dewarp_residual", "펴기가 망침": "dewarp_worse", "맞음": "correct"}


def figure(per=4):
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "docunet_gt_eval.csv"))))
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    H = 300
    paths = []
    for c, slug in SLUG.items():
        sub = [r for r in rows if r["cause"] == c]
        if not sub:
            continue
        pick = [sub[i] for i in sorted({round(k * (len(sub) - 1) / max(per - 1, 1)) for k in range(min(per, len(sub)))})]
        lines = []
        for r in pick:
            pid = r["id"]
            ims = [cv2.imread(os.path.join(OUT, f"{pid}_in.jpg"))]
            for f in ("_warped.jpg",):
                im = cv2.imread(os.path.join(OUT, pid + f))
                ims.append(im if im is not None else np.full((H, H, 3), 230, np.uint8))
            ims.append(cv2.imread(os.path.join(PAIRS, "scan", f"{r['page']}.png")))
            ims = [cv2.resize(i, (round(i.shape[1] * H / i.shape[0]), H), interpolation=cv2.INTER_AREA) for i in ims]
            gap = np.full((H, 10, 3), 255, np.uint8)
            line = np.hstack([ims[0], gap, ims[1], gap, ims[2]])
            txt = f"{pid}  d={r['corner_d'] or '-'}  rot={r['rot']}  aspect={r['aspect_err']}  ssim={r['ssim'] or '-'}  res={r['res']} (flat {r['res_flat']})"
            head = np.full((28, line.shape[1], 3), 255, np.uint8)
            cv2.putText(head, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            lines.append(np.vstack([head, line]))
        wmax = max(l.shape[1] for l in lines)
        lines = [np.hstack([l, np.full((l.shape[0], wmax - l.shape[1], 3), 255, np.uint8)]) for l in lines]
        img = np.vstack(lines)
        p = os.path.join(RESULTS, "figures", f"docunet_gt_{slug}.jpg")
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(c, "->", p)
        paths.append((c, p))
    return paths


if __name__ == "__main__":
    {"run": run, "run_b": lambda: run(reverse=True), "score": score, "figure": figure,
     "aspect": aspect}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
