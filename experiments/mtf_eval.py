"""(25차) 공간주파수 평가: 막대 묶음(주기별), EAN-13 바코드, QR 이 후처리(enhance) 뒤에 얼마나 살아남는가.

장면: 흰 종이 위에 주기 p(px) 의 세로·가로 막대 묶음, 바코드(모듈 2·3px), QR(모듈 3·4px), 획 두께를 잡을 글 몇 줄.
카메라 흉내: 2배로 그려 줄이고, 가우시안 흐림 σ, 조명 기울기, 잡음, JPEG.
지표 (막대 위치를 알므로 직접 잰다)
  contrast[p] : 틈 가운데 밝기 평균 − 막대 가운데 밝기 평균 (0..1, 이상적이면 1). 컬러 결과(clean)
  bin_err[p]  : 이진 결과에서 막대 묶음 안 픽셀 중 이상적인 막대/틈과 다른 비율 (굵어지거나 틈이 메워진 정도)
  duty[p]     : 이진 결과에서 막대 묶음 안 검정 비율 (이상 0.5; 크면 막대가 굵어짐)
  ean/qr      : 모듈 오류 수 — 모듈(바코드 95개, QR 21x21+여백) 가운데 값을 0.5 로 갈라 이상적인 비트와 다른 개수.
                OpenCV 디코더는 합성의 선명한 바코드도 놓쳐(입력에서도 들쭉날쭉) 지표로 쓰지 않는다.
  text_*_bias : 글 영역 검정 픽셀 수 / 이상적인 검정 픽셀 수 (1 이면 획 굵기 그대로)
python experiments/mtf_eval.py [--save DIR [--before OLD_DIR]]  -> results/mtf_eval.csv (+ results/figures/mtf_eval.jpg)
  앱 결과: DIR 에 kt_<장면>_clean.png / kt_<장면>_bin.png 가 있으면 함께 잰다 (Enhance.enhance(입력, null, crop=false)).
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

PERIODS = [3, 4, 6, 8, 10, 12, 16]   # 짝수 주기: 막대·틈이 정수 픽셀 (3 은 해상 한계 참고용)
EAN = "1234567890128"
QR_TEXT = "DOCSCAN-MTF-25"
_L = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
_G = ["0100111", "0110011", "0011011", "0100001", "0011101", "0111001", "0000101", "0010001", "0001001", "0010111"]
_R = ["1110010", "1100110", "1101100", "1000010", "1011100", "1001110", "1010000", "1000100", "1001000", "1110100"]
_PAR = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def ean13_bits(code: str) -> str:
    d = [int(c) for c in code]
    par = _PAR[d[0]]
    s = "101" + "".join((_L if par[i] == "L" else _G)[d[1 + i]] for i in range(6)) + "01010"
    return s + "".join(_R[x] for x in d[7:]) + "101"


def draw_chart(scale: int = 2):
    """2배 해상도로 그린 이상적인 장면 (0..1 반사율)과 막대 묶음 상자 (1배 좌표)."""
    S = scale
    H, W = 1000, 1400
    im = np.ones((H * S, W * S), np.float32)
    groups = []
    x = 60
    for p in PERIODS:                       # 세로 막대 (가로 주파수)
        n = max(6, 96 // p)
        x0, y0, y1 = x, 80, 260
        for k in range(n):
            im[y0 * S:y1 * S, (x0 + k * p) * S:(x0 + k * p) * S + p * S // 2] = 0.05
        groups.append(("v", p, (x0, y0, x0 + n * p, y1)))
        x += n * p + 40
    x = 60
    for p in PERIODS:                       # 가로 막대 (세로 주파수)
        n = max(6, 96 // p)
        x0, y0 = x, 300
        w = 120
        for k in range(n):
            im[(y0 + k * p) * S:(y0 + k * p) * S + p * S // 2, x0 * S:(x0 + w) * S] = 0.05
        groups.append(("h", p, (x0, y0, x0 + w, y0 + n * p)))
        x += w + 40
    bits = ean13_bits(EAN)
    codes = []
    for m, (bx, by) in zip((2, 3), ((60, 520), (360, 520))):
        for i, b in enumerate(bits):
            if b == "1":
                im[by * S:(by + 110) * S, (bx + i * m) * S:(bx + (i + 1) * m) * S] = 0.05
        codes.append(("ean", m, (bx, by, bits)))
    qr = cv2.QRCodeEncoder.create().encode(QR_TEXT)          # 모듈 1px, 조용한 구역 포함
    for m, (qx, qy) in zip((3, 4), ((760, 520), (960, 520))):
        q = cv2.resize(qr, None, fx=m * S, fy=m * S, interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
        q = 0.05 + 0.95 * q
        im[qy * S:qy * S + q.shape[0], qx * S:qx * S + q.shape[1]] = q
        codes.append(("qr", m, (qx, qy, qr < 128)))
    txt = np.full((H * S, W * S), 255, np.uint8)             # 획 두께 추정용 글
    for i in range(5):
        cv2.putText(txt, "The quick brown fox jumps over the lazy dog 0123456789", (60 * S, (720 + 40 * i) * S),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * S, 0, 2 * S)
    im = np.minimum(im, 0.05 + 0.95 * txt / 255)
    tbox = (50, 690, 1350, 900)
    return im, groups, codes, tbox


def camera(ideal, sigma, light, noise, rng, S=2):
    small = cv2.resize(ideal, (ideal.shape[1] // S, ideal.shape[0] // S), interpolation=cv2.INTER_AREA)
    if sigma > 0:
        small = cv2.GaussianBlur(small, (0, 0), sigma)
    h, w = small.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 1.0 - light * (xx / w) - 0.5 * light * (yy / h)
    img = small * illum * 225
    img = np.dstack([img * 0.98, img, img * 1.02]) + rng.normal(0, noise, (h, w, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _ideal_mask(groups, shape):
    """막대 묶음별 이상적 검정 마스크 (1배)."""
    m = np.zeros(shape, bool)
    for o, p, (x0, y0, x1, y1) in groups:
        if o == "v":
            for x in range(x0, x1, p):
                m[y0:y1, x:x + p // 2] = True
        else:
            for y in range(y0, y1, p):
                m[y:y + p // 2, x0:x1] = True
    return m


def measure(clean, binary, groups, codes, tbox=None, ideal_full=None):
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    ideal = _ideal_mask(groups, g.shape)
    res = {}
    for o, p, (x0, y0, x1, y1) in groups:
        # 막대/틈 가운데 (주기의 1/4, 3/4 지점), 끝 줄 제외
        if o == "v":
            prof = g[y0 + 20:y1 - 20, x0:x1].mean(axis=0)
            bp = binary[y0 + 20:y1 - 20, x0:x1] < 128
            ip = ideal[y0 + 20:y1 - 20, x0:x1]
        else:
            prof = g[y0:y1, x0 + 15:x1 - 15].mean(axis=1)
            bp = binary[y0:y1, x0 + 15:x1 - 15] < 128
            ip = ideal[y0:y1, x0 + 15:x1 - 15]
        n = len(prof) // p
        bar = [prof[k * p + (p // 2 - 1) // 2] for k in range(n)]
        gap = [prof[k * p + p // 2 + (p - p // 2 - 1) // 2] for k in range(n - 1)]
        res[f"{o}{p}_contrast"] = round(float(np.mean(gap) - np.mean(bar)), 3)
        res[f"{o}{p}_binerr"] = round(float((bp != ip).mean()), 3)
        res[f"{o}{p}_duty"] = round(float(bp.mean()), 3)
    # 모듈 오류: 모듈 가운데 값을 0.5 로 갈라 이상적인 비트와 비교 (디코더와 무관한 판독 가능성)
    for kind, m, geo in codes:
        for name, im in (("clean", g), ("bin", binary.astype(np.float32) / 255)):
            if kind == "ean":
                bx, by, bits = geo
                prof = im[by + 20:by + 90, :].mean(axis=0)
                got = [prof[int(bx + (i + 0.5) * m)] < 0.5 for i in range(len(bits))]
                res[f"ean{m}_{name}"] = int(sum(gb != (b == "1") for gb, b in zip(got, bits)))
            else:
                qx, qy, mat = geo
                ys = (qy + (np.arange(mat.shape[0]) + 0.5) * m).astype(int)
                xs = (qx + (np.arange(mat.shape[1]) + 0.5) * m).astype(int)
                got = im[np.ix_(ys, xs)] < 0.5
                res[f"qr{m}_{name}"] = int((got != mat).sum())
    if tbox is not None and ideal_full is not None:
        x0, y0, x1, y1 = tbox
        it = ideal_full[y0:y1, x0:x1] < 0.5
        bt = binary[y0:y1, x0:x1] < 128
        ct = g[y0:y1, x0:x1] < 0.5
        res["text_bin_bias"] = round(float(bt.sum() / max(it.sum(), 1)), 3)   # 1 이면 획 굵기 그대로, 크면 굵어짐
        res["text_clean_bias"] = round(float(ct.sum() / max(it.sum(), 1)), 3)
        res["text_bin_err"] = round(float((bt != it).sum() / max(it.sum(), 1)), 3)
    return res


SCENES = [("sharp", 0.0, 0.0, 1.5), ("blur0.7", 0.7, 0.0, 2.0), ("blur1.0", 1.0, 0.25, 2.0), ("blur1.4", 1.4, 0.35, 2.5)]


def run(save=None, decode_input=True):
    rows = []
    vis = []
    for name, sigma, light, noise in SCENES:
        rng = np.random.default_rng(0)
        ideal, groups, codes, tbox = draw_chart()
        img = camera(ideal, sigma, light, noise, rng)
        ideal1 = cv2.resize(ideal, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        clean, binary, info = enhance(img, crop=False)
        row = {"scene": name}
        if decode_input:
            # 입력 자체(그림자 그대로)의 대비·디코딩: 후처리가 잃는 것과 원래 없는 것을 가른다
            inp = measure(img, np.where(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 0.5 * 225, 0, 255).astype(np.uint8),
                          groups, codes)
            row.update({"in_" + k: v for k, v in inp.items() if "contrast" in k})
        row.update(measure(clean, binary, groups, codes, tbox, ideal1))
        rows.append(row)
        kc = os.path.join(save, f"kt_{name}_clean.png") if save else ""
        if kc and os.path.exists(kc):
            # 앱(Kotlin) 결과: TmpMtfTest 가 같은 입력(<scene>_in.png)으로 만든 것
            rk = {"scene": name + "/app"}
            rk.update(measure(cv2.imread(kc), cv2.imread(os.path.join(save, f"kt_{name}_bin.png"), 0), groups, codes,
                              tbox, ideal1))
            rows.append(rk)
        if save:
            os.makedirs(save, exist_ok=True)
            cv2.imwrite(os.path.join(save, f"{name}_in.png"), img)
            cv2.imwrite(os.path.join(save, f"{name}_clean.png"), clean)
            cv2.imwrite(os.path.join(save, f"{name}_bin.png"), binary)
        crop = (slice(70, 680), slice(40, 1240))
        vis.append(np.vstack([img[crop], clean[crop], cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)[crop]]))
    return rows, vis


def resample_check():
    """기하 펴기의 다시 표본화가 깎는 대비: 기울어진 장면을 원근으로 되돌리고(1번), 곡면 펴기처럼 한 번 더 옮긴다(2번)."""
    rng = np.random.default_rng(0)
    ideal, groups, _, _ = draw_chart()
    img = camera(ideal, 0.7, 0.0, 1.0, rng)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[60, 40], [w - 30, 70], [w - 80, h - 30], [20, h - 60]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_CUBIC)
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.3)

    def contrast(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        out = {}
        for o, p, (x0, y0, x1, y1) in groups:
            if o != "v" or p not in (4, 6, 8):
                continue
            prof = g[y0 + 20:y1 - 20, x0:x1].mean(axis=0)
            n = len(prof) // p
            bar = [prof[k * p + (p // 2 - 1) // 2] for k in range(n)]
            gap = [prof[k * p + p // 2 + (p - p // 2 - 1) // 2] for k in range(n - 1)]
            out[p] = round(float(np.mean(gap) - np.mean(bar)), 2)
        return out
    rows = [{"interp": "none", "passes": 0, **contrast(img)}]
    for name, fl in (("linear", cv2.INTER_LINEAR), ("cubic", cv2.INTER_CUBIC), ("lanczos", cv2.INTER_LANCZOS4)):
        back = cv2.warpPerspective(photo, np.linalg.inv(Hm), (w, h), flags=fl)
        rows.append({"interp": name, "passes": 1, **contrast(back)})
        rows.append({"interp": name, "passes": 2, **contrast(cv2.remap(back, mx, my, fl))})
    for r in rows:
        print(f"resample {r['interp']:8s} x{r['passes']}  p4 {r[4]:.2f}  p6 {r[6]:.2f}  p8 {r[8]:.2f}")
    return rows


def summary(rows):
    print(f"{'scene':9s} " + " ".join(f"{p:>5d}" for p in PERIODS) + "   (v 대비 입력→결과 | 이진 오차)")
    for r in rows:
        c = " ".join(f"{r.get(f'in_v{p}_contrast', r[f'v{p}_contrast']):.2f}>{r[f'v{p}_contrast']:.2f}|{r[f'v{p}_binerr']:.2f}" for p in PERIODS)
        print(f"{r['scene']:9s} {c}")
        print(f"{'':9s} h: " + " ".join(f"{r[f'h{p}_contrast']:.2f}|{r[f'h{p}_binerr']:.2f}" for p in PERIODS)
              + f"  모듈오류 ean2,3 {r['ean2_clean']},{r['ean3_clean']}/{r['ean2_bin']},{r['ean3_bin']}"
              + f" qr3,4 {r['qr3_clean']},{r['qr4_clean']}/{r['qr3_bin']},{r['qr4_bin']}"
              + f"  글 굵기 clean {r['text_clean_bias']} bin {r['text_bin_bias']} (오류 {r['text_bin_err']})")


def before_after(new_dir, old_dir, scene="blur1.0"):
    """그림: 입력 / 전 컬러 / 후 컬러 / 전 이진 / 후 이진 (막대 묶음과 바코드 부분)."""
    crop = (slice(70, 650), slice(40, 1000))
    tiles = []
    for label, path in (("input", f"{new_dir}/{scene}_in.png"), ("before: clean", f"{old_dir}/{scene}_clean.png"),
                        ("after: clean", f"{new_dir}/{scene}_clean.png"), ("before: binary", f"{old_dir}/{scene}_bin.png"),
                        ("after: binary", f"{new_dir}/{scene}_bin.png")):
        im = cv2.imread(path)
        t = cv2.resize(im[crop], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cv2.putText(t, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(np.pad(t, ((0, 6), (0, 0), (0, 0)), constant_values=255))
    cv2.imwrite(os.path.join(FIGURES, "mtf_eval.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    rows, vis = run(save)
    summary(rows)
    with open(os.path.join(RESULTS, "mtf_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    resample_check()
    if save and "--before" in sys.argv:
        # 전(이전 커밋으로 --save 한 폴더)과 비교한 그림
        before_after(save, sys.argv[sys.argv.index("--before") + 1])
