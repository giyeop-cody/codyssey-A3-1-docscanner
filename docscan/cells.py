"""(7차 보강 2) 표 칸의 옅은 음영 찾기: 표의 선을 사이에 둔 밝기 비로 칸마다 반사율을 푼다.

근거 (Retinex, Land & McCann 1971 의 '경계에서의 비'):
    밝기 I = 반사율 R × 조명 S.  표의 선은 1~3px 로 가늘어 선 양쪽의 조명은 같다고 볼 수 있다 (S_a ≈ S_b).
    그러면 I_a / I_b = R_a / R_b: 선 양쪽의 밝기 비는 그림자와 상관없이 두 칸의 반사율 비다.
    칸(선으로 나뉜 영역)마다 미지수 x_i = log R_i 를 두고, 맞닿은 칸 쌍마다 x_a - x_b = d_ab (선 양쪽 log 밝기 차의
    중앙값) 를 세운 뒤, 가장 큰 영역(표 밖의 종이) x = 0 을 고정하여 최소제곱으로 푼다.
    → 종이보다 2% 만 어두운 칸도, 대각선 그림자가 가로지르는 표에서도 칸의 음영을 잰다.

이 모듈은 칸마다 (반사율 색, 칸 마스크) 를 돌려줄 뿐이고, 출력에 칠하는 것은 enhance.py 가 한다.
"""
from __future__ import annotations

import cv2
import numpy as np

LINE_LEN = 0.05      # 표의 선: 이 길이(긴 변 비율) 이상 곧게 이어진 어두운 획
SHORT_LEN = 0.015    # 두 긴 선을 잇는 짧은 선의 최소 길이
GAP = 0.012         # 선 방향으로 이만큼(긴 변 비율)의 끊김은 잇는다
INK_LOCAL = 0.88     # 어두운 획: 국소 평균의 이 비율보다 어두운 픽셀
CELL_MIN = 0.0006    # 칸 면적 하한 (화면 비율): 글자 속 구멍 같은 작은 영역은 뺀다
CELL_MAX = 0.2       # 칸 면적 상한: 이보다 크면 칸이 아니라 종이 바탕
CELL_TONE = 0.025    # 종이보다 이만큼(가장 어두운 채널) 넘게 어두운 칸을 음영 칸으로 본다
CELL_DARK = 0.6     # 이보다 어두운 '칸'은 칸이 아니라 물체(집게)다. 진한 면은 경계로 찾는다 (enhance)
SPREAD = 0.03       # 선을 따라 잰 log 비의 사분위 범위가 이보다 크면 섞인 영역
PAIR_MIN = 8         # 칸 쌍의 비를 믿으려면 선을 따라 이만큼 이상 표본이 있어야 한다
SCALE = 0.5


def table_cells(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(라벨 지도(원래 크기, 0 = 음영 칸 아님), 칸별 반사율 색 [n, 3], 정보)."""
    h, w = img.shape[:2]
    sm = cv2.resize(img, (max(8, int(w * SCALE)), max(8, int(h * SCALE))), interpolation=cv2.INTER_AREA)
    sh, sw = sm.shape[:2]
    L = max(sh, sw)
    g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = int(0.03 * L) | 1
    ink = (g < INK_LOCAL * cv2.blur(g, (k, k))).astype(np.uint8)
    # 표의 선은 가늘다: 굵은 어두운 덩어리(그림자 띠, 집게, 진한 면)는 선 후보에서 뺀다
    thick = cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((3, 3), np.uint8))
    ink &= (thick == 0).astype(np.uint8)
    n = max(9, int(LINE_LEN * L))
    # 가는 선은 축소하면 끊긴다: 선 방향으로 짧게 닫아 이은 뒤 긴 열림으로 직선만 남긴다
    gap = max(3, int(GAP * L)) | 1
    inkh = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
    inkv = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    hl = cv2.morphologyEx(inkh, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
    vl = cv2.morphologyEx(inkv, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    # 칸 사이의 짧은 선(한 줄 높이의 세로선 등)은 글자 획과 길이가 비슷하다:
    # 양 끝이 모두 긴 선에 닿는(두 긴 선을 잇는) 짧은 곧은 선만 표의 선으로 인정한다
    ns = max(5, int(SHORT_LEN * L))
    for long_, ker, ends in ((hl, (ns, 1), "v"), (vl, (1, ns), "h")):
        short = cv2.morphologyEx(inkv if ends == "v" else inkh, cv2.MORPH_OPEN, np.ones(ker, np.uint8))
        near = cv2.dilate(long_, np.ones((5, 5), np.uint8)) > 0
        m, cc, st, _ = cv2.connectedComponentsWithStats(short, 8)
        add = np.zeros_like(short)
        for i in range(1, m):
            x, y, ww, hh, _ = st[i]
            if ends == "v":
                ok = near[y, x:x + ww].any() and near[y + hh - 1, x:x + ww].any() and ww <= 6
            else:
                ok = near[y:y + hh, x].any() and near[y:y + hh, x + ww - 1].any() and hh <= 6
            if ok:
                add[cc == i] = 1
        if ends == "v":
            vl = vl | add
        else:
            hl = hl | add
    lines = cv2.dilate(hl | vl, np.ones((3, 3), np.uint8))
    info = {"h_lines": int(hl.any(axis=1).sum()), "v_lines": int(vl.any(axis=0).sum())}
    empty = (np.zeros((h, w), np.int32), np.zeros((0, 3), np.float32), info)
    if not (hl.any() and vl.any()):
        return empty
    nreg, lab = cv2.connectedComponents((lines == 0).astype(np.uint8), connectivity=4)
    # 글자를 지운 밝기 (글자 획보다 큰 닫힘) — 선 바로 옆 표본에 글자가 끼지 않게
    ks = max(3, int(0.012 * L)) | 1
    tf = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    lg = np.log(tf.astype(np.float32) + 1)
    # 선 양쪽 표본: 가로선은 위·아래, 세로선은 왼·오른쪽으로 d 만큼 떨어진 점
    pa, pb, dv = [], [], []
    for mask, (dy, dx) in ((hl, (1, 0)), (vl, (0, 1))):
        ys, xs = np.nonzero(mask)
        ys, xs = ys[::2], xs[::2]
        done = np.zeros(len(ys), bool)
        for d in range(2, 8):
            y0, x0, y1, x1 = ys - d * dy, xs - d * dx, ys + d * dy, xs + d * dx
            ok = (~done) & (y0 >= 0) & (x0 >= 0) & (y1 < sh) & (x1 < sw)
            a = np.where(ok, lab[np.clip(y0, 0, sh - 1), np.clip(x0, 0, sw - 1)], 0)
            b = np.where(ok, lab[np.clip(y1, 0, sh - 1), np.clip(x1, 0, sw - 1)], 0)
            ok &= (a > 0) & (b > 0) & (a != b)
            if ok.any():
                pa.append(a[ok]); pb.append(b[ok])
                dv.append(lg[y0[ok], x0[ok]] - lg[y1[ok], x1[ok]])
                done |= ok
    if not pa:
        return empty
    pa, pb, dv = np.concatenate(pa), np.concatenate(pb), np.concatenate(dv)
    lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
    dv = np.where((pa == lo)[:, None], dv, -dv)                        # 항상 x_lo - x_hi
    key = lo.astype(np.int64) * nreg + hi
    order = np.argsort(key)
    key, lo, hi, dv = key[order], lo[order], hi[order], dv[order]
    uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
    rows, spread = [], {}
    for s0, c in zip(start, cnt):
        if c < PAIR_MIN:
            continue
        seg = dv[s0:s0 + c]
        # 선을 따라 비가 고르지 않으면(한쪽이 회색 머리줄+흰 본문으로 섞인 영역) 그 영역은 한 색의 칸이 아니다
        q = np.percentile(seg.mean(axis=1), [25, 75])
        iqr = float(q[1] - q[0])
        # (24차) 섞인 쌍은 풀이에 넣지 않는다. 선이 안 보이는 진한 칸들이 종이와 한 영역으로 합쳐지면(명도 단계 띠),
        # 그 영역과 옆 칸의 비는 칸 경계 쪽(옆 진한 칸)과 띠 위아래(종이) 표본이 섞여 중앙값이 엉뚱한 쪽을 고른다.
        # 섞인 영역의 판정도 '모든 쌍이 섞였을 때' 로 바꾼다: 한 쌍만 섞였으면 섞인 쪽은 상대 영역일 수 있다.
        if iqr <= SPREAD:
            rows.append((lo[s0], hi[s0], np.median(seg, axis=0), c))
        for r in (lo[s0], hi[s0]):
            spread[r] = min(spread.get(r, np.inf), iqr)
    if not rows:
        return empty
    areas = np.bincount(lab.ravel(), minlength=nreg)
    areas[0] = 0
    # (11차) 바탕은 가장 넓은 영역이 아니라 가장 밝은 영역, 즉 종이다. 표가 페이지 대부분을 덮으면 표 칸이
    # 가장 넓어서 기준이 되고, 그 칸의 색이 1 에 가깝게 나온다(회색 표가 하얗게 날아간다).
    total = sh * sw
    med = np.full(nreg, -np.inf, np.float32)
    for r in range(1, nreg):
        if areas[r] > 0.02 * total:
            med[r] = float(np.median(lg[lab == r].mean(axis=1)))
    anchor = int(np.argmax(med)) if np.isfinite(med).any() else int(np.argmax(areas))
    used = sorted({r[0] for r in rows} | {r[1] for r in rows} | {anchor})
    idx = {r: i for i, r in enumerate(used)}
    A = np.zeros((len(rows) + 1, len(used)), np.float32)
    B = np.zeros((len(rows) + 1, 3), np.float32)
    for j, (a, b, d, c) in enumerate(rows):
        wgt = np.sqrt(c)
        A[j, idx[a]], A[j, idx[b]] = wgt, -wgt
        B[j] = wgt * d
    A[-1, idx[anchor]] = 100.0                                          # x_anchor = 0
    x, *_ = np.linalg.lstsq(A, B, rcond=None)
    refl = np.exp(x)
    # 바탕(anchor)과 이어진 칸만 믿는다: 그래프에서 anchor 에 닿지 않는 칸은 기준이 없다
    adj = {}
    for a, b, _, _ in rows:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    seen, stack = {anchor}, [anchor]
    while stack:
        for v in adj.get(stack.pop(), ()):
            if v not in seen:
                seen.add(v); stack.append(v)
    # (22차) 밝기 중앙값은 조명을 탄다: 옅은 회색 칸이 밝게 비친 곳에 있으면 그늘진 종이보다 밝아 기준이 되고,
    # 종이가 1.05 로 풀려 그 칸은 '종이'가 된다(0.95 회색 칸이 지워짐). 이어진 넓은 영역 중 풀린 반사율이 가장
    # 밝은 쪽(= 종이)으로 기준을 다시 잡는다.
    big = [r for r in used if r in seen and areas[r] > 0.02 * total]
    if big:
        top = max(big, key=lambda r: float(x[idx[r]].mean()))
        if top != anchor:
            x = x - x[idx[top]]
            refl = np.exp(x)
            anchor = top
    sel = np.zeros(nreg, np.int32)
    colors = []
    for r in used:
        if r == anchor or r not in seen:
            continue
        R = refl[idx[r]]
        if not (CELL_MIN * total <= areas[r] <= CELL_MAX * total):
            continue
        if 1 - R.min() < CELL_TONE or R.max() > 1.05 or R.min() < CELL_DARK or spread.get(r, 0) > SPREAD:
            continue
        colors.append(np.clip(R, 0, 1))
        sel[r] = len(colors)
    info["cells"] = len(colors)
    if not colors:
        return empty
    # 칸이 화면 테두리에 닿으면 표 칸이 아니다 (종이 밖, 화면 끝 그림자)
    m = sel[lab]
    for i in range(1, len(colors) + 1):
        ys, xs = np.nonzero(m == i)
        if ys.min() == 0 or xs.min() == 0 or ys.max() == sh - 1 or xs.max() == sw - 1:
            m[m == i] = 0
    full = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    info["cells"] = int(len(np.unique(full)) - 1)
    return full, np.array(colors, np.float32), info
