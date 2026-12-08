"""(7차) 펴진 결과의 후처리: 배경 띠 제거, 그림자 제거, 구김 자국 제거, 노이즈 제거, 글자 선명화, 빈 여백 자르기.

검출과 dewarp 판단(처짐 측정 등)에는 쓰지 않고 마지막 출력에만 적용한다.

순서와 이유
1. 조명(배경) 추정  B_c = median( close( I_c ) )  (채널마다, 1/4 해상도)
   닫힘(최댓값 성격) 연산이 글자처럼 가는 어두운 획을 지우므로 B 는 '글자 없는 종이 밝기'다.
2. 배경 띠 찾기: 파이프라인이 고른 종이 마스크를 펴진 좌표로 옮겨, 테두리에 닿은 '종이 아님' 덩어리를 지운다.
   마스크가 없을 때만 색으로 추정한다: B 는 글자가 없어 종이와 배경(책상, 천)의 색 차이만 남는다.
   B 의 종이 기준색과 색 거리가 크고 화면 테두리에 닿은 굵은 덩어리 = dewarp 뒤 남은 배경.
   (그림자는 밝기만 바뀌므로 L 에 0.35 가중치: 그림자 속 종이를 배경으로 오인하지 않게)
3. 그림자 제거  r_c = I_c / B_c  (반사율). 그림자, 조명 기울기, 종이 색(누런 종이)이 함께 사라진다.
4. 글자 / 구김 / 노이즈 가르기 (Canny 히스테리시스와 같은 생각):
   r < INK_CORE, 또는 좁고 깊은 획  : 확실한 글자 (씨앗)
   r < FAINT           : 약한 어두운 픽셀. 씨앗 가까이(글자 가장자리)면 살리고, 아니면 지운다.
                         → 씨앗이 없는 옅은 선(구김 자국, 접힌 그늘)과 점 노이즈가 사라진다.
   그 밖               : 종이 (흰색)
5. 글자 선명화: 남긴 글자에 언샤프 마스크.
6. 빈 여백 자르기: 남긴 내용(글자, 사진)의 경계 상자 + 여백.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

INK_CORE = 0.55      # 반사율이 이보다 작으면 확실한 글자 (종이 대비 45% 이상 어두움)
FAINT = 0.86         # 이보다 밝으면 종이. 사이 값은 글자 씨앗 근처일 때만 남긴다
CORE_REACH = 0.004   # 씨앗에서 이 거리(긴 변 비율) 안의 약한 픽셀만 글자 가장자리로 본다
BG_KERNEL = 0.025    # 조명 추정 닫힘 커널 (긴 변 비율): 글자 높이보다 커야 한다
LARGE_KERNEL = 0.12   # 색 도형 자리의 조명을 주변 종이에서 채울 때의 범위 (긴 변 비율)
PAPER_AB = 22.0      # 조명 추정에서 종이로 볼 색도 거리 (Lab a, b). 그림자의 푸른 기(13)보다 크게
BG_DIST = 22.0       # 배경 띠: 종이 기준색과의 색 거리 문턱
BG_BAND = 0.15       # 배경 띠는 가장자리에서 이 비율 안쪽까지만 찾는다
SPECKLE = 0.0015     # 한 변이 이보다 작은(긴 변 비율, 1700px 에서 약 2.5px) 씨앗 덩어리는 점 노이즈로 본다
SHARPEN = 0.6        # 언샤프 마스크 세기
EDGE_GROW = 0.006     # 종이 마스크 경계에서 이만큼(긴 변 비율) 더 지운다: 가장자리 그늘선
CROP_MARGIN = 0.02   # 자를 때 남기는 여백 (긴 변 비율)
THICK = 0.012        # 이보다 굵은 약한 면은 내용(사진, 음영 상자)으로 보고 남긴다 (긴 변 비율)
STROKE = 0.008       # 획 깊이를 재는 닫힘 커널 (긴 변 비율): 작은 글씨 획보다 굵게
DEPTH = 0.22         # 주변보다 이만큼 어두운 좁은 획은 글자 씨앗
LOCAL_INK = 0.012    # 글자 대비를 늘릴 때 획 중심(국소 최솟값)을 찾는 범위 (긴 변 비율)
CHROMA = 0.15        # 반사율의 채널 간 차이가 이보다 크면 색이 있는 내용으로 보고 남긴다


@dataclass
class EnhanceInfo:
    border_frac: float = 0.0           # 배경 띠로 지운 면적 비율
    crease_frac: float = 0.0           # 구김·노이즈로 지운 약한 픽셀 비율
    speckles: int = 0                  # 지운 점 노이즈 덩어리 수
    crop: tuple | None = None          # (x0, y0, x1, y1), 원래 크기 기준
    notes: list = field(default_factory=list)


def _odd(k: int) -> int:
    k = max(3, int(k))
    return k if k % 2 else k + 1


def estimate_background(img: np.ndarray, kernel: float = BG_KERNEL, scale: float = 0.25) -> np.ndarray:
    """채널마다 '글자 없는 종이 밝기'를 추정한다 (닫힘 → 중앙값 → 원래 크기)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    k = _odd(kernel * max(small.shape[:2]))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, ker)
    bg = cv2.medianBlur(bg, _odd(k // 2))
    # (시도 후 제외) 커널보다 큰 검은 도형은 닫힘으로 메워지지 않아 '어두운 조명'으로 보이고 속이 하얗게 빈다.
    # 큰 커널 추정으로 메우면 검은 도형은 살지만, 깊은 그림자(13: 종이 밝기의 34%)도 같은 규칙에 걸려
    # 그림자 경계에 검은 띠가 생겼다. 밝기만으로는 둘을 가를 수 없어 그림자 제거를 택했다.
    k2 = _odd(LARGE_KERNEL * max(small.shape[:2]))
    # 종이와 색도(a, b)가 다른 곳(색 도형, 사진)은 조명이 아니라 내용이다: 그 자리의 조명은 주변 종이에서
    # 정규화 컨볼루션으로 채운다. 그림자는 색도를 거의 바꾸지 않으므로 그대로 조명으로 남는다.
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    bright = lab[..., 0] >= np.percentile(lab[..., 0], 50)
    ref = np.median(lab[bright], axis=0)
    paper = (np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2]) < PAPER_AB).astype(np.float32)
    if 0.2 < paper.mean() < 0.999:
        sig = k2 / 3
        num = cv2.GaussianBlur(bg.astype(np.float32) * paper[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(paper, (0, 0), sig)[..., None]
        fill = num / np.maximum(den, 1e-3)
        bg = np.where(paper[..., None] > 0, bg.astype(np.float32), fill).clip(0, 255).astype(np.uint8)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def border_background(bg: np.ndarray, dist: float = BG_DIST, band: float = BG_BAND) -> np.ndarray:
    """dewarp 뒤 가장자리에 남은 배경(책상, 천, 옆 물체) 마스크. bg 는 estimate_background 결과."""
    h, w = bg.shape[:2]
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    cy0, cy1, cx0, cx1 = int(0.25 * h), int(0.75 * h), int(0.25 * w), int(0.75 * w)
    ref = np.median(lab[cy0:cy1, cx0:cx1].reshape(-1, 3), axis=0)
    d = np.sqrt((0.35 * (lab[..., 0] - ref[0])) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    m = (d > dist).astype(np.uint8)
    # 가장자리 띠 안에서만, 화면 테두리에 닿은 덩어리만
    bh, bw = int(band * h), int(band * w)
    inner = np.zeros_like(m)
    inner[bh:h - bh, bw:w - bw] = 1
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        touches = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        if not touches or area < 0.002 * h * w:
            continue
        comp = lab_cc == i
        if (comp & (inner > 0)).sum() > 0.2 * area:  # 안쪽 깊숙이 들어온 것은 배경 띠가 아니다 (사진, 색 상자)
            continue
        out[comp] = 1
    return out


def border_from_paper_mask(paper: np.ndarray, grow: float = EDGE_GROW) -> np.ndarray:
    """펴진 좌표의 종이 마스크(파이프라인이 고른 것)에서, 화면 테두리에 닿은 '종이 아님' 덩어리.

    종이 가장자리의 그늘선(1~수 px)까지 지우도록 grow(긴 변 비율)만큼 넓힌다.
    """
    h, w = paper.shape[:2]
    non = (paper == 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(non, 8)
    out = np.zeros_like(non)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            out[cc == i] = 1
    k = _odd(grow * max(h, w))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def enhance(warped_bgr: np.ndarray, paper_mask: np.ndarray | None = None, crop: bool = True,
            remove_border: bool = True, remove_crease: bool = True,
            sharpen: bool = True) -> tuple[np.ndarray, np.ndarray, EnhanceInfo]:
    """(깨끗한 컬러, 이진 스캔본, 정보) 를 돌려준다.

    paper_mask: 펴진 좌표의 종이 마스크 (0/1). 주면 그 밖의 테두리 덩어리를 배경으로 지운다.
                없으면 색 기반 추정(border_background)을 쓴다.
    """
    info = EnhanceInfo()
    img = warped_bgr
    h, w = img.shape[:2]
    L = max(h, w)
    bg = estimate_background(img)
    if not remove_border:
        border = np.zeros((h, w), np.uint8)
    elif paper_mask is not None:
        border = border_from_paper_mask(paper_mask)
    else:
        border = border_background(bg)
    info.border_frac = float(border.mean())

    # 3. 그림자 제거: 반사율 r = I / B (채널마다). 배경 띠 위의 B 는 종이가 아니므로 쓰지 않는다.
    r = img.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
    r = np.clip(r, 0, 1.2)
    lum = cv2.cvtColor(np.clip(r * 255 / 1.2, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) * 1.2 / 255

    # 4. 글자 / 구김 / 노이즈
    # 작은 글씨는 흐려서 반사율이 0.6~0.8 에 머문다. 대신 '좁고 깊은' 어두운 획이다:
    # 작은 닫힘(블랙햇)으로 잰 국소 깊이가 크면 씨앗으로 본다. 구김 자국은 넓고 얕아 깊이가 작다.
    sk = _odd(STROKE * L)
    depth = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))) - lum
    core = ((lum < INK_CORE) | ((depth > DEPTH) & (lum < FAINT))).astype(np.uint8)
    core[border > 0] = 0
    n, cc, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    small = np.where(stats[1:, cv2.CC_STAT_AREA] < (SPECKLE * L) ** 2)[0] + 1
    if len(small):
        core[np.isin(cc, small)] = 0
    info.speckles = int(len(small))
    faint = (lum < FAINT) & (border == 0)
    if remove_crease:
        reach = _odd(2 * CORE_REACH * L + 1)
        near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
        # 씨앗이 없어도 지우면 안 되는 것: 굵은 면(사진, 음영 상자)과 색이 있는 픽셀(색 글씨, 도표).
        # 구김 자국은 가늘고 무채색이다.
        tk = _odd(THICK * L)
        thick = cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tk, tk))) > 0
        colorful = (r.max(axis=2) - r.min(axis=2)) > CHROMA
        near = near | thick | colorful
        keep = faint & near
        info.crease_frac = float((faint & ~near).mean())
    else:
        keep = faint
    # 남길 픽셀은 반사율을 [INK_CORE*0.5, FAINT] → [0, 1] 로 늘리고, 나머지는 종이(흰색)
    lo, hi = INK_CORE * 0.5, FAINT
    stretched = np.clip((r - lo) / (hi - lo), 0, 1)
    # 글자는 국소 최솟값(획 중심)을 검정으로: 대비가 낮은 작은 글씨(d12)도 진하게 나온다.
    # 사진·색 내용은 위의 전역 늘이기를 그대로 써서 명암을 보존한다.
    lk = _odd(LOCAL_INK * L)
    rmin = cv2.erode(lum, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lk, lk)))
    rmin = cv2.GaussianBlur(rmin, (0, 0), lk / 2)
    lo_l = np.minimum(rmin, hi - 0.2)[..., None]
    local = np.clip((r - lo_l) / (hi - lo_l), 0, 1)
    if remove_crease:
        text = (~(thick | colorful))[..., None]
        stretched = np.where(text, np.minimum(stretched, local), stretched)
    out = np.ones_like(r)
    out[keep] = stretched[keep]
    out = (out * 255).astype(np.uint8)

    # 5. 글자 선명화 (언샤프 마스크) — 종이는 이미 255 라 변하지 않는다
    if sharpen:
        blur = cv2.GaussianBlur(out, (0, 0), max(0.8, L / 2000))
        out = cv2.addWeighted(out, 1 + SHARPEN, blur, -SHARPEN, 0)

    ink = keep & ((lum < 0.5 * (INK_CORE + FAINT)) | (core > 0))
    binary = np.where(ink, 0, 255).astype(np.uint8)

    # 6. 빈 여백 자르기
    content = ink   # 글자 + 남긴 사진·색 내용
    if crop and content.any():
        ys, xs = np.nonzero(content)
        m = int(CROP_MARGIN * L)
        x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
        y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
        if (x1 - x0) * (y1 - y0) < 0.97 * h * w:
            out, binary = out[y0:y1, x0:x1], binary[y0:y1, x0:x1]
            info.crop = (int(x0), int(y0), int(x1), int(y1))
    return out, binary, info
