"""(24차) 레이아웃 분석: 글 블록·문단, 표, 그림(사진 / 그래프·도표)을 나눈다. 학습 없이 연결 성분과 빈칸으로.

입력은 펴진(또는 원근만 편) 컬러 영상. 휜 페이지에서도 쓰려고 투영(projection) 대신 연결 성분을 이어 붙인다.

1) 글자 크기 h_c: 이진 영상 연결 성분 높이의 중앙값 (글자 크기 범위 안의 것만).
2) 성분 분류: 글자(높이 ≤ 3 h_c, 폭 ≤ 6 h_c), 선(가로·세로로 길고 얇음), 큰 성분(그 밖: 사진 덩어리, 도형 윤곽, 곡선).
   사진처럼 이진화로 잡히지 않는 굵은 내용은 종이에서 벗어난 넓은 영역(밝기 표준편차·채도)으로 따로 찾는다.
3) 글 줄: 글자 성분을 가로로 h_c 의 GAP_X 배까지 이어 붙인다 (단어 사이는 잇고 단 사이 여백(gutter)은 끊는다).
4) 블록: 글 줄을 세로로 이어 붙인다. 줄 간격의 PARA_GAP 배를 넘는 빈칸이나 들여쓰기에서 문단을 끊는다.
5) 표: 가로선 2개 이상 + 세로선 2개 이상이 이루는 격자 (cells.py 와 같은 선 검출).
   그림: 큰 성분·사진 영역 (+ 그 안의 글자 = 축 이름, 범례). 그림 중 길게 수직으로 만나는 두 선(축)이 있으면 그래프.
반환: Layout(blocks=[Block(kind, box, lines, paragraphs)], char_h, ...)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .preprocess import scan_binarize

GAP_X = 1.6        # 같은 줄로 이을 가로 빈칸 (글자 높이 배): 단어 사이 ~0.5, 단 사이 여백 ≥ 2
LINE_OVERLAP = 0.4  # 두 글 줄 조각이 같은 줄이려면 세로로 겹치는 비율
PARA_GAP = 1.5     # 문단 사이: 줄 간격 중앙값의 이 배를 넘는 빈칸
INDENT = 1.5       # 들여쓰기: 블록 왼쪽 끝보다 글자 높이의 이 배 이상 들어간 첫 줄
BLOCK_GAP = 2.5    # 서로 다른 블록: 글자 높이의 이 배를 넘는 세로 빈칸
FIG_MIN = 0.004    # 그림 영역 최소 면적 (화면 비율)
FRAME = 0.35      # 이보다 넓게(화면 비율) 감싸는 격자는 표가 아니라 테두리
PHOTO_STD = 18.0   # 사진: 창 안 밝기 표준편차 (종이·글자 블록보다 크고 고르게 퍼짐)
PHOTO_FLAT = 0.25  # 사진 판정용 그림자 제거 창 (화면 긴 변 비율): 글 판정용(3%)이면 그보다 큰 사진이 종이색으로 지워진다


@dataclass
class Block:
    kind: str                      # text / table / figure / graph / photo
    box: tuple                     # (x0, y0, x1, y1)
    lines: list = field(default_factory=list)       # 글 줄 상자들
    paragraphs: list = field(default_factory=list)  # 문단 상자들 (글 블록)


@dataclass
class Layout:
    blocks: list
    char_h: float
    n_cc: int
    rules_h: np.ndarray | None = None   # (26차) 가로선 마스크 (표의 선, 그래프 축, 테두리): 펴기에서 '곧아야 할 선'


def _boxes_overlap_y(a, b):
    lo, hi = max(a[1], b[1]), min(a[3], b[3])
    return max(0, hi - lo) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _photo_mask(img: np.ndarray, ch: float) -> np.ndarray:
    """이진화로 잡히지 않는 굵은 내용(사진, 칠한 그림): 넓은 창의 밝기 표준편차가 크거나 채도가 높은 덩어리."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = max(9, int(2 * ch) | 1)
    mu = cv2.blur(g, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - mu * mu, 0))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = cv2.blur(hsv[..., 1].astype(np.float32), (k, k))
    paper = np.percentile(g, 90)
    dark = mu < 0.75 * paper
    deep = mu < 0.6 * paper                     # 넓게 진한 무채색 면 (명도 단계 띠의 진한 쪽, 흑백 사진): 글자 줄은 열림에 사라진다
    m = ((sd > PHOTO_STD) & (dark | (sat > 60))) | (dark & (sat > 40)) | deep
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))


def _rules(ink: np.ndarray, ch: float):
    """가로·세로 선 (표의 선, 그래프 축, 도형 테두리) 마스크."""
    n = max(9, int(6 * ch))
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    return hl, vl


def _flatten(img: np.ndarray, frac: float = 0.03) -> np.ndarray:
    """그림자를 대충 나눠 없앤다 (글자보다 큰 닫힘 = 종이 밝기). 사진 판정이 그림자에 속지 않게.
    닫힘 창보다 큰 고른 면(큰 사진의 어두운 부분)도 같이 지워지므로 사진 판정에는 넓은 창(PHOTO_FLAT)을 쓴다."""
    h, w = img.shape[:2]
    k = max(15, int(frac * max(h, w)) | 1)
    small = cv2.resize(img, (w // 4 + 1, h // 4 + 1), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 4 | 1, k // 4 | 1)))
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(img.astype(np.float32) / np.maximum(bg, 1) * 240, 0, 255).astype(np.uint8)


def analyze(img: np.ndarray, binary: np.ndarray | None = None, _depth: int = 0) -> Layout:
    h, w = img.shape[:2]
    if _depth == 0:
        pimg = _flatten(img, PHOTO_FLAT)
        img = _flatten(img)
    else:
        pimg = img
    if binary is None:
        binary = scan_binarize(img)
    ink = (binary < 128).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    ws = st[1:, cv2.CC_STAT_WIDTH]
    ok = (hs >= 4) & (hs <= 0.05 * h) & (ws <= 0.1 * w)
    ch = float(np.median(hs[ok])) if ok.sum() >= 20 else max(8.0, 0.012 * h)
    hl, vl = _rules(ink, ch)
    rules = (hl | vl) > 0
    # 성분 분류
    chars, bigs = [], []
    on_rule = np.zeros(n, bool)
    on_rule[np.unique(cc[rules])] = True
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 3:
            continue
        if on_rule[i] and (bw > 6 * ch or bh > 6 * ch):
            continue                                   # 선 (표·축·테두리): 따로 다룬다
        if bh <= 3 * ch and bw <= 6 * ch and bh >= 0.3 * ch:
            chars.append((x, y, x + bw, y + bh))
        elif bh > 3 * ch or bw > 6 * ch:
            bigs.append((x, y, x + bw, y + bh))
    # 그림 영역: 큰 성분 + 사진 + 표가 아닌 선 묶음
    fig = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1) in bigs:
        fig[y0:y1, x0:x1] = 1
    pm = _photo_mask(pimg, ch)
    fig |= pm
    # 표: 가로선·세로선이 서로 걸친 격자 덩어리
    grid = cv2.dilate((hl | vl), np.ones((5, 5), np.uint8))
    tables, frames, boxes = [], [], []
    ng, gcc, gst, _ = cv2.connectedComponentsWithStats(grid, 8)
    for i in range(1, ng):
        x, y, bw, bh, a = gst[i]
        if bw < 8 * ch or bh < 3 * ch:
            continue
        sub_h = hl[y:y + bh, x:x + bw] & (gcc[y:y + bh, x:x + bw] == i)
        sub_v = vl[y:y + bh, x:x + bw] & (gcc[y:y + bh, x:x + bw] == i)
        nh = int((sub_h.any(axis=1)).sum() > 0) and cv2.connectedComponents(cv2.dilate(sub_h, np.ones((3, 1), np.uint8)))[0] - 1
        nv = int((sub_v.any(axis=0)).sum() > 0) and cv2.connectedComponents(cv2.dilate(sub_v, np.ones((1, 3), np.uint8)))[0] - 1
        if nh >= 2 and nv >= 2 and bw * bh > FRAME * h * w:
            frames.append((x, y, x + bw, y + bh))      # 화면 대부분을 감싸는 테두리(종이 가장자리, 구획선): 안쪽을 다시 본다
        elif nh >= 2 and nv >= 2 and (nh >= 3 or nv >= 3):
            tables.append((x, y, x + bw, y + bh))
        elif nh >= 2 and nv >= 2:
            boxes.append((x, y, x + bw, y + bh))       # 칸 하나짜리 상자 (글 상자, 도표의 상자)
        else:
            fig[y:y + bh, x:x + bw] |= ((sub_h | sub_v) > 0).astype(np.uint8)
    # 상자가 여럿 모여 있으면(가까이 나란히) 도표: 상자와 그 사이(화살표)를 그림으로 본다
    if len(boxes) >= 2:
        bm = np.zeros((h, w), np.uint8)
        for (x0, y0, x1, y1) in boxes:
            bm[y0:y1, x0:x1] = 1
        bm = cv2.dilate(bm, np.ones((int(3 * ch) | 1, int(3 * ch) | 1), np.uint8))
        nb, bcc = cv2.connectedComponents(bm, 8)
        cnt = np.bincount([bcc[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2] for b in boxes], minlength=nb)
        for b in boxes:
            if cnt[bcc[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2]] >= 2:
                fig[b[1]:b[3], b[0]:b[2]] = 1
        fig |= (bm & np.isin(bcc, np.nonzero(cnt >= 2)[0])).astype(np.uint8) & ink
    k = max(3, int(1.5 * ch) | 1)
    fig = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    for (x0, y0, x1, y1) in tables:
        fig[y0:y1, x0:x1] = 0
    blocks = []
    char_mask = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1) in chars:
        char_mask[y0:y1, x0:x1] = 1
    nf, fcc, fst, _ = cv2.connectedComponentsWithStats(fig, 8)
    for i in range(1, nf):
        x, y, bw, bh, a = fst[i]
        if bw * bh < FIG_MIN * h * w:
            continue
        box = (x, y, x + bw, y + bh)
        sl = (slice(y, y + bh), slice(x, x + bw))
        sub_h = hl[sl] > 0
        sub_v = vl[sl] > 0
        photo = pm[sl].mean() > 0.5
        # 글자만 든 선 영역(테두리 상자 안의 글)은 그림이 아니다: 선과 글자를 뺀 잉크가 거의 없으면 글로 둔다
        other = ink[sl].astype(bool) & ~(sub_h | sub_v) & ~(char_mask[sl] > 0)
        if not photo and other.sum() < 0.1 * max(1, (ink[sl] & ~(sub_h | sub_v)).sum()):
            continue
        # 그래프: 긴 가로선과 긴 세로선이 한 끝에서 만난다 (축). 도표(상자·화살표)도 선이 많지만 축 모양이 아니다.
        axis = sub_h.sum(axis=1).max(initial=0) > 0.5 * bw and sub_v.sum(axis=0).max(initial=0) > 0.5 * bh
        blocks.append(Block("photo" if photo else ("graph" if axis else "figure"), box))
    for t in tables:
        blocks.append(Block("table", t))
    occupied = np.zeros((h, w), bool)
    for b in blocks:
        x0, y0, x1, y1 = b.box
        occupied[y0:y1, x0:x1] = True
    # 글 줄: 그림·표 밖의 글자 성분을 가로로 잇는다. 세로선(표의 칸, 구획선)은 넘지 않는다.
    rule_v = cv2.dilate(vl, np.ones((1, 3), np.uint8)) > 0
    rule_h = cv2.dilate(hl, np.ones((3, 1), np.uint8)) > 0
    cm = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1) in chars:
        cy = (y0 + y1) // 2
        if not occupied[cy, (x0 + x1) // 2]:
            cm[max(y0, cy - int(0.35 * ch)):min(y1, cy + int(0.35 * ch)) + 1, x0:x1] = 1   # 줄 가운데 띠만: 위아래 줄이 붙지 않게
    gx = max(3, int(GAP_X * ch) | 1)
    lm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, np.ones((1, gx), np.uint8))
    lm[rule_v | occupied] = 0
    nl, lcc, lst, _ = cv2.connectedComponentsWithStats(lm, 8)
    lines = []
    for i in range(1, nl):
        x, y, bw, bh, a = lst[i]
        if bw >= 2 * ch:
            lines.append((x, int(y - 0.6 * ch), x + bw, int(y + bh + 0.6 * ch)))
    # 블록: 줄을 세로로 이어 붙인다 (BLOCK_GAP 안). 가로선(표 경계, 구획선)과 그림은 넘지 않는다.
    bm = np.zeros((h, w), np.uint8)
    for (x0, y0, x1, y1) in lines:
        bm[max(0, y0):y1, x0:x1] = 1
    gy = max(3, int(BLOCK_GAP * ch * 0.5) | 1)
    bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((gy, 1), np.uint8))
    bm[rule_h | occupied] = 0
    nb, bcc2, bst, _ = cv2.connectedComponentsWithStats(bm, 8)
    groups = {}
    for L in lines:
        cy, cx = min(h - 1, max(0, (L[1] + L[3]) // 2)), (L[0] + L[2]) // 2
        k_ = bcc2[cy, cx]
        if k_ == 0:
            continue
        groups.setdefault(k_, []).append(L)
    for k_, ls in groups.items():
        ls.sort(key=lambda L: (L[1], L[0]))
        bx = ls[0]
        for L in ls[1:]:
            bx = _union(bx, L)
        blk = Block("text", bx, lines=ls)
        blk.paragraphs = _paragraphs(ls, bx, ch)
        blocks.append(blk)
    return Layout(blocks=blocks, char_h=ch, n_cc=n - 1, rules_h=hl)


def _paragraphs(ls, bx, ch):
    """줄 간격이 평소의 PARA_GAP 배를 넘거나, 첫 줄이 들여쓰기 되었거나, 앞 줄이 짧게 끝나면 새 문단."""
    if len(ls) == 1:
        return [bx]
    gaps = np.array([ls[i + 1][1] - ls[i][3] for i in range(len(ls) - 1)], float)
    pitch = np.array([ls[i + 1][1] - ls[i][1] for i in range(len(ls) - 1)], float)
    gmed = float(np.median(gaps)) if len(gaps) else ch
    pmed = float(np.median(pitch)) if len(pitch) else 2 * ch
    paras, cur = [], ls[0]
    for i in range(1, len(ls)):
        prev, L = ls[i - 1], ls[i]
        gap = L[1] - prev[3]
        indent = L[0] - bx[0] > INDENT * ch and prev[0] - bx[0] < 0.5 * ch
        short_prev = (bx[2] - prev[2]) > 0.25 * (bx[2] - bx[0])
        big_gap = gap > max(PARA_GAP * gmed, gmed + 0.5 * ch) or (L[1] - prev[1]) > 1.4 * pmed
        if big_gap or (indent and short_prev) or (indent and i > 0 and gap > gmed):
            paras.append(cur)
            cur = L
        else:
            cur = _union(cur, L)
    paras.append(cur)
    return paras


COLORS = {"text": (60, 160, 60), "table": (200, 120, 0), "figure": (0, 0, 220), "graph": (200, 0, 200), "photo": (0, 160, 255)}


def draw(img: np.ndarray, lay: Layout) -> np.ndarray:
    out = img.copy()
    for b in lay.blocks:
        c = COLORS.get(b.kind, (128, 128, 128))
        x0, y0, x1, y1 = b.box
        cv2.rectangle(out, (x0, y0), (x1, y1), c, 3)
        cv2.putText(out, b.kind, (x0 + 4, max(14, y0 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        for p in b.paragraphs:
            cv2.rectangle(out, (p[0] - 3, p[1] - 3), (p[2] + 3, p[3] + 3), (0, 200, 200), 1)
    return out
