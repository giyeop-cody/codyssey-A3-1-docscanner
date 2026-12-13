#!/usr/bin/env python3
"""단계별 시각화 프레젠테이션을 만든다 (docs/pipeline_deck.pptx).

이미지는 scripts/make_deck_images.py 가 먼저 만들어야 한다.
    PYTHONPATH=.:scripts .venv/bin/python scripts/make_deck_images.py
    .venv/bin/python scripts/make_deck.py
"""
from __future__ import annotations

import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "deck_img")
OUT = os.path.join(ROOT, "docs", "pipeline_deck.pptx")

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
INK = RGBColor(0x22, 0x2B, 0x3A)
MUTED = RGBColor(0x5C, 0x6B, 0x82)
ACCENT = RGBColor(0xD1, 0x5F, 0x3C)
PAPER = RGBColor(0xF4, 0xF6, 0xF9)
LINE = RGBColor(0xD8, 0xDE, 0xE7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "맑은 고딕"

W, H = 13.333, 7.5


# ------------------------------------------------------------------ 기본 도구
def _ea(run, name=FONT):
    """한글 글꼴(a:ea)을 지정한다. python-pptx 는 latin 만 넣어 주기 때문."""
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", name)


def text(slide, x, y, w, h, s, size=13, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.35, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = s.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        r.font.name = FONT
        _ea(r)
    return box


def rect(slide, x, y, w, h, fill=PAPER, line=None, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
         radius=0.12):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
    s.shadow.inherit = False
    s.text_frame.word_wrap = True
    return s


def box_text(shape, s, size=11, bold=False, color=INK, spacing=1.15):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
        _ea(r)


def arrow(slide, x1, y1, x2, y2, color=MUTED, lw=1.25):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def picture(slide, path, x, y, w, h, align="center"):
    """상자 안에 들어가도록 비율을 유지해 놓는다. (실제 위치, 크기) 반환."""
    iw, ih = Image.open(path).size
    r = min(w / iw, h / ih)
    pw, ph = iw * r, ih * r
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


# ------------------------------------------------------------------ 슬라이드 뼈대
def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def header(slide, num, title, lead=None):
    if num:
        pill = rect(slide, 0.52, 0.40, 0.66, 0.44, fill=NAVY, radius=0.22)
        box_text(pill, num, size=13, bold=True, color=WHITE)
        tx = 1.32
    else:
        tx = 0.52
    text(slide, tx, 0.36, W - tx - 0.52, 0.52, title, size=25, bold=True, color=NAVY,
         anchor=MSO_ANCHOR.MIDDLE)
    if lead:
        text(slide, 0.52, 0.98, W - 1.04, 0.44, lead, size=13, color=MUTED, spacing=1.2)


def caption(slide, s, y=6.66):
    band = rect(slide, 0, y, W, H - y, fill=PAPER, shape=MSO_SHAPE.RECTANGLE)
    band.line.fill.background()
    text(slide, 0.52, y + 0.16, W - 1.04, H - y - 0.28, s, size=12.5, color=INK, spacing=1.3)


def single(prs, num, title, lead, image, cap, area=(0.52, 1.50, W - 1.04, 5.02)):
    s = new_slide(prs)
    header(s, num, title, lead)
    picture(s, os.path.join(IMG, image), *area)
    caption(s, cap)
    return s


def pair(prs, num, title, lead, items, cap, area=(0.52, 1.50, W - 1.04, 5.02), labels=True):
    s = new_slide(prs)
    header(s, num, title, lead)
    x, y, w, h = area
    gap = 0.16
    cw = (w - gap * (len(items) - 1)) / len(items)
    lab = 0.30 if labels else 0.0
    for i, item in enumerate(items):
        path, lab_txt = (item if isinstance(item, tuple) else (item, None))
        cx = x + i * (cw + gap)
        picture(s, os.path.join(IMG, path), cx, y, cw, h - lab)
        if lab_txt:
            text(s, cx, y + h - lab + 0.04, cw, 0.26, lab_txt, size=11, color=MUTED,
                 align=PP_ALIGN.CENTER)
    caption(s, cap)
    return s


def split(prs, num, title, lead, image, bullets, cap, iw=5.35):
    """왼쪽에 큰 그림, 오른쪽에 '무엇을 보고 있는가' 항목. 세로로 긴 그림이 빈 곳을 만들지 않게 한다."""
    s = new_slide(prs)
    header(s, num, title, lead)
    picture(s, os.path.join(IMG, image), 0.52, 1.50, iw, 5.02, align="left")
    x = 0.52 + iw + 0.45
    y = 1.62
    for head, body in bullets:
        rect(s, x, y + 0.06, 0.10, 0.10, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
        text(s, x + 0.26, y, W - 0.52 - x - 0.26, 0.30, head, size=14, bold=True, color=NAVY)
        hgt = 0.30 * max(1, -(-len(body) // 34))
        text(s, x + 0.26, y + 0.34, W - 0.52 - x - 0.26, hgt, body, size=12, color=MUTED,
             spacing=1.35)
        y += 0.44 + hgt + 0.22
    caption(s, cap)
    return s


def grid(prs, num, title, lead, items, cap, cols=2, area=(0.52, 1.50, W - 1.04, 5.02)):
    s = new_slide(prs)
    header(s, num, title, lead)
    x, y, w, h = area
    gap = 0.16
    lab = 0.28
    rows = -(-len(items) // cols)
    cw = (w - gap * (cols - 1)) / cols
    ch = (h - gap * (rows - 1)) / rows
    for i, item in enumerate(items):
        path, lab_txt = (item if isinstance(item, tuple) else (item, None))
        r, c = divmod(i, cols)
        cx, cy = x + c * (cw + gap), y + r * (ch + gap)
        picture(s, os.path.join(IMG, path), cx, cy, cw, ch - (lab if lab_txt else 0))
        if lab_txt:
            text(s, cx, cy + ch - lab + 0.04, cw, 0.26, lab_txt, size=11, color=MUTED,
                 align=PP_ALIGN.CENTER)
    caption(s, cap)
    return s


# ------------------------------------------------------------------ 목차 흐름도
def flow_slide(prs):
    s = new_slide(prs)
    header(s, "00", "한 장이 출력이 되기까지",
           "검출은 계단식이다. 앞 단계가 통과하면 뒷단계는 부르지 않고, 실패하면 더 비싼 방법으로 내려간다.")

    names = ["사진", "전처리", "L0\n4점", "게이트", "정밀화", "원근 보정", "L2–L5\n보정", "후처리"]
    bw, bh, gap = 1.36, 0.80, 0.26
    total = len(names) * bw + (len(names) - 1) * gap
    x0 = (W - total) / 2
    y0 = 2.02
    xs = []
    for i, n in enumerate(names):
        x = x0 + i * (bw + gap)
        xs.append(x)
        fill = NAVY if i in (0, 7) else (ACCENT if i == 3 else WHITE)
        fg = WHITE if i in (0, 3, 7) else INK
        b = rect(s, x, y0, bw, bh, fill=fill, line=None if fill != WHITE else LINE)
        box_text(b, n, size=11, bold=True, color=fg)
        if i:
            arrow(s, x - gap + 0.04, y0 + bh / 2, x - 0.04, y0 + bh / 2)

    # 분기: 게이트에서 갈라지고 채점 뒤 정밀화에서 다시 만난다
    xg, xr = xs[3] + bw / 2, xs[4] + bw / 2
    by, bh2 = 3.66, 0.66
    l1 = rect(s, xg - 0.58, by, 2.06, bh2, fill=WHITE, line=ACCENT, lw=1.5)
    box_text(l1, "L1 후보 6갈래", size=11, bold=True, color=ACCENT)
    sc = rect(s, xg + 1.76, by, 1.42, bh2, fill=WHITE, line=ACCENT, lw=1.5)
    box_text(sc, "채점 · 선택", size=11, bold=True, color=ACCENT)

    arrow(s, xg, y0 + bh, xg, by - 0.02, color=ACCENT)
    arrow(s, xg + 1.50, by + bh2 / 2, xg + 1.74, by + bh2 / 2, color=ACCENT)
    arrow(s, xg + 3.20, by, xr, y0 + bh + 0.02, color=ACCENT)
    text(s, xg - 1.46, 3.14, 1.34, 0.26, "게이트 미달", size=10, color=ACCENT, bold=True,
         align=PP_ALIGN.RIGHT)
    text(s, xr + 0.10, 3.32, 0.72, 0.26, "채택", size=10, color=ACCENT, bold=True)

    # 곡면 단계 확장: 상자에서 내려와 왼쪽으로 꺾어 확장 행으로
    subs = ["L2 종이 외곽", "L3 경계", "L4 글줄 곡면", "L5 두 프레임"]
    bw2, gap2 = 1.46, 0.22
    tot2 = len(subs) * bw2 + (len(subs) - 1) * gap2
    x2 = (W - tot2) / 2
    cx = xs[6] + bw / 2
    for i, n in enumerate(subs):
        x = x2 + i * (bw2 + gap2)
        b = rect(s, x, 5.10, bw2, 0.56, fill=PAPER, line=LINE)
        box_text(b, n, size=10, color=INK)
        if i:
            arrow(s, x - gap2 + 0.03, 5.38, x - 0.03, 5.38, lw=1.0)
    elbow = RGBColor(0x8C, 0x99, 0xAD)
    for a, b_ in (((cx, y0 + bh), (cx, 4.90)), ((cx, 4.90), (W / 2, 4.90))):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(a[0]), Inches(a[1]),
                                   Inches(b_[0]), Inches(b_[1]))
        c.line.color.rgb = elbow
        c.line.width = Pt(1.1)
    arrow(s, W / 2, 4.90, W / 2, 5.08, color=elbow, lw=1.1)

    text(s, 0.52, 5.88, W - 1.04, 0.66,
         "게이트에서 갈라진 갈래는 채점 뒤 정밀화에서 다시 한 줄로 합쳐진다. "
         "L2–L4 는 종이 외곽과 글줄로 페이지의 휨을 되돌리는 단계이고, L5 는 카메라가 움직여야만 쓸 수 있어 "
         "평면 한 장에서는 열리지 않는다.",
         size=11.5, color=MUTED, spacing=1.35)
    return s


# ------------------------------------------------------------------ 요약 표
def table_slide(prs):
    s = new_slide(prs)
    header(s, "99", "무엇을 보고 무엇으로 판단하는가",
           "모든 단계가 '보는 것'과 '통과 조건'을 갖는다. 조건을 통과하지 못하면 그 단계의 결과는 버려진다.")
    rows = [
        ("단계", "무엇을 보는가", "통과 조건"),
        ("전처리", "밝기·해상도·조명을 검출하기 좋게 맞춘다", "검출 1000px, 정밀화는 원해상도"),
        ("L0", "윤곽 → 사각형 근사 → 꼭짓점 4개", "지지율 ≥ 0.75"),
        ("게이트", "네 변이 실제 가장자리 위에 놓였는가", "미달이면 L1 로"),
        ("L1", "후보 6갈래를 같은 점수판으로 겨룬다", "QuadScorer 최고점"),
        ("정밀화", "변마다 법선 방향 기울기 최대점", "로버스트 직선의 교차점 4개"),
        ("원근 보정", "4점으로 호모그래피를 세운다", "정면의 정사각형"),
        ("L2 · L3", "여백 좌표에서 종이 외곽과 경계를 다시 읽는다", "외곽이 곡선이면 채택"),
        ("L4", "글줄의 휨으로 변위장을 추정한다", "펴고 나서 처짐이 줄어들면"),
        ("L5", "두 프레임의 시차로 높이를 잰다", "카메라가 움직였을 때만"),
        ("후처리", "배경 추정 → 반사율 → 글자·구김 분리", "출력 전용, 판정에는 쓰지 않음"),
    ]
    left, top, width = 0.52, 1.52, W - 1.04
    height = 4.86
    gt = s.shapes.add_table(len(rows), 3, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = gt.table
    tbl.columns[0].width = Inches(1.55)
    tbl.columns[1].width = Inches(5.30)
    tbl.columns[2].width = Inches(width - 1.55 - 5.30)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(height / len(rows))
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else PAPER
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = val
            run.font.size = Pt(10.5 if r else 11)
            run.font.bold = (r == 0) or (c == 0)
            run.font.color.rgb = WHITE if r == 0 else INK
            run.font.name = FONT
            _ea(run)
    return s


# ------------------------------------------------------------------ 본문
def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # 1. 표지
    s = new_slide(prs)
    bg = rect(s, 0, 0, W, H, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    bg.line.fill.background()
    picture(s, os.path.join(IMG, "photo_curved.jpg"), 6.55, 0.0, 6.78, H)
    text(s, 0.82, 1.62, 5.6, 0.4, "codyssey docscan", size=13, bold=True,
         color=RGBColor(0xF0, 0xA8, 0x8C), spacing=1.0)
    text(s, 0.82, 2.06, 5.6, 2.2, "문서 스캐너\n파이프라인", size=40, bold=True, color=WHITE,
         spacing=1.18)
    text(s, 0.82, 4.20, 5.4, 1.6,
         "사진 한 장이 스캔본이 되기까지,\n각 단계가 무엇을 보고 무엇으로 판단하는가.",
         size=15, color=RGBColor(0xC7, 0xD0, 0xDF), spacing=1.4)
    text(s, 0.82, 6.55, 5.4, 0.4, "중간 이미지는 모두 실제 파이프라인의 출력이다", size=11,
         color=RGBColor(0x8C, 0x9A, 0xB2), spacing=1.0)

    # 2. 흐름도
    flow_slide(prs)

    # 3. 입력
    pair(prs, "01", "시작: 사진 한 장",
         "종이는 배경 위에 놓여 있고, 그림자가 있고, 페이지는 조금 휘어 있다.",
         [("photo_flat.jpg", "평평한 페이지"), ("photo_curved.jpg", "휜 페이지")],
         "왼쪽은 이상적인 경우, 오른쪽이 실제다. 종이의 네 꼭짓점은 알려져 있지만 파이프라인에는 알려 주지 않는다. "
         "이 사진들에서 파이프라인이 스스로 꼭짓점을 찾어야 한다.")

    # 4. 전처리 1
    grid(prs, "02", "전처리 ① — 색을 버리고, 점 노이즈를 지운다",
         "검출에는 색이 필요 없다. 밝기 하나면 충분하고, 계산량은 3분의 1이 된다.",
         [("p_gray.jpg", "그레이"), ("p_blur.jpg", "5×5 블러"),
          ("p_flatA.jpg", "평탄화 (나눗셈)"), ("p_flatB.jpg", "평탄화 (적응형)")],
         "그레이는 Y = 0.299R + 0.587G + 0.114B. 블러 커널은 글자 획보다 크고 종이 가장자리보다 작아야 한다 — "
         "커지면 가장자리가 무뎌지고 작으면 점 노이즈가 남는다. 평탄화는 I = L·R (조명 × 반사율) 로 보고 "
         "조명 L 을 닫힘으로 추정해 나누므로 그림자가 사라지고 종이의 밝기가 고르게 된다.", cols=4)

    # 5. 전처리 2 (엣지)
    pair(prs, "03", "전처리 ② — 가장자리만 남긴다",
         "윤곽 검출은 이진 영상 위에서 돈다. 아래 둘은 같은 사진을 두 방식으로 이진화한 것이다.",
         [("p_edges.jpg", "Canny"), ("p_flatB.jpg", "적응형 문턱")],
         "Canny 는 히스테리시스(두 개의 문턱)로 가는 획을 끊지 않으면서 노이즈는 버린다. "
         "적응형 문턱은 이웃 블록 평균과 비교하므로 조명 기울기에 강하지만 나무결처럼 대비가 큰 배경 위에서는 "
         "무늬까지 살린다 — 그래서 배경을 같이 보는 후보(마스크)를 따로 둔다.")

    # 6. L0 윤곽
    split(prs, "04", "L0 — 윤곽을 줍는다",
          "엣지에서 윤곽을 찾고, 그 중 사각형에 가까운 것만 남긴다.",
          "contours.jpg",
          [("닫힌 고리만 남는다", "findContours 가 돌려주는 윤곽 중에는 열린 것도 있다. 종이의 테두리는 반드시 닫혀 있으므로 "
                              "닫힌 것만 본다."),
           ("면적이 큰 것부터", "종이의 바깥 윤곽은 장면에서 가장 큰 닫힌 윤곽이다. 글자 하나하나도 윤곽이지만 "
                            "면적이 수백 분의 일이라 순서에서 밀린다."),
           ("네 변으로 근사", "윤곽을 작은 꼭짓점 수의 다각형으로 줄였을 때 네 점이 되는 것을 사각형 후보로 쓴다. "
                          "여섯 점이면 종이가 접히거나 가린 것이다.")],
          "주황은 면적이 큰 윤곽, 회색은 작은 윤곽이다. 종이의 바깥 윤곽이 가장 크고 닫혀 있으므로 "
          "면적 순으로 몇 개만 보면 된다. 글자 하나하나도 윤곽이지만 면적이 작아 여기서 걸러진다.")

    # 7. L0 4점
    split(prs, "05", "L0 — 네 꼭짓점으로 줄인다",
          "가장 큰 윤곽을 네 변으로 근사하면 사각형이 된다. 이 네 점이 이후 모든 계산의 기준이 된다.",
          "quad_l0.jpg",
          [("순서를 고정한다", "네 점은 항상 왼쪽 위부터 시계 방향으로 배열한다. 순서가 흔들리면 어느 변이 "
                            "윗변인지 알 수 없어 뒤의 계산이 전부 어긋난다."),
           ("축소한 영상에서 얻는다", "이 단계는 1000px 영상에서 돈다. 네 점의 좌표는 원본 좌표로 되돌려 두고, "
                                 "정밀화에서 원해상도로 다시 맞춘다."),
           ("바로 믿지 않는다", "종이가 살짝 휘었거나 그림자가 지면 변이 밀린다. 그래서 이 네 점은 "
                            "다음 단계의 게이트를 통과해야만 쓰인다.")],
           "빨간 선이 근사된 사각형, 노란 점이 꼭짓점이다. 이 단계는 빠르지만 대략적이다 — "
           "종이가 살짝 휘었거나 그림자가 지면 변이 밀린다. 그래서 이 네 점을 그대로 믿지 않고 다음 단계에서 검증한다.")

    # 8. 게이트
    split(prs, "06", "게이트 — 네 변이 진짜 가장자리인가",
          "변 위에 점을 찍어 실제 가장자리와 얼마나 맞는지 센다. 이 비율이 0.75 를 넘어야 통과한다.",
          "support.jpg",
          [("변마다 점을 찍는다", "네 변을 일정한 간격으로 나눠 샘플점을 찍는다. 점이 너무 드물면 변 중간이 "
                             "휘어 있어도 모르고 지나친다."),
           ("가장자리까지의 거리를 잰다", "미리 만들어 둔 가장자리 거리 지도에서 각 점까지의 거리를 읽는다. "
                                   "3px 안이면 맞은 것으로 센다."),
           ("비율로 판정한다", "맞은 점의 비율이 변마다 0.75 를 넘어야 한다. 한 변이라도 모자라면 "
                           "이 사각형은 버리고 L1 에서 다시 만든다.")],
           "초록은 가장자리 위에 떨어진 점, 빨강은 빗나간 점이다. 숫자는 변마다의 지지율이다. "
           "네 변 모두 1.00 이면 이 사각형은 종이의 테두리라고 믿을 수 있다. 하나라도 크게 모자라면 "
           "사각형을 다시 만들어야 하고, 그때 L1 이 열린다.")

    # 9. L1 후보
    single(prs, "07", "L1 — 서로 다른 가정의 후보를 한꺼번에",
           "한 가지 방법으로는 놓치는 경우가 있으므로, 여섯 갈래를 동시에 만들어 같은 점수판으로 겨룬다.",
           "candidates6.jpg",
           "위쪽 세 장은 같은 윤곽을 서로 다른 이진화(원본·평탄화 A·평탄화 B)에서 찾은 것이고, 아래쪽은 마스크·"
           "직선 검출(Hough·LSD) 이다. 모두 같은 종이를 가리키지만 미세하게 다르다 — 어느 것이 옳은지는 "
           "점수(변 지지율·면적·모양)로 가린다.")

    # 10. 마스크
    single(prs, "08", "L1 — 종이가 어디까지인가 (마스크 세 가지)",
           "사각형만으로는 종이의 실제 모양을 알 수 없다. 마스크는 픽셀 단위로 종이를 표시한다.",
           "masks3.jpg",
           "왼쪽부터 사각형을 손으로 준 GrabCut, 배경과의 색 차이로 구한 마스크, 종이 색으로 구한 마스크다. "
           "셋이 같은 답을 내면 신뢰할 수 있고, 서로 다르면 가장 보수적인 것을 고른다. "
           "이 마스크는 뒤에서 종이 외곽을 읽고 결과를 자르는 데 다시 쓰인다.")

    # 11. 정밀화
    pair(prs, "09", "정밀화 — 변을 다시 맞춘다",
         "축소한 영상에서 얻은 네 점은 대략적이다. 원해상도에서 변마다 가장자리 점을 다시 모아 직선을 맞춘다.",
         [("refine_full.jpg", "전체 (빨강 L0 · 파랑 정밀화)"), ("refine.jpg", "왼쪽 변 확대")],
         "초록 점이 변마다 법선 방향으로 찾은 가장자리 점, 파란 선이 그 점들에 맞춘 로버스트 직선이다. "
         "빨간 선(L0 의 변)은 종이 바깥으로 조금 나가 있다. 점이 튀어도 직선이 끌리지 않으므로 "
         "네 직선의 교차점이 다시 꼭짓점이 된다.")

    # 12. 원근 보정
    pair(prs, "10", "원근 보정 — 비뚤어진 사각형을 정면으로",
           "네 점이 정면 사각형의 네 모서리에 대응한다고 보고 호모그래피를 세운다.",
           [("photo_flat.jpg", "입력"), ("warp.jpg", "원근 보정 뒤")],
           "보정 뒤 글줄은 수평이 되고 종이는 화면을 꽉 채운다. 하지만 종이가 휘어 있으면 글줄은 여전히 곧지 않다 — "
           "원근 보정은 '비뚤어짐'만 풀 뿐 '휨'은 풀지 않는다. 휨은 뒤의 곡면 단계가 맡는다.")

    # 13. L2
    pair(prs, "11", "L2 — 종이 외곽이 직선인가 곡선인가",
         "원근 보정은 네 변이 직선이라고 가정했다. 여백까지 다시 읽은 영상에서 종이의 실제 외곽을 찾는다.",
         [("outline.jpg", "여백 좌표에서 본 종이"), ("outline_zoom.jpg", "윗변 확대")],
           "빨간 곡선이 종이의 실제 외곽이다. 곡률이 거의 없으면 이 단계는 결과를 바꾸지 않고 넘어간다. "
         "곡률이 있으면 다음 단계에서 네 변을 이 곡선으로 바꾼다.")

    # 14. L3
    pair(prs, "12", "L3 — 네 변을 실제 경계로 교체한다",
         "사각형의 변 대신, 픽셀 단위로 읽은 종이 경계를 쓴다.",
         [("boundary.jpg", "사각형과 실제 외곽"), ("boundary_zoom.jpg", "왼쪽 위 확대")],
           "빨간 사각형이 L0 의 가정, 초록 선이 실제 종이 외곽이다. 차이는 몇 픽셀에 불과하지만 이 몇 픽셀이 "
         "결과 가장자리에 배경(나무결)을 남길지 말지를 정한다.")

    # 15. L4 글줄
    split(prs, "13", "L4 — 글줄로 페이지의 휨을 잰다",
          "휜 종이 위의 글줄은 곡선이 된다. 이 곡선을 재면 페이지가 어떻게 휘었는지 알 수 있다.",
          "textlines.jpg",
          [("기울기로 거른다", "글줄은 거의 수평이다. 수직에 가깝거나 짧은 선은 표의 세로선이나 글자의 일부이므로 "
                            "버린다."),
           ("길이로 거른다", "한두 글자만큼 짧은 선은 글줄이라고 볼 수 없다. 충분히 긴 것만 남기면 "
                           "노이즈가 저절로 걸러진다."),
           ("안쪽만 쓴다", "종이 가장자리와 여백에 생긴 선은 페이지의 휨과 무관하다. 종이 안쪽의 선만으로 "
                         "변위장을 추정한다.")],
           "빨간 선이 검출된 글줄이다. 글줄이 아니라 표의 선이나 밑줄도 섞일 수 있어, 기울기와 길이로 걸러내고 "
           "위·아래 여백을 제외한 안쪽만 쓴다. 남은 곡선들의 처짐이 이 페이지의 변위장이 된다.")

    # 16. L4 펴기
    single(prs, "14", "L4 — 곡면을 편다",
           "글줄의 휨으로부터 변위장을 추정하고, 그 장으로 샘플링 그리드를 다시 세운다.",
           "dewarp_gt.jpg",
           "왼쪽이 원근 보정만 한 것, 가운데가 곡면까지 편 것, 오른쪽이 정답(평평한 원본)이다. "
           "글줄이 곧아지고 표의 행 간격도 고르게 된다. 채택 조건은 따로 있다 — 펴고 나서 처짐이 "
           "줄어들었을 때만 결과를 바꾸고, 아니면 원근 보정 결과를 그대로 쓴다.")

    # 17. 이진화
    split(prs, "15", "이진화 — 글자와 종이를 가른다",
          "최종 출력은 흑백이다. 다만 검출 때 쓴 이진화와는 다른, 글자를 살리는 문턱을 쓴다.",
          "scan_binary.jpg",
          [("검출용과 문턱이 다르다", "검출에는 가장자리가 중요하지만 출력에는 글자가 중요하다. 같은 문턱을 "
                              "쓰면 한쪽이 희생된다."),
           ("블러를 먼저 넣는다", "가는 획이 끊기지 않게 작은 블러를 먼저 넣는다. 순서가 바뀌면 글자가 "
                             "뭉개지거나 굵어진다."),
           ("굵기를 지킨다", "너무 세게 자르면 가는 글자가 사라지고 너무 느슨하면 잡음이 글자로 남는다. "
                          "사람이 읽을 결과이므로 이 균형이 점수보다 중요하다.")],
           "글자의 굵기가 유지되도록 문턱을 낮추고, 가는 획이 끊기지 않게 블러를 먼저 넣는다. "
           "이 단계에서 너무 세게 자르면 가는 글자가 사라지고, 너무 느슨하면 잡음이 글자로 남는다.")

    # 18. L5
    pair(prs, "16", "L5 — 카메라가 움직이면 높이가 보인다",
           "한 장으로는 종이의 높이를 알 수 없다. 두 프레임의 시차가 높이를 알려 준다.",
           [("mv_frames.jpg", "같은 점이 두 프레임에서 어디로 갔는가"),
            ("mv_parallax.jpg", "종이 가장자리 확대")],
         "왼쪽의 노란 선이 두 프레임 사이의 대응점이다. 오른쪽은 같은 화면 위치를 잘라 놓은 것으로, "
         "가운데 빨간 선 기준으로 종이 가장자리가 오른쪽으로 밀렸다. 종이는 배경보다 카메라에 가까우므로 "
         "배경보다 더 많이 움직인다 — 이 차이가 높이다. 카메라가 멈춰 있으면 이 단계는 열리지 않는다.", labels=True)

    # 19. 후처리
    single(prs, "17", "후처리 — 읽기 좋게 다듬는다",
           "검출과 판정에는 쓰지 않는다. 편 결과를 사람이 읽기 좋게 만드는 마지막 단계다.",
           "enhance_ba.jpg",
           "왼쪽에서 오른쪽으로 그림자가 사라지고 글자가 또렷해졌다. 조명을 닫힘으로 추정해 나누는 방식(반사율)이라 "
         "그림자뿐 아니라 누런 종이 색도 함께 사라진다. 이 단계는 결과를 바꾸지 않고 보기만 좋게 만들므로, "
         "앞 단계의 판정에는 한 번도 쓰이지 않는다.")

    # 20. 요약
    table_slide(prs)

    prs.save(OUT)
    print("saved", OUT, len(prs.slides.__iter__.__self__._sldIdLst), "slides")


if __name__ == "__main__":
    build()
