"""(15차) 조합 정합과 채택 전 점검."""
import numpy as np
import cv2

from docscan.fusion import choose_fusion, fit_weighted, _measure
from docscan.dewarp import straightness, text_lines
from docscan.preprocess import scan_binarize
from docscan.enhance import enhance


def _bowed_page(w=400, h=300, bow=8.0, n_lines=9):
    """활처럼 휜 글자 줄 페이지 (글자 줄과 위·아래 종이 외곽선이 같은 굽힘을 보인다)."""
    img = np.full((h, w, 3), 255, np.uint8)
    xs = np.arange(0, w, 4)
    curve = bow * np.sin(np.pi * xs / w)
    for j in range(n_lines):
        y = int(40 + j * (h - 80) / max(1, n_lines - 1))
        for x, c in zip(xs, curve):
            cv2.circle(img, (int(x), int(y + c)), 1, (0, 0, 0), -1)
    lines = [(xs.astype(float), (y + curve).astype(float)) for y in
             (40 + j * (h - 80) / max(1, n_lines - 1) for j in range(n_lines))]
    top = (xs.astype(float), (6 + curve).astype(float))
    bot = (xs.astype(float), (h - 7 + curve).astype(float))
    return img, lines, [top, bot]


def test_fused_field_beats_text_only_on_bowed_page():
    img, lines, outlines = _bowed_page()
    base = straightness(scan_binarize(img))
    maps, info = choose_fusion(lines, outlines, img.shape, img=img)
    assert maps is not None
    out = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    after = straightness(scan_binarize(out))
    # 펴진 뒤 글자 줄이 더 곧아야 한다 (처짐·잔차 둘 다)
    assert after["bow"] < base["bow"], (base, after, info)
    assert after["residual"] < base["residual"], (base, after, info)


def test_conflicting_outline_is_not_used():
    """글자 줄과 다른 것을 말하는 외곽선(다른 주기의 물결)은 합치지 않는다."""
    img, lines, outlines = _bowed_page()
    bad = [(o[0], o[1] + 40 * np.sin(3 * np.pi * o[0] / 400)) for o in outlines]
    _, info = choose_fusion(lines, bad, img.shape, img=img)
    assert info["method"] == "text", info
    assert info["n_outlines_kept"] == 0 or info["method"] == "text"


def test_measure_reports_both_bow_and_residual():
    img, lines, outlines = _bowed_page()
    coef, _, _, _ = fit_weighted(lines, img.shape[:2][::-1], 2, 1, [1.0] * len(lines), 0.0)
    maps = np.meshgrid(np.arange(img.shape[1], dtype=np.float32),
                       np.arange(img.shape[0], dtype=np.float32))
    m = _measure(img, maps)
    assert m is not None and len(m) == 2 and m[0] >= 0 and m[1] >= 0


def test_enhance_keeps_ink_on_a_text_page():
    img, _, _ = _bowed_page()
    clean, binary, info = enhance(img, crop=False)
    assert not info.rejected
    assert info.ink_out >= 0.5 * info.ink_in


def test_enhance_gate_returns_input_when_ink_would_vanish(monkeypatch):
    """잉크 보존 문턱을 인위적으로 올리면 후처리를 되돌린다 (7차 의 52×87 조건 재발 방지)."""
    import docscan.enhance as E
    img, _, _ = _bowed_page()
    monkeypatch.setattr(E, "INK_KEEP", 2.0)
    clean, binary, info = enhance(img, crop=False)
    assert info.rejected
    assert clean.shape == img.shape
    assert np.array_equal(clean, img)


def _bowed_photo(w=520, h=380, bow=22.0):
    """회색 배경 위에 놓인, 세로로 활처럼 휜 글줄 페이지 사진."""
    page = np.full((h, w, 3), 255, np.uint8)
    for j in range(22):
        y = int(24 + j * (h - 48) / 21)
        cv2.line(page, (12, y), (w - 12, y), (20, 20, 20), 1)
    xs = np.arange(w, dtype=np.float32)
    dy = (bow * np.sin(np.pi * xs / w)).astype(np.float32)
    mx, my = np.meshgrid(xs, np.arange(h, dtype=np.float32))
    bowed = cv2.remap(page, mx, my + dy[None, :], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    photo = np.full((int(h * 1.5), int(w * 1.5), 3), 120, np.uint8)
    photo[40:40 + h, 60:60 + w] = bowed
    return photo


def test_level4_straightens_a_bowed_page():
    """휜 글줄 페이지(사진)를 Level 4 가 1px 안팎까지 편다. 조합 정합 코드 경로를 함께 지난다."""
    from docscan.pipeline import scan
    photo = _bowed_photo()
    r4 = scan(photo, level=4, enhance_output=False)
    assert r4.dewarp_info.get("accepted"), r4.dewarp_info
    assert r4.straight_after["bow"] is not None
    assert r4.straight_after["bow"] < 1.0, r4.straight_after
