"""채점식 (질문 22) 단위 테스트: MS-SSIM·CER·꼭짓점 G·합계 규칙."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docscan import scoring  # noqa: E402


def _page(w=400, h=560, seed=0):
    """글자 몇 줄이 있는 흰 페이지."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(20, w - 60)), int(rng.integers(20, h - 20))
        cv2.putText(img, "abc", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- MS-SSIM
def test_ms_ssim_identical_is_one():
    a = _page()
    assert scoring.ms_ssim(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32),
                           cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)) == pytest.approx(1.0, abs=1e-6)


def test_ms_ssim_drops_when_content_changes():
    a = cv2.cvtColor(_page(), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(_page(seed=7), cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert scoring.ms_ssim(a, b) < 0.9


def test_ms_ssim_resizes_mismatched_input():
    a = cv2.cvtColor(_page(), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.resize(a, (200, 280), interpolation=cv2.INTER_AREA)
    assert 0.0 < scoring.ms_ssim(a, b) <= 1.0


# ---------------------------------------------------------------- CER
def test_cer_identical_is_zero():
    assert scoring.cer("hello", "hello") == 0.0


def test_cer_one_substitution():
    assert scoring.cer("abcd", "abXd") == pytest.approx(1 / 4)


def test_cer_empty_reference_is_full_error():
    assert scoring.cer("", "x") == 1.0
    assert scoring.cer("", "") == 0.0


# ---------------------------------------------------------------- 꼭짓점 G
def test_corner_g_exact_match():
    q = [[0, 0], [10, 0], [10, 10], [0, 10]]
    d, g = scoring.corner_g(q, q, (10, 10))
    assert d == 0.0 and g == 1.0


def test_corner_g_15_percent_off_is_zero():
    q = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    d, g = scoring.corner_g(q * 1.15, q, (100, 100))
    assert d > 0.02 and g == 0.0


def test_corner_g_tolerates_cyclic_order():
    q = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    d, _ = scoring.corner_g(np.roll(q, 1, axis=0), q, (10, 10))
    assert d == pytest.approx(0.0)


# ---------------------------------------------------------------- 합계 규칙
def test_score_pair_perfect_submission_is_100(monkeypatch):
    gt = _page()
    # 합성 글자는 OCR 이 못 읽으므로 엔진을 갈아끼운다 (정답·제출 모두 같은 글자).
    monkeypatch.setattr(scoring, "ocr_text", lambda img, max_side=1600: ("abcabc", 40))
    r = scoring.score_pair(gt, gt.copy(), gt_ocr=("abcabc", 40))
    assert r["score"] == pytest.approx(100.0, abs=1e-6)
    assert r["T"] == 1.0 and r["S"] == 1.0 and r["G"] == 1.0


def test_score_pair_reports_unreadable_submission_as_zero_text():
    gt = _page()
    blank = np.full_like(gt, 255)
    r = scoring.score_pair(gt, blank, gt_ocr=("abcabc", 40))
    assert r["T"] == 0.0 and r["cer"] == 1.0
    assert r["score"] is not None


def test_score_pair_skips_text_when_reference_has_no_text():
    gt = _page()
    r = scoring.score_pair(gt, gt.copy(), gt_ocr=("", 0))
    assert r["T"] is None and "글자없음" in r["notes"]
    assert r["score"] == pytest.approx(100.0, abs=1e-6)   # 글자를 빼고 다시 정규화


def test_score_pair_uses_corner_g_when_given():
    gt = _page()
    r = scoring.score_pair(gt, gt.copy(), gt_ocr=("abcabc", 40), corner=(0.01, 0.5))
    assert r["G"] == 0.5 and r["d"] == 0.01
