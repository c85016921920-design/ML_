"""清洗與標籤推斷。純函式，最容易測，也最容易被改壞。"""

from __future__ import annotations

import pytest

from astro_vlm.features.cleaning import clean_caption, detect_label, normalize_whitespace

RULES = [
    {"label": "Earth", "any": ["earth"], "none": []},
    {"label": "Mars", "any": ["mars"], "none": ["rover"]},
    {"label": "Hubble", "any": ["hubble"], "none": []},
    {"label": "Milky Way", "any": ["milky"], "none": []},
    {"label": "Mars Rover", "any": ["rover", "laboratory"], "none": []},
]


# ── clean_caption ───────────────────────────────────────────────────────


def test_aggressive_lowercases_and_strips_punctuation():
    assert clean_caption("A View of Earth, 2024.", "aggressive") == "a view of earth"


def test_aggressive_destroys_hyphenated_words():
    """守則三的證據：連字號被「刪掉」而不是換成空白，造出不存在的英文字。

    這不是要修的 bug —— 它是預設行為，而且是教學重點。
    要換行為請改 configs/data/astronomy.yaml 的 data.cleaning。
    """
    assert clean_caption("A wide-angle view", "aggressive") == "a wideangle view"
    assert clean_caption("A wide-angle view", "conservative") == "A wide-angle view"


def test_conservative_only_normalizes_whitespace():
    assert clean_caption("A  view   of Earth. ", "conservative") == "A view of Earth."


def test_none_mode_is_identity():
    text = "A  view   of Earth. "
    assert clean_caption(text, "none") == text


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="未知的清洗模式"):
        clean_caption("x", "medium-rare")


def test_normalize_whitespace():
    assert normalize_whitespace("  a \n b\t c  ") == "a b c"


# ── detect_label ────────────────────────────────────────────────────────


def test_rules_are_ordered_first_match_wins():
    """if-elif 鏈語意：同時提到 earth 和 hubble 會判成先出現的規則。"""
    assert detect_label("Earth seen from the Hubble telescope", RULES) == "Earth"


def test_none_clause_excludes():
    assert detect_label("A Mars rover on red soil", RULES) == "Mars Rover"
    assert detect_label("The surface of Mars", RULES) == "Mars"


def test_default_when_nothing_matches():
    """基準執行有 12 筆 Unknown，而且它們其實全都是地球 ——
    只是講「亞洲」「北美」「非洲」，沒出現 earth 這個字。
    這是規則式標籤的固有限制，寫在 MODEL_CARD.md 裡。
    """
    text = "A detailed orbital photograph showing the Asian continent"
    assert detect_label(text, RULES) == "Unknown"


def test_case_insensitive():
    assert detect_label("EARTH FROM ORBIT", RULES) == "Earth"


def test_empty_rules_returns_default():
    assert detect_label("anything", [], default="N/A") == "N/A"
