"""切分不得洩漏。這是這個 repo 最重要的一份測試。

背景：2026-08-20 的基準執行裡，洩漏檢查印出

    訓練集 1 筆 / 測試集 1 筆
    洩漏 1 筆 —— 佔測試集 100%

「100% 洩漏」的結論是對的，但 **「1 筆」是錯的**（實際是 250 / 25）。
原因是那格用 `content[1]["image"]` 取圖片路徑，而對話已經改成 image 在前，
`Dataset.from_list` 又把缺的 key 補成 None，於是整個集合塌成 `{None}`。

一個吐出垃圾數字卻剛好結論正確的檢查，比沒有檢查更危險。
下面的測試同時守住「結論」與「數字」。
"""

from __future__ import annotations

import pytest

from astro_vlm.data.split import (
    LeakageError,
    assert_no_leakage,
    image_keys,
    split_dataframe,
)
from astro_vlm.features.conversation import convert_to_conversation, get_image_path

# ── guardrail 本身 ──────────────────────────────────────────────────────


def test_disjoint_splits_pass():
    assert_no_leakage({"train": {"a", "b"}, "valid": {"c"}, "test": {"d"}}, total_rows=4)


def test_train_test_overlap_raises():
    with pytest.raises(LeakageError, match="重疊"):
        assert_no_leakage({"train": {"a", "b"}, "valid": {"c"}, "test": {"b"}})


def test_valid_test_overlap_raises():
    """原專案只查 train vs test。valid 漏進 test 一樣是洩漏。"""
    with pytest.raises(LeakageError, match="valid 和 test"):
        assert_no_leakage({"train": {"a"}, "valid": {"b", "c"}, "test": {"c"}})


def test_train_valid_overlap_raises():
    with pytest.raises(LeakageError, match="train 和 valid"):
        assert_no_leakage({"train": {"a", "b"}, "valid": {"b"}, "test": {"c"}})


def test_duplicate_image_across_rows_raises():
    """兩兩不相交，但同一張圖出現在多列 —— 第一道檢查抓不到這種。"""
    with pytest.raises(LeakageError, match="有重複圖片"):
        assert_no_leakage({"train": {"a", "b"}, "valid": {"c"}, "test": {"d"}}, total_rows=5)


def test_error_message_names_the_offenders():
    """訊息要印出是哪幾張，不能只印數量 —— 否則查不下去。"""
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage({"train": {"x.jpg"}, "test": {"x.jpg"}})
    assert "x.jpg" in str(exc.value)


# ── 真實切分流程 ────────────────────────────────────────────────────────


def test_real_split_is_clean(sample_df, cfg):
    splits = split_dataframe(sample_df, cfg)
    keys = {name: image_keys(f) for name, f in splits.as_dict().items()}
    assert_no_leakage(keys, total_rows=len(sample_df))


def test_split_sizes_are_80_10_10(sample_df, cfg):
    splits = split_dataframe(sample_df, cfg)
    sizes = splits.sizes()
    assert sizes["train"] == 40
    assert sizes["valid"] == 5
    assert sizes["test"] == 5
    assert sum(sizes.values()) == len(sample_df)


def test_split_is_deterministic(sample_df, cfg):
    """硬性規定 2：同一個 seed 必須切出完全一樣的三組。"""
    a = split_dataframe(sample_df, cfg)
    b = split_dataframe(sample_df, cfg)
    for name in ("train", "valid", "test"):
        assert image_keys(a.as_dict()[name]) == image_keys(b.as_dict()[name])


# ── 回歸測試：不准再用寫死的 index ──────────────────────────────────────


def test_leak_check_counts_are_not_collapsed(sample_df, cfg):
    """重現並釘死那個「訓練集 1 筆」的 bug。

    對話是 image-first，所以 content[1] 是文字那個 dict。
    走 get_image_path 必須拿到 250 級距的真實筆數，不是 1。
    """
    splits = split_dataframe(sample_df, cfg)
    convos = [
        convert_to_conversation(row, "instruction", "/base", image_first=True)
        for _, row in splits.train.iterrows()
    ]

    good = {get_image_path(c) for c in convos}
    assert len(good) == len(splits.train), "helper 取值不該塌陷"

    # 對照組：原本寫死 index 的做法會拿到什麼
    bad = {c["messages"][0]["content"][1].get("image") for c in convos}
    assert bad == {None}, "image-first 時 content[1] 就是文字 dict —— 這正是當時塌成 1 筆的原因"
