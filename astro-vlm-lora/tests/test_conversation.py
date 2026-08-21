"""對話格式：訓練端與推論端必須對齊，取值不得依賴 index。"""

from __future__ import annotations

import pytest

from astro_vlm.features.conversation import (
    build_inference_messages,
    content_types,
    convert_to_conversation,
    get_image_path,
    get_reference,
)

SAMPLE = {"image": "images/001.jpg", "text": "a satellite image of earth"}
INSTRUCTION = "You are an expert astronomer."


# ── 順序一致性（最重要的一條）──────────────────────────────────────────


@pytest.mark.parametrize("image_first", [True, False])
def test_train_and_infer_image_position_match(image_first):
    """Mllama 的 chat template 照 list 順序展開，不會重排。

    訓練端和推論端的 <|image|> 落在不同位置 = cross-attention mask 不同
    = 訓練和推論在測不同的東西。兩邊共用同一個 image_first 開關，
    這裡驗證那個開關真的讓兩邊一致。
    """
    train = convert_to_conversation(SAMPLE, INSTRUCTION, "/base", image_first=image_first)
    infer = build_inference_messages(INSTRUCTION, image_first=image_first)

    train_types = content_types(train)
    infer_types = [p["type"] for p in infer[0]["content"]]
    assert train_types == infer_types


def test_default_is_image_first():
    """Meta 官方範例是 image 在前，專案預設跟著它。"""
    conv = convert_to_conversation(SAMPLE, INSTRUCTION, "/base")
    assert content_types(conv) == ["image", "text"]
    assert [p["type"] for p in build_inference_messages(INSTRUCTION)[0]["content"]] == [
        "image",
        "text",
    ]


# ── 結構 ────────────────────────────────────────────────────────────────


def test_conversation_shape():
    conv = convert_to_conversation(SAMPLE, INSTRUCTION, "/base")
    assert list(conv) == ["messages"]
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert isinstance(conv["messages"][0]["content"], list)


def test_base_dir_is_joined():
    conv = convert_to_conversation(SAMPLE, INSTRUCTION, "/data/astro")
    assert get_image_path(conv).replace("\\", "/") == "/data/astro/images/001.jpg"


def test_no_base_dir_keeps_relative_path():
    conv = convert_to_conversation(SAMPLE, INSTRUCTION)
    assert get_image_path(conv) == "images/001.jpg"


# ── helper 取值 ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("image_first", [True, False])
def test_helpers_are_order_independent(image_first):
    conv = convert_to_conversation(SAMPLE, INSTRUCTION, "/base", image_first=image_first)
    assert get_image_path(conv).endswith("images/001.jpg")
    assert get_reference(conv) == SAMPLE["text"]


def test_helpers_survive_none_filled_schema():
    """Dataset.from_list 會把缺的 key 補成 None。

    這是 `content[1]["image"]` 不噴 KeyError、卻安靜回傳 None 的原因。
    """
    conv = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "a.jpg", "text": None},
                    {"type": "text", "text": INSTRUCTION, "image": None},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "ref", "image": None}]},
        ]
    }
    assert get_image_path(conv) == "a.jpg"
    assert get_reference(conv) == "ref"


def test_missing_image_raises_loudly():
    """找不到圖片要吵，不能靜靜回傳 None —— 否則會延後到 Image.open(None) 才爆。"""
    conv = {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}
    with pytest.raises(ValueError, match="找不到圖片"):
        get_image_path(conv)


def test_missing_reference_raises_loudly():
    conv = {
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "a.jpg"}]},
            {"role": "assistant", "content": [{"type": "text", "text": None}]},
        ]
    }
    with pytest.raises(ValueError, match="找不到文字"):
        get_reference(conv)


def test_datasets_roundtrip_preserves_lookup():
    """真的過一次 Dataset.from_list，不是模擬。"""
    datasets = pytest.importorskip("datasets")
    rows = [
        convert_to_conversation(
            {"image": f"images/{i:03d}.jpg", "text": f"caption {i}"}, INSTRUCTION, "/base"
        )
        for i in range(1, 6)
    ]
    ds = datasets.Dataset.from_list(rows)
    assert len({get_image_path(ds[i]) for i in range(len(ds))}) == 5
    assert get_reference(ds[0]) == "caption 1"
