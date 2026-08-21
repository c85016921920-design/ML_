"""多模態對話格式：建構與取值。

這個模組守住兩件容易出錯的事。

一、**訓練端和推論端的 `<|image|>` 必須落在同一個位置。**
    Mllama 的 chat template 照 content list 的順序逐項展開，不會幫你重排。
    順序不一致 = cross-attention mask 不一樣 = 訓練和推論在測不同的東西。
    `convert_to_conversation` 和 `build_inference_messages` 共用同一個
    `image_first` 開關，就是為了讓兩邊不可能分岔。

二、**不要用 index 取 content 裡的東西。**
    `Dataset.from_list` 會把 content 裡兩個不同 schema 的 dict 合併、
    缺的 key 補成 None，所以文字那個 dict「也有」image 這個 key。
    寫 `content[1]["image"]` 不會噴 KeyError，會安靜地拿到 None ——
    然後在 `Image.open(None)` 或 guardrail 誤報時才爆。
    一律走 `get_image_path` / `get_reference`。
"""

from __future__ import annotations

import os
from typing import Any

Message = dict[str, Any]
Conversation = dict[str, list[Message]]


def _user_content(image_path: str, instruction: str, image_first: bool) -> list[dict[str, Any]]:
    image_part = {"type": "image", "image": image_path}
    text_part = {"type": "text", "text": instruction}
    return [image_part, text_part] if image_first else [text_part, image_part]


def convert_to_conversation(
    sample: Any,
    instruction: str,
    base_dir: str | os.PathLike[str] = "",
    *,
    image_first: bool = True,
) -> Conversation:
    """把一列資料（dict 或 pandas Series）轉成訓練用的對話。

    `sample` 需要有 "image"（相對路徑）與 "text"（標準答案）兩個欄位。
    圖片放的是**路徑字串**，由 collator 在 batch 時才真的讀成影像。
    """
    image_path = os.path.join(str(base_dir), sample["image"]) if base_dir else sample["image"]
    return {
        "messages": [
            {"role": "user", "content": _user_content(image_path, instruction, image_first)},
            {"role": "assistant", "content": [{"type": "text", "text": sample["text"]}]},
        ]
    }


def build_inference_messages(instruction: str, *, image_first: bool = True) -> list[Message]:
    """推論用的 messages。

    跟訓練端唯一的差別是這裡不帶圖片路徑（影像另外經由 processor 傳入），
    而且沒有 assistant 那一輪。順序由同一個 `image_first` 決定。
    """
    image_part = {"type": "image"}
    text_part = {"type": "text", "text": instruction}
    content = [image_part, text_part] if image_first else [text_part, image_part]
    return [{"role": "user", "content": content}]


def get_image_path(sample: Conversation) -> str:
    """從 user 訊息裡找圖片路徑。用 type 判斷，不看 index。

    用 `.get()` 而不是 `[]`：見模組 docstring 的第二點。

    >>> conv = {"messages": [{"role": "user", "content": [
    ...     {"type": "text", "text": "hi", "image": None},
    ...     {"type": "image", "image": "a.jpg", "text": None}]}]}
    >>> get_image_path(conv)
    'a.jpg'
    """
    for part in sample["messages"][0]["content"]:
        if part.get("type") == "image" and part.get("image"):
            return part["image"]
    raise ValueError(f"user 訊息裡找不到圖片：{sample['messages'][0]['content']}")


def get_reference(sample: Conversation) -> str:
    """從 assistant 訊息裡找標準答案。"""
    for part in sample["messages"][1]["content"]:
        if part.get("type") == "text" and part.get("text"):
            return part["text"]
    raise ValueError(f"assistant 訊息裡找不到文字：{sample['messages'][1]['content']}")


def content_types(sample: Conversation) -> list[str]:
    """user content 的 type 順序，例如 ['image', 'text']。給測試與偵錯用。"""
    return [p.get("type") for p in sample["messages"][0]["content"]]
