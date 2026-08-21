"""Caption 清洗與標籤推斷。純函式，可測試。

守則三：分析用的清洗 ≠ 訓練用的清洗。
`aggressive` 對詞頻統計完全正確，但拿來當訓練目標就是在教模型
「不准用大寫、不准有標點、不准講數字」。這裡把兩種都實作出來，
用 configs/data/astronomy.yaml 的 `data.cleaning` 選，不寫死。
"""

from __future__ import annotations

import re
from typing import Any

_NON_ALPHA = re.compile(r"[^a-z\s]")
_WHITESPACE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """把連續空白壓成一個空格並去頭尾。所有清洗模式都會做這一步。"""
    return _WHITESPACE.sub(" ", text).strip()


def clean_caption(text: str, mode: str = "aggressive") -> str:
    """依模式清洗 caption。

    aggressive
        原專案的做法：轉小寫 + 刪掉所有非字母字元。
        注意它是「刪掉」連字號而不是換成空白，所以
        "wide-angle" → "wideangle"，造出一個不存在的英文字。
    conservative
        只正規化空白。保留大小寫與標點。
    none
        原樣返回。

    >>> clean_caption("A wide-angle view of Earth, 2024.", "aggressive")
    'a wideangle view of earth'
    >>> clean_caption("A wide-angle view of Earth, 2024.", "conservative")
    'A wide-angle view of Earth, 2024.'
    """
    if mode == "none":
        return text
    if mode == "conservative":
        return normalize_whitespace(text)
    if mode == "aggressive":
        return normalize_whitespace(_NON_ALPHA.sub("", text.lower()))
    raise ValueError(f"未知的清洗模式：{mode!r}（可用 aggressive / conservative / none）")


def detect_label(text: str, rules: list[dict[str, Any]], default: str = "Unknown") -> str:
    """從 caption 文字推斷類別。

    這些標籤不是資料集自帶的，是「猜」出來的，只用於分層切分與 EDA。

    規則是 **有序的**，第一個命中的就回傳 —— 跟原專案的 if-elif 鏈語意相同。
    一句話同時提到 earth 和 hubble 會被判成先出現的那個規則。

    每條規則長這樣：
        {"label": "Mars", "any": ["mars"], "none": ["rover"]}
    意思是「包含 mars、且不含 rover」。

    >>> rules = [{"label": "Mars", "any": ["mars"], "none": ["rover"]}]
    >>> detect_label("A Mars rover on red soil", rules)
    'Unknown'
    >>> detect_label("The surface of Mars", rules)
    'Mars'
    """
    lowered = text.lower()
    for rule in rules:
        includes = rule.get("any") or []
        excludes = rule.get("none") or []
        if any(kw in lowered for kw in includes) and not any(kw in lowered for kw in excludes):
            return rule["label"]
    return default
