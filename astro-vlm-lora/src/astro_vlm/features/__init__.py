"""特徵工程：全部是純函式，不碰 GPU、不碰網路、不碰全域狀態。

硬性規定 6 的具體長相 —— notebook 只做 EDA，所有可重複執行的邏輯放在這裡，
而且每一個都有對應的測試（tests/test_cleaning.py、tests/test_conversation.py）。
"""

from astro_vlm.features.cleaning import (
    clean_caption,
    detect_label,
    normalize_whitespace,
)
from astro_vlm.features.conversation import (
    build_inference_messages,
    convert_to_conversation,
    get_image_path,
    get_reference,
)

__all__ = [
    "build_inference_messages",
    "clean_caption",
    "convert_to_conversation",
    "detect_label",
    "get_image_path",
    "get_reference",
    "normalize_whitespace",
]
