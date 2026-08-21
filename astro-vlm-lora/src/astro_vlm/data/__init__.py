"""資料層：下載、驗證、切分。不含任何訓練邏輯。"""

from astro_vlm.data.split import (
    LeakageError,
    assert_no_leakage,
    build_dataframe,
    split_dataframe,
)
from astro_vlm.data.validate import ValidationReport, validate_dataframe

__all__ = [
    "LeakageError",
    "ValidationReport",
    "assert_no_leakage",
    "build_dataframe",
    "split_dataframe",
    "validate_dataframe",
]
