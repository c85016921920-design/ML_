"""資料驗證。檢查是免費的，清洗不是。

回傳一個結構化的報告而不是直接 print —— 這樣 CI、notebook、MLflow
都能拿同一份結果，不用重寫一遍檢查邏輯。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from astro_vlm.config import Config, add_config_arg, load_config


@dataclass
class ValidationReport:
    n_rows: int
    n_unique_captions: int
    n_missing: int
    n_empty: int
    n_duplicate_captions: int
    n_missing_images: int
    n_corrupt_images: int
    mean_chars: float
    mean_words: float
    label_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.n_missing == 0 and self.n_missing_images == 0 and self.n_corrupt_images == 0

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}

    def summary(self) -> str:
        lines = [
            f"筆數                {self.n_rows}",
            f"不重複 caption      {self.n_unique_captions}",
            f"缺失值              {self.n_missing}",
            f"空字串              {self.n_empty}",
            f"重複 caption        {self.n_duplicate_captions}",
            f"影像檔不存在        {self.n_missing_images}",
            f"影像損毀            {self.n_corrupt_images}",
            f"平均長度            {self.mean_chars:.1f} 字元 / {self.mean_words:.1f} 詞",
        ]
        if self.label_counts:
            lines.append("類別分佈")
            for label, count in sorted(self.label_counts.items(), key=lambda x: -x[1]):
                lines.append(f"    {label:<12}{count}")
        return "\n".join(lines)


def _image_state(path: Path) -> str:
    """回傳 ok / missing / corrupt。

    `verify()` 只檢查檔頭 —— 檔頭正常但資料截斷的圖會過關，訓練到那筆才炸。
    所以這裡用 `load()` 真的解碼一次。250 張圖成本可以接受。
    另外 `verify()` 執行完 file object 就報廢了，不能接著 load，要重開。
    """
    from PIL import Image

    if not path.exists():
        return "missing"
    try:
        with Image.open(path) as img:
            img.load()
        return "ok"
    except Exception:
        return "corrupt"


def validate_dataframe(
    df: pd.DataFrame, base_dir: Path | None = None, *, check_images: bool = True
) -> ValidationReport:
    """對 manifest 轉出來的 DataFrame 做完整體檢。"""
    missing_images = corrupt_images = 0
    if check_images and base_dir is not None:
        states = [_image_state(base_dir / rel) for rel in df["image"]]
        missing_images = states.count("missing")
        corrupt_images = states.count("corrupt")

    return ValidationReport(
        n_rows=len(df),
        n_unique_captions=int(df["text"].nunique()),
        n_missing=int(df.isnull().sum().sum()),
        n_empty=int((df.astype(str) == "").sum().sum()),
        n_duplicate_captions=int(df.duplicated(subset="text").sum()),
        n_missing_images=missing_images,
        n_corrupt_images=corrupt_images,
        mean_chars=float(df["text"].str.len().mean()),
        mean_words=float(df["text"].str.split().str.len().mean()),
        label_counts=(df["label"].value_counts().to_dict() if "label" in df.columns else {}),
    )


def main() -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg: Config = load_config(args.config)

    from astro_vlm.data.split import build_dataframe

    df = build_dataframe(cfg)
    report = validate_dataframe(df, cfg.resolve("paths.data_dir"))
    print(report.summary())

    if not report.ok:
        raise SystemExit("資料驗證未通過，見上方報告")
    print("\n驗證通過")


if __name__ == "__main__":
    main()
