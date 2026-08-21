"""載入 manifest、套用清洗與標籤、切成 train/valid/test，並守住不洩漏。

守則：`assert_no_leakage` 是 guardrail，不是選配。它不花時間，
但會在你犯錯的那一秒攔下你，而不是等你把結果報出去之後。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from astro_vlm.config import Config, add_config_arg, load_config, set_seed
from astro_vlm.features.cleaning import clean_caption, detect_label


class LeakageError(AssertionError):
    """切分之間有重疊，或同一張圖出現在多列。"""


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "valid": self.valid, "test": self.test}

    def sizes(self) -> dict[str, int]:
        return {name: len(frame) for name, frame in self.as_dict().items()}


def build_dataframe(cfg: Config) -> pd.DataFrame:
    """讀 manifest → 清洗 caption → 推斷標籤 →（可選）去重。"""
    base = cfg.resolve("paths.data_dir")
    manifest = base / cfg.dot("data.manifest_name", "data.json")
    if not manifest.exists():
        raise FileNotFoundError(f"找不到 {manifest} —— 先跑 `make data`")

    df = pd.DataFrame(json.loads(manifest.read_text(encoding="utf-8")))
    df["text_raw"] = df["text"]

    mode = cfg.dot("data.cleaning", "aggressive")
    df["text"] = df["text"].map(lambda t: clean_caption(t, mode))

    rules = cfg.dot("data.label_rules", [])
    default = cfg.dot("data.label_default", "Unknown")
    # 標籤從「原始」caption 推斷 —— aggressive 清洗會殺掉數字與標點，
    # 但關鍵字都是純字母，兩者結果相同；用原始文字語意上比較正確。
    df["label"] = df["text_raw"].map(lambda t: detect_label(t, rules, default))

    if cfg.dot("data.drop_duplicate_captions", True):
        before = len(df)
        df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
        if before != len(df):
            print(f"去除重複 caption：{before} → {len(df)}")

    return df


def split_dataframe(df: pd.DataFrame, cfg: Config) -> Splits:
    """80 / 10 / 10 切分，預設依 label 分層。

    為什麼要分層：250 筆切出 25 筆測試集，純隨機很容易讓某個類別在測試集
    掛零，BLEU 就會跟著抽籤結果上下跳。分層讓重跑的分數穩定得多。
    """
    from sklearn.model_selection import train_test_split

    seed = int(cfg.dot("seed", 3407))
    test_size = float(cfg.dot("data.split.test_size", 0.2))
    valid_ratio = float(cfg.dot("data.split.valid_ratio", 0.5))
    stratify_col = cfg.dot("data.split.stratify_by")

    def _strat(frame: pd.DataFrame):
        if not stratify_col or stratify_col not in frame.columns:
            return None
        counts = frame[stratify_col].value_counts()
        # 某類別只有一筆時 sklearn 會拒絕分層，退回純隨機而不是整個失敗。
        if counts.min() < 2:
            print(f"類別 {counts.idxmin()!r} 只有 {counts.min()} 筆，這一層改用隨機切分")
            return None
        return frame[stratify_col]

    train_df, holdout = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=_strat(df)
    )
    valid_df, test_df = train_test_split(
        holdout, test_size=valid_ratio, random_state=seed, stratify=_strat(holdout)
    )

    return Splits(
        train=train_df.reset_index(drop=True),
        valid=valid_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
    )


def assert_no_leakage(splits: dict[str, set[str]], total_rows: int | None = None) -> None:
    """Guardrail。`splits` 是 {切分名稱: 該切分的圖片識別集合}。

    兩道檢查：

    1. **三組兩兩不相交。** 原專案只查了 train vs test —— valid 漏進 test
       一樣是洩漏，只是更難發現。

    2. **不重複圖片總數 == 原始列數。** 抓的是另一種洩漏：同一張圖出現在
       多列，被 set 摺疊了。第 1 道完全抓不到這種。

    Raises:
        LeakageError: 任一道沒過。訊息會印出「是哪幾張」，不只印數量。
    """
    # 用慣用順序（train → valid → test）報配對，不要字母序 ——
    # 「test 和 valid 重疊」讀起來像反了，「valid 和 test 重疊」才是人話。
    canonical = ["train", "valid", "test"]
    names = [n for n in canonical if n in splits] + sorted(set(splits) - set(canonical))
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = splits[a] & splits[b]
            if overlap:
                raise LeakageError(
                    f"{a} 和 {b} 重疊 {len(overlap)} 筆，例如：{sorted(overlap)[:3]}"
                )

    if total_rows is not None:
        unique_total = sum(len(s) for s in splits.values())
        if unique_total != total_rows:
            raise LeakageError(
                f"三組共 {unique_total} 張不重複圖片，但原始有 {total_rows} 列 —— 有重複圖片"
            )


def image_keys(df: pd.DataFrame) -> set[str]:
    """一個切分的圖片識別集合。用相對路徑，跨平台一致。"""
    return set(df["image"].astype(str))


def write_splits(splits: Splits, out_dir: Path) -> dict[str, Path]:
    """把切分寫成 CSV，讓訓練與評估讀同一份、不各切一次。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, frame in splits.as_dict().items():
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        written[name] = path
    return written


def load_splits(out_dir: Path) -> Splits:
    frames = {}
    for name in ("train", "valid", "test"):
        path = out_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path} —— 先跑 `make features`")
        frames[name] = pd.read_csv(path)
    return Splits(**frames)


def main() -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg: Config = load_config(args.config)
    set_seed(int(cfg.dot("seed", 3407)))

    df = build_dataframe(cfg)
    splits = split_dataframe(df, cfg)

    keys = {name: image_keys(frame) for name, frame in splits.as_dict().items()}
    assert_no_leakage(keys, total_rows=len(df))

    out_dir = cfg.resolve("paths.data_dir") / "splits"
    written = write_splits(splits, out_dir)

    sizes = splits.sizes()
    print(
        f"Train {sizes['train']} / Valid {sizes['valid']} / Test {sizes['test']}"
        f"    （原始 {len(df)} 筆）"
    )
    print("guardrail 通過：兩兩不相交、無重複圖片")
    for name, path in written.items():
        print(f"  {name:<6}→ {path.relative_to(cfg.resolve('paths.data_dir').parent.parent)}")


if __name__ == "__main__":
    main()
