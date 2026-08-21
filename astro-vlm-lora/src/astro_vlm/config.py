"""設定檔載入與種子固定。

硬性規定 2：隨機種子固定，而且只有一個來源 —— configs/config.yaml 的 `seed`。
程式碼裡任何地方都不應該再出現寫死的種子。
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


class Config(dict):
    """dict 的薄包裝，多一個 `cfg.get_path("a.b.c")` 的點號取值。"""

    def dot(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def resolve(self, path: str, default: Any = None) -> Path:
        """把設定裡的相對路徑接到 repo 根目錄上。"""
        value = self.dot(path, default)
        if value is None:
            raise KeyError(f"設定裡沒有 {path}")
        p = Path(value)
        return p if p.is_absolute() else REPO_ROOT / p


def _deep_merge(base: dict, extra: dict) -> dict:
    """後者覆蓋前者，巢狀 dict 逐層合併。"""
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> Config:
    """讀取根設定並把 `include:` 列出的子設定合併進來。

    合併順序：先 include 的檔案（依序），最後才是根檔案本身的鍵，
    所以根檔案永遠可以覆蓋子檔案。
    """
    root_path = Path(path) if path else DEFAULT_CONFIG
    if not root_path.is_absolute():
        root_path = REPO_ROOT / root_path
    if not root_path.exists():
        raise FileNotFoundError(f"找不到設定檔：{root_path}")

    with open(root_path, encoding="utf-8") as f:
        root = yaml.safe_load(f) or {}

    merged: dict = {}
    for rel in root.pop("include", []) or []:
        sub_path = root_path.parent / rel
        if not sub_path.exists():
            raise FileNotFoundError(f"{root_path.name} 的 include 找不到：{sub_path}")
        with open(sub_path, encoding="utf-8") as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})

    return Config(_deep_merge(merged, root))


def set_seed(seed: int, *, deterministic_torch: bool = True) -> int:
    """固定所有能固定的隨機源，回傳實際使用的種子。

    torch 只在已安裝時才處理 —— data/features 的測試不該因為沒有 torch 就失敗。
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        # cudnn.deterministic 會讓部分 kernel 變慢，但這個專案的瓶頸是
        # 模型大小不是 kernel 速度，換可重現性划算。
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def add_config_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """所有 CLI 入口共用的 --config 參數。"""
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="設定檔路徑（預設 configs/config.yaml）",
    )
    return parser
