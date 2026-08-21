"""從 Hugging Face 取得資料集並還原成磁碟結構。

硬性規定 1：資料絕對不進 Git。原始專案從作者私人的 Google Drive 讀
`astronomy_dataset.zip`（未公開），這裡改用 HF 上的公開鏡像重建同一份結構：

    data/astronomy/
    ├── data.json        [{"image_id", "text", "image": "images/001.jpg"}, ...]
    └── images/001.jpg ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astro_vlm.config import Config, add_config_arg, load_config


def download_dataset(cfg: Config, *, force: bool = False) -> Path:
    """下載並落地資料集，回傳 manifest（data.json）的路徑。

    已經存在就直接跳過 —— 重跑 `make data` 不會重新下載。
    """
    from datasets import load_dataset

    base = cfg.resolve("paths.data_dir")
    manifest = base / cfg.dot("data.manifest_name", "data.json")
    images_dir = base / cfg.dot("data.images_subdir", "images")

    if manifest.exists() and not force:
        n = len(json.loads(manifest.read_text(encoding="utf-8")))
        print(f"已存在，跳過下載：{manifest}（{n} 筆）")
        return manifest

    repo = cfg.dot("data.hf_repo")
    split = cfg.dot("data.hf_split", "train")
    print(f"從 Hugging Face 下載：{repo} [{split}]")

    ds = load_dataset(repo, split=split)
    print("欄位：", ds.column_names, "| 筆數：", len(ds))

    images_dir.mkdir(parents=True, exist_ok=True)
    quality = int(cfg.dot("data.jpeg_quality", 95))
    subdir = cfg.dot("data.images_subdir", "images")

    records = []
    seen_ids: set[str] = set()
    for row in ds:
        image_id = str(row["image_id"]).strip()
        if image_id.isdigit():
            image_id = image_id.zfill(3)
        if image_id in seen_ids:
            # 同一個 image_id 會寫到同一個檔名、互相覆蓋，最後變成
            # 「兩列指向同一張圖」—— 那是切分階段抓不到的隱性洩漏。
            raise ValueError(f"重複的 image_id：{image_id}，資料來源有問題")
        seen_ids.add(image_id)

        rel = f"{subdir}/{image_id}.jpg"
        row["image"].convert("RGB").save(base / rel, quality=quality)
        records.append({"image_id": image_id, "text": row["text"], "image": rel})

    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(records)} 筆 → {manifest}")
    return manifest


def main() -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--force", action="store_true", help="即使已存在也重新下載")
    args = parser.parse_args()
    download_dataset(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
