#!/usr/bin/env python
"""下載資料集。硬性規定 1：資料不進 Git，用這支腳本重建。

    python scripts/download.py                 # 已存在就跳過
    python scripts/download.py --force         # 強制重下

實際邏輯在 src/astro_vlm/data/download.py —— 這裡只是給 README 一個
好記的入口，不放任何邏輯（否則就變成第二份實作）。
"""

from astro_vlm.data.download import main

if __name__ == "__main__":
    main()
