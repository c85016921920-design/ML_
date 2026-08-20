# Llama-3.2-11B-Vision 天文影像描述微調（T4 修正版）

在一張 Colab 免費 T4（14.7 GB）上，用 QLoRA 微調 110 億參數的視覺語言模型
Llama-3.2-11B-Vision-Instruct，任務是天文影像描述。

這個 repo 是課程實作本 `學生實作本_T4.ipynb` 的**可執行修正版**。原版在 2025/09
測過，之後因為 `unsloth` / `huggingface_hub` 版本推進而無法執行；本版修掉 11 個
環境與程式錯誤，逐項說明見 [FIXES.md](FIXES.md)。

**原版刻意保留的三個教學 bug 全部原封不動保留**——那是教材的一部分，不是疏漏。

---

## 快速開始

1. 在 Colab 開啟 `學生實作本_T4_fixed.ipynb`
2. **執行階段 → 變更執行階段類型 → T4 GPU**
3. 跑 **M0｜環境安裝**
4. **執行階段 → 重新啟動工作階段**（必做）
5. 從 M0 的驗證格往下，一格一格跑

### 執行順序

```
M0 安裝  →  重新啟動工作階段  →  課前（資料）  →  M1（模型）  →  M2 ... M7
```

重啟後 `/content` 的檔案還在（資料集不用重下載），但 Python 變數全部清空。
「課前」那格必須重跑一次，`os` / `BASE` / `df` 才會存在——後面每一格都靠它們。

原版的順序是「課前 → 安裝 → 模型」，那個順序本身就是 bug：課前會先
`import datasets`，安裝格再把 `datasets` 換版，但 Python 不會重載已經進
`sys.modules` 的模組。

---

## 課程結構

| 模組 | 內容 |
|---|---|
| **M0** | 環境安裝（本版新增；原版散在 M1 裡） |
| 課前 | 從 Hugging Face 取得資料集，還原成 `data.json` + `images/` |
| **M1** | 4-bit 載入 11B 模型、掛上 LoRA |
| **M2** | 多模態對話格式、chat template、collator 在做什麼 |
| **M3** | 資料集體檢、標籤推斷、清洗的代價、影像檢查 |
| **M4** | 建立 `SFTTrainer` 並訓練（30 步，約 11.5 分鐘） |
| **M5** | 評估，以及親手抓出三個 bug |
| **M6** | 只存 adapter、用 Gradio 試模型 |
| **M7** | 五條守則與作業 |

### M5 刻意保留的三個教學 bug

| | 位置 | 症狀 | 在哪裡揭曉 |
|---|---|---|---|
| Bug #1 | M5-1 的 `tokenizer.decode(out[0], ...)` | 沒切掉 prompt，BLEU 的 `length_ratio` ≈ 2 | M5-2 |
| Bug #2 | M4 用整個 `df` 訓練、M5-1 又從整個 `df` 切測試集 | 測試集 100% 洩漏 | M5-3 |
| Bug #4 | M5-1 傳了 `temperature=1.0` 卻沒傳 `do_sample` | temperature 被默默忽略 | M5-4 |

**先照原樣跑，讓分數難看**，後面三格才有東西可講。

---

## 資源需求

| 項目 | 數字 |
|---|---|
| GPU | Colab 免費 T4，14.7 GB |
| 模型下載 | 約 7.2 GB（4-bit 預量化） |
| 訓練峰值記憶體 | 約 10 GB / 14.7 GB |
| 訓練時間 | 30 步約 11.5 分鐘 |
| 資料集 | 250 筆（清洗後略少） |

T4 是 Turing（sm_75），**不支援 bfloat16**。unsloth 會自動退回 float16，
啟動橫幅印 `Bfloat16 = FALSE` 是正常的。

---

## 環境

Colab 上請用 notebook 裡的 **M0** 那格，不要用 `requirements.txt`——
在 Colab 直接 `pip install -r` 會連 torch 一起重裝。

`requirements.txt` 是給本機／其他環境參考的版本組合，也是版本錯配時的對照表。

關鍵限制：

```
unsloth == unsloth_zoo == 2025.9.1     # 要和 transformers 同一批，不能抓最新
transformers == 4.56.2
trl == 0.22.2
huggingface_hub >= 0.34.0, < 1.0       # hub 1.0 換用 httpx，unsloth_zoo 接不住新例外
```

不要裝 `xformers`（Mllama 走 SDPA）也不要另外裝 `triton`（torch 自帶）。

---

## 資料集

[`AIOmarRehan/space-multimodal-dataset`](https://huggingface.co/datasets/AIOmarRehan/space-multimodal-dataset)

原始專案從作者私人的 Google Drive 讀 `astronomy_dataset.zip`，那份沒有公開。
「課前」那格改從 Hugging Face 抓同一份資料，還原成 notebook 需要的磁碟結構：

```
/content/astronomy_dataset/
├── data.json        [{"image_id", "text", "image": "images/001.jpg"}, ...]
└── images/
    ├── 001.jpg
    └── ...
```

---

## 檔案

```
.
├── README.md                      # 本檔
├── FIXES.md                       # 11 項修正的逐項說明（含原始 traceback）
├── requirements.txt               # 版本組合（參考用，Colab 請用 M0）
├── .gitignore
└── 學生實作本_T4_fixed.ipynb      # 修正版 notebook（70 格）
```

原版 `學生實作本_T4.ipynb` 沒有動，仍在上一層目錄。
