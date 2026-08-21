# 執行結果與已知問題

基準執行：**2026-08-20**，Colab 免費 T4。原始 notebook 見
`../../2026820/`（未進版控，屬於課程教材）。

本檔記錄的是**實際觀測到的輸出**，不是預期值。凡是與 README 或教材
說法不符的地方，以這裡為準。

---

## 1. 環境快照

啟動橫幅原文：

```
==((====))==  Unsloth 2026.8.18: Fast Mllama patching. Transformers: 4.56.2.
   \\   /|    Tesla T4. Num GPUs = 1. Max memory: 14.563 GB. Platform: Linux.
O^O/ \_/ \    Torch: 2.11.0+cu128. CUDA: 7.5. CUDA Toolkit: 12.8. Triton: 3.6.0
\        /    Bfloat16 = FALSE. FA [Xformers = None. FA2 = False]
```

三個可以直接下結論的事實：

- **`unsloth 2026.8.18` + `transformers 4.56.2` 可以跑。** 不需要把 unsloth
  釘到舊版。（先前嘗試釘 `2025.9.1` 反而導致 `generate` 掛在
  `StaticLayer object has no attribute max_batch_size`。）
- **`Xformers = None`** —— xformers 完全沒被用到，Mllama 走 PyTorch SDPA。
  安裝腳本裡那段依 torch 版本二選一的 xformers 邏輯是純負債。
- **`Bfloat16 = FALSE`** —— T4 是 Turing (sm_75)，unsloth 自動退回 float16。

一個非致命警告：

```
WARNING:unsloth.import_fixes: Ignoring an unusable torchao so LoRA can still be
built (Found version 0.10.0, but only versions above 0.16.0 are supported).
```

LoRA 照常建立，不影響結果。

## 2. 資源

| 階段 | 數字 |
|---|---|
| 權重載入後 | 7.38 GB / 14.56 GB |
| 訓練前已保留 | 8.645 GB |
| 訓練峰值 | **9.99 GB / 14.563 GB（68.6%）** |
| 訓練本身增量 | 1.345 GB |
| 訓練耗時 | 783.4 秒 = 13.06 分鐘（30 步） |
| Adapter 落檔 | 273 MB |

> 教材說「約 11.5 分鐘」，實測 13.06 分鐘。
> 教材說「下載約 5 GB」，實測載入後佔 7.38 GB。

**瓶頸是模型大小，不是 batch size** —— 10 GB 裡有 8.6 GB 只是「把模型放進去」。

## 3. 資料

250 筆，`aggressive` 清洗後**仍是 250 筆**（`drop_duplicates` 沒有移除任何一筆）。

規則式標籤分佈：

| Earth | Mars Rover | Milky Way | Mars | Hubble | Unknown |
|---|---|---|---|---|---|
| 77 | 46 | 45 | 42 | 28 | 12 |

> 原專案 README 寫 `Mars: 54` 而且沒有 Unknown 這一類，跟實際跑出來的不符。
> **守則一：相信執行輸出，不要相信 README。**

## 4. 評估

| 指標 | 未切 prompt | 切掉 prompt | 變化 |
|---|---|---|---|
| BLEU | 0.03944 | **0.08080** | ×2.05 |
| ROUGE-1 | 0.26151 | **0.35683** | +36% |
| ROUGE-2 | 0.08059 | — | |
| ROUGE-L | 0.22917 | — | |
| length_ratio | 2.235 | **1.125** | → 趨近 1 |
| translation_length | 856 | — | |
| reference_length | 383 | — | |

驗算對得上：`25 筆 × 15 詞的 prompt = 375`，`856 − 375 = 481`，
對比 reference 的 383 —— 剩下的差距才是模型真的話多。

### ⚠️ 這些數字不能當作模型效能

那次執行**訓練用了全部 250 筆**（訓練 log 印 `Num examples = 250`），
測試集又從同一份 `df` 切出來，所以 **100% 洩漏**。

三個偏誤方向還互相抵銷：

| 因素 | 方向 |
|---|---|
| 資料洩漏（模型見過答案） | 高估 |
| Prompt 回音（分母被汙染） | 低估 |
| 只訓練 0.96 個 epoch | 低估 |

方向不同、量級不明，所以這個數字**根本不能用**。

---

## 5. 已知問題

### 問題 1 — 洩漏檢查吐出垃圾數字（已修）

執行輸出：

```
訓練集 1 筆 / 測試集 1 筆
洩漏 1 筆 —— 佔測試集 100%
```

**結論（100% 洩漏）是對的，數字全錯** —— 實際是 250 筆 / 25 筆。

成因：那格用寫死的 `content[1]["image"]` 取圖片路徑，但對話已改成
image-first，所以 `content[1]` 是**文字**那個 dict。而
`Dataset.from_list` 會把兩個不同 schema 的 dict 合併、缺的 key 補成 `None`，
於是它不噴 `KeyError`、**安靜地回傳 `None`**，整個集合塌成 `{None}`，
長度變成 1。

一個吐出垃圾數字卻剛好結論正確的檢查，比沒有檢查更危險。

**修法**：`features/conversation.py::get_image_path()` 用 `type` 找、
用 `.get()` 取值。`tests/test_no_leakage.py::test_leak_check_counts_are_not_collapsed`
把這個 bug 連同它的成因一起釘死。

### 問題 2 — collator 沒有做 response-only masking（已改預設）

M2-4 的執行輸出：

```
序列長度： (45,)
被遮掉（-100）的比例：4.4%

實際會被學的內容：
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

You are an expert astronomer. Describe accurately what you see in this image.<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

A satellite image of Earth showing the curvature and scattered clouds over the Atlantic Ocean.<|eot_id|>
```

教材說「loss 只算 assistant 那一段」、「遮掉的比例大概九成以上」。
**兩句都不成立。** 只有 4.4%（45 個 token 裡的 2 個）被遮成 `-100`，
而且 decode 出來的「會被學的內容」**包含整段 user prompt**。

也就是說模型連題目一起學 —— 這正是 prompt 回音的成因之一。

成因：`UnslothVisionDataCollator` 的 `train_on_responses_only` 預設是 `False`。

另外「圖片本身就佔了大量 token」的說法也不對：序列長度只有 45。
Mllama 是 cross-attention 架構，影像走獨立的 encoder，
在 `input_ids` 裡**只佔一個 `<|image|>` token**，不是幾百個 patch token。

**修法**：`configs/train/qlora_t4.yaml` 預設 `train_on_responses_only: true`。
`tests/test_pipeline_contracts.py::test_collator_default_does_not_mask_prompt`
同時釘住「預設不遮」的事實與「開啟後恰好遮掉 prompt」的正確行為。

### 問題 3 — 三個教學 bug（刻意保留在原教材，本 repo 已全數修掉）

| | 原教材位置 | 本 repo 的處置 |
|---|---|---|
| Bug #1 prompt 回音 | M5-1 直接 decode 整條 output | `infer.generate_caption` 一律用 token 長度切掉 prompt |
| Bug #2 資料洩漏 | M4 用整個 df 訓練 | `make features` 產生 200/25/25，`assert_no_leakage` 守住 |
| Bug #4 `temperature` 無 `do_sample` | M5-1 評估迴圈 | `GenerationSettings` 強制明寫，greedy 時不傳 temperature |

---

## 6. 尚未完成

| 項目 | 狀態 | 誰能做 |
|---|---|---|
| 用無洩漏切分重訓 | 未做 | 需要 GPU，約 13 分鐘 |
| 乾淨的 held-out BLEU/ROUGE | 未做 | 同上 |
| 重跑一次驗證 ±0.002 的可重現性宣稱 | 未做 | 同上 |
| Validation loss 曲線（判斷過擬合） | 未做 | `configs` 已設 `eval_steps: 10`，重訓即有 |
| MLflow 實驗對比截圖 | 未做 | 需跑過至少兩組設定 |
| 部署到 HF Spaces | 未做 | 需要作者的 HF 帳號 |
| CIDEr / CLIPScore / LLM-as-judge | 未實作 | BLEU 對 captioning 不適合，見 MODEL_CARD |

前三項是同一次重訓就能一併完成的。

---

## 7. 本機驗證（無 GPU 也能做的部分）

在 Windows + Python 3.12 上執行，不需要 GPU：

```
ruff check + format --check      通過
pytest                            43 passed
smoke training（1% 抽樣 + stub）  通過
FastAPI 模組 import               通過
MLflow 記錄                       1 run，含完整套件版本與 metrics
```

smoke 驗證的範圍：設定載入 → 資料 → 清洗 → 標籤 → 切分 → guardrail →
對話格式 → collator → 訓練迴圈骨架 → adapter 落檔 → MLflow。
**不驗證**模型品質、CUDA kernel、量化。
