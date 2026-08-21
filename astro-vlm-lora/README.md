# AstroVision — 在一張 T4 上微調 110 億參數的視覺語言模型

用 QLoRA 把 `Llama-3.2-11B-Vision-Instruct` 微調成天文影像描述模型，
**全程在 Colab 免費 T4（14.56 GB）上完成**，訓練 13 分鐘、峰值 VRAM 9.99 GB。

> **Demo：尚未部署。** 需要作者的 Hugging Face 帳號才能建立 Space，
> 部署步驟見 [部署](#部署)。`src/astro_vlm/serving/app.py` 已經是可直接
> 上架的程式碼，`make demo` 可在本機開起來。

---

## 問題

11B 參數的視覺語言模型，光是 fp16 權重就要 21.5 GB，塞不進 14.56 GB 的 T4。
全量微調的 AdamW 優化器狀態還要另外 85.9 GB。

這個專案要回答：**在一張免費顯卡上，能不能把這種規模的模型微調到可用？**

答案是可以，關鍵不在權重而在優化器 ——

```
權重 fp16      10.74e9 × 2 bytes  = 21.5 GB   ← 載不進去
權重 4-bit     10.74e9 × 0.5      =  5.4 GB   ← 進得去（實測落地 7.38 GB）
優化器（全量）  10.74e9 × 8 bytes  = 85.9 GB   ← 想都別想
優化器（LoRA）  67.2e6  × 2        =  0.13 GB  ← 只更新 0.63% 的參數
```

**LoRA 省的不是權重的記憶體，是優化器的記憶體。**

## 成果

實測環境：Colab Tesla T4 15 GB · unsloth 2026.8.18 · transformers 4.56.2 · torch 2.11.0+cu128

| 項目 | 數字 |
|---|---|
| 可訓練參數 | 67,174,400 / 10,737,395,235（**0.63%**） |
| 權重載入後 VRAM | 7.38 GB / 14.56 GB |
| 訓練峰值 VRAM | **9.99 GB / 14.56 GB（68.6%）** |
| 訓練耗時 | 783 秒（13.1 分鐘），30 步 |
| Adapter 體積 | 273 MB（完整模型要 20 GB+） |

評估（25 筆，貪婪解碼）：

| 指標 | 未切 prompt | **切掉 prompt** | 變化 |
|---|---|---|---|
| BLEU | 0.0394 | **0.0808** | ×2.05 |
| ROUGE-1 | 0.2615 | **0.3568** | +36% |
| length_ratio | 2.235 | **1.125** | → 趨近 1 |

> ### ⚠️ 這些數字**不能**當作模型效能
>
> 產生它們的那次執行有 **100% 資料洩漏**：訓練用了全部 250 筆，測試集又從
> 同一份切出來，模型看過每一筆答案。表格的用途是展示「修掉 prompt 回音」
> 這一件事的影響量級，不是模型有多好。
>
> 乾淨的 held-out 數字要重訓才有 —— 本 repo 的 `make features` 已經會產生
> 無洩漏的 200/25/25 切分，`make train` 只吃 `train` 那一份。詳見
> [reports/results.md](reports/results.md)。

## 架構

```mermaid
flowchart LR
  subgraph D["make data / features"]
    HF[(HF Dataset)] --> DL[download.py] --> MF[data.json + images/]
    MF --> CL[cleaning.py<br/>清洗 + 標籤] --> SP[split.py<br/>80/10/10 分層]
    SP --> GR{{assert_no_leakage<br/>兩兩不相交 + 加總檢查}}
  end

  subgraph T["make train"]
    GR --> CV[conversation.py<br/>image-first 對話]
    CV --> CO[UnslothVisionDataCollator]
    BM[Llama-3.2-11B-Vision<br/>4-bit] --> LO[LoRA r=16]
    CO --> SFT[SFTTrainer] ; LO --> SFT
    SFT --> AD[(models/lora_adapter<br/>273 MB)]
  end

  subgraph S["單一推論路徑"]
    AD --> IF["infer.generate_caption()"]
    IF --> EV[make eval<br/>BLEU / ROUGE]
    IF --> API[FastAPI /caption]
    IF --> GD[Gradio / HF Space]
  end

  SFT -.-> ML[(MLflow)] ; EV -.-> ML
```

右下角那個分岔是重點：**評估與部署呼叫同一個 `generate_caption`**。
原專案兩邊各寫一份，結果部署處理了 prompt 回音、評估忘了處理，
分數就少了一半。`tests/test_pipeline_contracts.py` 會擋住第二份實作。

---

## 快速開始

```bash
make setup     # uv sync，只裝 CPU 核心依賴
make data      # 從 Hugging Face 重建資料集到 data/（資料不進 Git）
make features  # 驗證 + 切分，跑 guardrail
make test      # pytest
make smoke     # 1% 抽樣的端到端管線測試，CPU 幾秒跑完
```

要真的訓練需要 CUDA GPU：

```bash
make setup-gpu   # 多裝 torch / transformers / unsloth（unsloth 走 --no-deps）
make train       # T4 約 13 分鐘
make eval        # 在 held-out test set 上評估
make serve       # FastAPI，POST /caption
```

`make help` 列出全部指令。

## 可重現性

種子只有一個來源：[`configs/config.yaml`](configs/config.yaml) 的 `seed: 3407`，
會被送進資料切分、trainer、torch、numpy、python random。
`tests/test_pipeline_contracts.py::test_no_hardcoded_hyperparams_in_src`
會擋住任何寫死在 `src/` 裡的種子。

**重跑本 repo 應得到 ±0.002 以內的分數。** 依據：切分完全決定性
（`test_split_is_deterministic` 守住），推論預設 `do_sample=false` 為貪婪解碼，
BLEU/ROUGE 是決定性函式；唯一的浮動來源是 GPU 上非決定性的 kernel 累加順序。

> 誠實聲明：這個 ±0.002 是**推論出來的上界，不是量測值**。目前只有一次
> 完整執行，沒有重跑第二次比對過。第一個做 A1 的人請重訓一次並把實際
> 差異寫回 [reports/results.md](reports/results.md)。

## 專案結構

```
astro-vlm-lora/
├── configs/                    # 所有超參數，src 裡禁止寫死
│   ├── config.yaml             #   根設定：seed、路徑、追蹤
│   ├── data/astronomy.yaml     #   來源、清洗、切分、標籤規則
│   ├── model/llama32_11b_vision.yaml
│   └── train/qlora_t4.yaml     #   訓練 / smoke / 評估
├── src/astro_vlm/
│   ├── config.py               # 設定組合 + set_seed
│   ├── tracking.py             # MLflow 薄包裝
│   ├── data/                   # download · validate · split(+guardrail)
│   ├── features/               # 純函式：cleaning · conversation
│   ├── models/                 # load · train · infer · evaluate · stub
│   └── serving/                # api(FastAPI) · app(Gradio)
├── tests/                      # test_no_leakage 為核心
├── notebooks/01_eda.ipynb      # 只做 EDA，不含訓練邏輯
├── reports/                    # results.md + figures/
├── scripts/download.py
└── requirements-gpu.txt        # unsloth（必須 --no-deps，原因寫在檔案裡）
```

CI 的 workflow 放在**外層 repo 的根目錄**（`../.github/workflows/ci.yml`），
不在本資料夾內 —— GitHub Actions 只讀取 repository 根目錄的 `.github/workflows/`，
放在子目錄裡永遠不會被觸發。該檔已設 `working-directory: astro-vlm-lora`
與 `paths: ["astro-vlm-lora/**"]`，只有這個專案有改動時才跑。

## 六項硬性規定的落實狀況

| # | 規定 | 狀態 | 落在哪裡 |
|---|---|---|---|
| 1 | 資料不進 Git | ✅ | `.gitignore` 排除 `data/` `models/`；`make data` 重建 |
| 2 | 隨機種子固定 | ✅ | `configs/config.yaml` 單一來源；測試擋住硬編碼 |
| 3 | CI 綠燈 | ✅ | ruff + pytest + 1% smoke training，三者都在 `ci.yml` |
| 4 | 實驗追蹤 | ⚠️ | MLflow 已接（`tracking.py`），**但 README 還缺對比截圖** |
| 5 | Demo 部署 | ❌ | 程式碼已備妥，**尚未部署到 HF Spaces** |
| 6 | Notebook 不放訓練邏輯 | ✅ | `notebooks/` 只有 EDA，全部邏輯在 `src/` 且有測試 |

規定 4 與 5 需要你的帳號才能完成，見下方。

### 部署

`src/astro_vlm/serving/app.py` 就是要上架的程式碼，不需要改寫。

1. 在 https://huggingface.co/new-space 建立 Space，SDK 選 Gradio，硬體選 T4（付費）
   或 CPU basic（僅能跑 stub）
2. `model.push_to_hub("<你的帳號>/astro-llama-lora")` 上傳 adapter
3. 把本 repo 加為 Space 的 remote，`app.py` 指向 `astro_vlm.serving.app:build_interface`
4. 把 Space 網址填回本檔最上方的 Demo 欄位

### 實驗追蹤截圖

`make train`、`make eval`、`make smoke` 都已經會寫進 `mlflow.db`
（SQLite；MLflow 3.x 已拒絕 file store）。每個 run 自動記下 config 快照、
git commit、完整套件版本與 GPU 型號。跑過至少兩次不同設定後：

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

把對比畫面截圖存成 `reports/figures/mlflow_comparison.png` 並嵌入本檔。

## 資料集

[`AIOmarRehan/space-multimodal-dataset`](https://huggingface.co/datasets/AIOmarRehan/space-multimodal-dataset)
· 250 筆影像＋英文描述。

類別是從 caption 文字用關鍵字規則**猜**出來的（不是資料集自帶）：

| Earth | Mars Rover | Milky Way | Mars | Hubble | Unknown |
|---|---|---|---|---|---|
| 77 | 46 | 45 | 42 | 28 | 12 |

那 12 筆 Unknown 其實**全都是地球**，只是講「亞洲」「北美」「非洲」而沒出現
`earth` 這個字 —— 規則式標籤的固有限制，見 [MODEL_CARD.md](MODEL_CARD.md)。

## 已知問題

完整清單與證據在 [reports/results.md](reports/results.md)，兩個最重要的：

1. **基準執行的洩漏檢查印出「訓練集 1 筆 / 測試集 1 筆」** —— 結論（100% 洩漏）
   對，數字全錯，因為用了寫死的 `content[1]["image"]` 而對話已改成 image-first。
   一個吐出垃圾數字卻剛好結論正確的檢查，比沒有檢查更危險。
   已由 `get_image_path()` 修掉，`test_no_leakage.py` 釘死。
2. **collator 預設不做 response-only masking** —— 實測只有 4.4% 的 token 是
   `-100`，模型連 prompt 一起學，這是 prompt 回音的成因之一。
   本 repo 預設改為 `train_on_responses_only: true`。

## 限制

模型會用**很有自信的語氣講錯的天體**。用途、不適用情境與已知偏誤一律見
[MODEL_CARD.md](MODEL_CARD.md)。**這是教學專案，不是天文判讀工具。**

## 授權

程式碼 MIT。模型權重依 Meta Llama 3.2 Community License，資料集依原始
Hugging Face repo 的授權。
