# Model Card — AstroVision LoRA

`Llama-3.2-11B-Vision-Instruct` 的 QLoRA adapter，微調目標是天文影像的
**單句英文描述**。

| | |
|---|---|
| 基礎模型 | `unsloth/Llama-3.2-11B-Vision-Instruct-unsloth-bnb-4bit`（4-bit NF4） |
| 微調方式 | LoRA r=16, alpha=16, dropout=0，掛在 vision + language 的 attention 與 MLP |
| 可訓練參數 | 67,174,400（總參數 10,737,395,235 的 0.63%） |
| Adapter 體積 | 273 MB |
| 訓練資料 | 250 筆天文影像＋英文 caption |
| 訓練硬體 | 單張 Tesla T4 15 GB，13.1 分鐘，峰值 9.99 GB |
| 授權 | adapter 依 Meta Llama 3.2 Community License |

---

## 用途

**這是一個教學專案的產物。** 它存在的目的是示範「11B VLM 如何在免費顯卡上
微調」，以及「一份看起來很專業的 code 裡可以藏多少 bug」。

### 適用

- 教學：展示 QLoRA、多模態對話格式、資料洩漏、評估指標陷阱
- 風格遷移的示範：把模型從「文情並茂的長散文」改成「一句話、全小寫、無標點」
- 作為自己微調 VLM 的起始骨架

### 不適用（重要）

- **任何天文判讀、科學分析、教育內容產生**。模型不具備可靠的天體辨識能力。
- **任何需要事實正確性的場景**。見下方「已知失敗模式」。
- **非天文影像**。訓練資料只涵蓋五類太空影像，其他輸入的行為未定義。
- **英文以外的語言**。

---

## 已知失敗模式

### 1. 高度自信地認錯天體

基準執行的**微調前**輸出就示範了這件事 —— 給它一張地球的衛星照，
原廠模型寫出一整段關於月球的描述：

> 輸入：`images/001.jpg`（地球，大西洋上空的雲層）
> 輸出：`From the vantage point of space, I observe the moon, which appears as
> a rugged and barren surface with numerous craters...`
> 正確答案：`A satellite image of Earth showing the curvature and scattered
> clouds over the Atlantic Ocean.`

它不只認錯，還鉅細靡遺地描述了不存在的隕石坑。微調會改變**說話風格**，
不會修好**辨識能力** —— 250 筆資料教不了模型新知識。

### 2. 輸出風格被清洗策略汙染

預設的 `aggressive` 清洗把訓練目標轉成全小寫、刪掉所有標點與數字，
所以模型學會了**不寫大寫、不用句號、不講數字**。這不是模型的缺陷，
是訓練目標的缺陷 —— 分析用的清洗被誤用成訓練目標。

要改行為：`configs/data/astronomy.yaml` 的 `data.cleaning` 換成 `conservative`
再重訓。

`aggressive` 還有一個副作用：連字號被刪除而非替換成空白，
`wide-angle` → `wideangle`，造出一個不存在的英文字並教給模型。

### 3. Prompt 回音（若繞過 `generate_caption`）

`model.generate` 回傳輸入＋輸出的完整序列。直接 decode 整條會把題目
一起吐出來。本 repo 的 `models/infer.generate_caption` 一律用 token 長度
切掉 prompt，**只要不自己另外寫一份推論邏輯就不會遇到**。

---

## 已知偏誤

### 資料分佈嚴重不均

類別是從 caption 文字用關鍵字規則猜出來的，不是資料集自帶的標註：

| 類別 | 筆數 | 佔比 |
|---|---|---|
| Earth | 77 | 30.8% |
| Mars Rover | 46 | 18.4% |
| Milky Way | 45 | 18.0% |
| Mars | 42 | 16.8% |
| Hubble | 28 | 11.2% |
| Unknown | 12 | 4.8% |

**近三分之一是地球。** 模型對地球影像的描述品質會明顯優於其他類別，
而且在不確定時傾向猜「地球」。

### 標籤本身就是錯的

那 12 筆 `Unknown` **其實全都是地球影像**，只是 caption 講「亞洲大陸」
「北美洲」「非洲」而沒出現 `earth` 這個字。規則式標籤抓不到同義表達。

標籤規則是**有序的 if-elif 鏈**，一句話同時提到 earth 和 hubble 會被判成
先出現的規則。這些標籤只用於分層切分與 EDA，**不是訓練目標**，
所以不直接影響模型 —— 但會影響切分的類別平衡。

### 地理與文化覆蓋

資料集的地球影像以大西洋、北美、非洲視角為主。其他區域的影像
未在訓練分佈內。

---

## 評估

**目前沒有可信的 held-out 分數。**

現有數字（BLEU 0.0808 / ROUGE-1 0.3568）來自一次 **100% 資料洩漏**的執行 ——
訓練用了全部 250 筆，測試集又從同一份切出來。那些數字只能用來比較
「修掉 prompt 回音前後」的差異，不能當作效能。

乾淨的評估需要用 `make features` 產生的 200/25/25 切分重訓，見
[reports/results.md](reports/results.md)。

### 指標本身的限制

**BLEU 對 image captioning 本來就不適合。** 一張圖有無限多種正確描述，
兩句都對但用字不重疊，BLEU 照樣給接近零的分數。基準執行的實例：

> 預測：`a photograph of the hubble space telescope in orbit above earth illuminated by sunlight`
> 參考：`an image showing hubbles metallic body glinting in sunlight with the darkness of space behind it`

兩句都正確描述了同一張圖，BLEU 幾乎不給分。

合適的替代指標是 CIDEr、CLIPScore，或 LLM-as-judge。本 repo 尚未實作。

---

## 環境與可重現性

實測跑通的組合（2026-08-20）：

```
Tesla T4 15 GB (sm_75, Bfloat16 = FALSE)
unsloth 2026.8.18 · unsloth_zoo 2026.8.13 · transformers 4.56.2
trl 0.22.2 · torch 2.11.0+cu128 · triton 3.6.0 · CUDA Toolkit 12.8
Xformers = None · FA2 = False
```

`transformers` 必須釘在 `4.56.2`。4.57+ 的 KV cache 重構會讓 Mllama 的
`generate` 掛在 `AttributeError: 'StaticLayer' object has no attribute
'max_batch_size'`。

種子固定為 3407（`configs/config.yaml` 單一來源）。

---

## 環境足跡

一次完整訓練約 13 分鐘的單張 T4，屬於可忽略的量級。這也是本專案的
論點之一：**不是每個微調都需要 8 張 A100。**

---

## 聯絡與回報

問題請開 issue。若發現模型產生誤導性的天文描述，那不是 bug ——
那正是本 model card 警告的行為。**不要把它當成天文判讀工具。**
