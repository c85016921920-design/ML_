# 修正清單

`學生實作本_T4.ipynb` → `學生實作本_T4_fixed.ipynb`。

原版在 2025/09 可以執行。之後 `unsloth` 與 `huggingface_hub` 版本推進，
原版的安裝格「只釘了一半」的版本策略就開始壞掉。

**原版刻意保留的三個教學 bug（Bug #1 prompt 回音、Bug #2 資料洩漏、
Bug #4 `do_sample`）全部原封不動保留。** 下面 11 項都不是那三個。

| # | 分類 | 位置 | 一句話 |
|---|---|---|---|
| 1 | 環境 | 整本 | 安裝移到 M0，明確要求重啟 |
| 2 | 環境 | 安裝格 | 移除 `%%capture` |
| 3 | 環境 | 安裝格 | 移除 xformers 與 triton |
| 4 | 環境 | 安裝格 | unsloth / unsloth_zoo 釘版本 |
| 5 | 環境 | 安裝格 | `huggingface_hub < 1.0` ← **實際的 crash** |
| 6 | 程式 | M1 | 模型 repo 名稱寫死 4-bit 版 |
| 7 | 程式 | M2-1 | 圖片排到文字前面 |
| 8 | 程式 | M2-1 / M5-1 / M5-3 / Lab 5-B | 取代 5 處寫死的 `content[1]["image"]` |
| 9 | 程式 | Lab 5-B | guardrail 從 1 組配對補成 3 組 + 加總檢查 |
| 10 | 程式 | M2-3 | 不再依賴上一格的 `messages` |
| 11 | 可用性 | M0 / M1 / M5-1 | 版本自我驗收、記憶體回報、進度條 |

---

## 5 —— `huggingface_hub` 沒有上限（實際的 crash）

**優先講這個，因為它是唯一會讓 notebook 完全跑不動的一項。**

原版：

```python
!pip install --no-deps unsloth          # 不釘版本
!pip install transformers==4.56.2       # 要求 huggingface_hub < 1.0
!pip install sentencepiece protobuf "datasets>=3.4.1,<4.0.0" "huggingface_hub>=0.34.0" hf_transfer
                                        #                     ^^^^^^^^^^^^^^^^^^^^^^ 沒有上限
```

`transformers==4.56.2` 本來就要求 `huggingface_hub<1.0`。但最後一行**單獨**安裝
hub，pip 在那一次呼叫裡看不到 transformers 的限制，於是把上限蓋掉，裝了 hub 1.x。

hub 1.0 把 HTTP 底層從 `requests` 換成 `httpx`，例外類別也跟著改名。
`unsloth_zoo` 載 processor 時會去問 repo 有沒有 `additional_chat_templates/`
資料夾——**絕大多數 repo 都沒有，回 404 是正常的**——但舊的
`except EntryNotFoundError` 接不住新的 `RemoteEntryNotFoundError`：

```
HTTPStatusError: Client error '404 Not Found' for url
'https://huggingface.co/api/models/unsloth/Llama-3.2-11B-Vision-Instruct-unsloth-bnb-4bit/tree/main/additional_chat_templates?...'

The above exception was the direct cause of the following exception:

RemoteEntryNotFoundError: 404 Client Error.
Entry Not Found ... additional_chat_templates does not exist on "main"

During handling of the above exception, another exception occurred:

RuntimeError: Unsloth: Could not load the tokenizer/processor. If you are
offline, make sure the tokenizer files exist in the checkpoint folder ...
```

最外層是 `HTTPStatusError`——那是 **httpx** 的類別，不是 requests 的。這行就是
「你裝到 hub 1.x」的證據。

**修法**：`"huggingface_hub>=0.34.0,<1.0"`，而且把所有「會解依賴」的套件塞進
**同一個** pip 指令，讓 resolver 一次看到全部限制。

---

## 1 —— 執行順序

原版：`課前（資料）→ M1 安裝 → M1 模型`。

課前那格會先 `import datasets`，安裝格再把 `datasets` 換版到 `<4.0.0`。
但 Python 不會重載已經進 `sys.modules` 的模組，所以記憶體裡還是舊的。
transformers / huggingface_hub 同理，而且原版**完全沒有提到要重啟**。

**修法**：安裝獨立成 M0，排在 `!nvidia-smi` 之後、課前之前，並在格子結尾印出
大字的「去重新啟動工作階段」。順序變成：

```
M0 安裝 → 重啟 → 課前（資料）→ M1（模型）→ ...
```

重啟後 `/content` 的檔案還在，`build_local_dataset()` 會印「已存在，跳過下載」，
所以重跑課前那格只要幾秒。

> 附帶確認：課前那格第一行 `!pip install -q datasets` **不會**破壞 M0 釘好的
> `datasets<4.0.0`。`pip install`（沒有 `-U`）碰到已滿足的需求只會印
> `Requirement already satisfied` 就結束。這行現在是 no-op，保留無妨。

---

## 2 —— `%%capture`

原版安裝格第一行是 `%%capture`，它會吞掉**整格**的輸出，包含 pip 的錯誤訊息。
任何一行 pip 失敗，畫面上一個字都不會出現，格子還是顯示綠勾——
於是錯誤看起來像是發生在下一格（載模型那格）。

**修法**：拿掉 `%%capture`，改用 `pip install -q`。`-q` 只關進度條，錯誤照噴。

---

## 3 —— xformers 與 triton

原版：

```python
v = re.match(r"[0-9\.]{3,}", str(torch.__version__)).group(0)
xformers = "xformers==" + ("0.0.32.post2" if v == "2.8.0" else "0.0.29.post3")
```

這是寫死的二分支，**只認得 torch 2.8.0**。Colab 的 torch 一旦不是 2.8.0，
就一律掉進 `else`，裝到為 **torch 2.6.0** 編譯的 `0.0.29.post3`。
又因為加了 `--no-deps`，pip 不會抗議，等到 import 才噴 `undefined symbol`
或 `No operator found for memory_efficient_attention_forward`。

**修法**：整個拿掉。Llama-3.2-Vision（Mllama）走 PyTorch SDPA，不需要 xformers；
裝一個版本對不上的純粹是負債。

`triton` 一併拿掉——torch 自己就帶一個版本相符的，`--no-deps` 另外裝反而會蓋掉它。

---

## 4 —— unsloth 沒釘版本

原版釘了 `transformers==4.56.2` 和 `trl==0.22.2`（都是 2025/09），
卻讓 `unsloth` 和 `unsloth_zoo` 抓最新。

`unsloth_zoo` 在 import 時對 transformers 做 monkey-patch，而且有版本檢查。
最新版 unsloth 撞上快一年前的 transformers，典型症狀是
`ImportError: cannot import name ...`、
`NotImplementedError: Unsloth: Your transformers version ...`，
或發生在 patching 函式裡的 `AttributeError`。

**修法**：`unsloth==2025.9.1` + `unsloth_zoo==2025.9.1`。
**要釘就全部釘，不釘就全部不釘**——半釘半不釘一定會壞。

> 若 pip 說 `No matching distribution found`，它會列出所有可用版本，
> 挑一個相近的 `2025.9.x` / `2025.10.x`，兩個套件用同一個號碼。

---

## 6 —— 模型 repo 名稱

原版寫 `"unsloth/Llama-3.2-11B-Vision-Instruct"`，靠 unsloth 的 `mapper.py`
在 `load_in_4bit=True` 時自動換成 4-bit 版。**那條路是通的**，這項不是 bug 修正，
只是少一個變因：直接寫死 `"unsloth/Llama-3.2-11B-Vision-Instruct-unsloth-bnb-4bit"`。

同時更正文件：M1 的說明原本寫「下載約 5 GB」。5.4 GB 是
`10.74e9 × 0.5 bytes` 的理論值，**實際下載約 7.2 GB**——4-bit 只套用在 Linear 層，
embedding、LayerNorm 和視覺編碼器的一部分仍是 fp16，再加上量化本身要存的
scale / zero-point。

---

## 7 —— 圖片和文字的順序

原版 `convert_to_conversation`（訓練資料）是**文字在前、圖片在後**：

```python
{"role": "user", "content": [
    {"type": "text",  "text": INSTRUCTION},
    {"type": "image", "image": ...},
]}
```

但 notebook 裡**每一個**推論路徑都是反的——M2-2、M2-3、M5-1 的評估迴圈、
M5-2 的 `generate_caption`，全部是 `{"type":"image"}` 在前。

Mllama 的 chat template **照 list 順序逐項展開**，不會幫你重排：

```
訓練： ...user<|end_header_id|>\n\nYou are an expert astronomer...<|image|><|eot_id|>
推論： ...user<|end_header_id|>\n\n<|image|>You are an expert astronomer...<|eot_id|>
```

`<|image|>` 的位置不同，cross-attention mask 就不同——那個 mask 決定「哪些 text
token 看得到這張圖」。模型學到「圖在句尾」，推論時圖跑到句首，等於在測一個
沒訓練過的配置，會壓低 M5 的 BLEU。

**修法**：改訓練端（只有一處），對齊已經是 image-first 的四個推論端。
Meta 官方範例也是 image 在前。

M2-2 那格加了一段驗證，會印出兩邊 `<|image|>` 的位置並比對。

---

## 8 —— 寫死的 `content[1]["image"]`

原版有 5 個地方寫死索引：

```
M5-1 評估迴圈      s["messages"][0]["content"][1]["image"]
M5-3 洩漏檢查 ×2   m["messages"][0]["content"][1]["image"]
Lab 5-B guardrail ×2
```

修正 7 把圖片移到 index 0 之後，這些全部指到**文字**那個 dict。

而且不會噴 `KeyError`——`Dataset.from_list` 會把 `content` 裡兩個不同 schema 的
dict 合併、缺的 key 補成 `None`，所以文字 dict「也有」`image` 這個 key，值是 `None`。
它會**安靜地**回傳 `None`，然後：

- M5-1：`Image.open(None)` → `AttributeError: 'NoneType' object has no attribute 'read'`
- Lab 5-B：`tr = te = {None}`，`tr & te` 非空 → **assert 觸發，謊報「洩漏了 1 筆」**

第二個最陰險：guardrail 報警，但原因是 bug 不是洩漏，你會去追一個不存在的問題。

**修法**：在 M2-1 加兩個 helper，用 `type` 找、不看 index，並用 `.get()` 而非 `[]`：

```python
def get_image_path(sample):
    for part in sample["messages"][0]["content"]:
        if part.get("type") == "image" and part.get("image"):
            return part["image"]
    raise ValueError(...)

def get_reference(sample):
    for part in sample["messages"][1]["content"]:
        if part.get("type") == "text" and part.get("text"):
            return part["text"]
    raise ValueError(...)
```

5 處全部改用 helper。之後再調整 `content` 順序，不用動任何一處。

---

## 9 —— guardrail 只檢查了三分之一

原版 Lab 5-B 切出 train / valid / test 三組，但只檢查一組配對：

```python
assert not (tr & te), f"洩漏了 {len(tr & te)} 筆！"
```

`valid` vs `test`、`train` vs `valid` 都沒查。valid 漏進 test 一樣是洩漏，
只是更難發現。

markdown 說「你們以後每一個 ML 專案都應該有這一行」——那這一行就該是完整的。

**修法**：

- 三組**兩兩**都檢查
- 錯誤訊息印出**是哪幾張圖**重疊，不只印數量
- 多一道「三組不重複圖片加總 = 原始筆數」的檢查，抓的是另一種洩漏：
  同一張圖出現在多列、被 `set` 摺疊了。原本的 `tr & te` 抓不到這種

同時在註解裡記下沒做的事：這是純隨機切分，沒有依 `df["label"]` 分層。
250 筆切出 25 筆測試集，某類別在測試集掛零很可能發生，BLEU 會跟著抽籤結果跳。

---

## 10 —— M2-3 依賴上一格的變數

原版 M2-3 用了 `messages`，但那是 M2-2 定義的。跳著跑就 `NameError`。

**修法**：M2-3 自己定義一份。

（同一類問題還有一個更常遇到的：重啟工作階段後直接跑 M2-1 會噴
`NameError: name 'df' is not defined`——`os` / `BASE` / `df` 都在「課前」那格。
這個靠修正 1 的執行順序說明處理。）

---

## 11 —— 可用性

不改行為，只是讓出錯時看得見：

- **M0 安裝格**：跑完自我驗收 5 個關鍵套件的版本，逐項印 `OK` / `NG`，
  最後印出「去重啟」或「先處理 NG 項目」
- **M0 驗證格**（重啟後跑）：印全部套件版本 + GPU 型號 / VRAM / 架構 /
  `is_bf16_supported()`。用 `importlib.metadata` 讀磁碟上的版本，
  **不 import 套件本身**——unsloth 要求自己是第一個被 import 的 HF 套件
- **M1 載入後**：印已用 / 總 VRAM
- **M5-1 評估迴圈**：加 tqdm。25 筆每筆兩三秒，原版中間完全沒有輸出，
  很容易誤以為當掉
- **M5-1 開頭**：印出 `content` 的實際順序，方便確認修正 7 有沒有生效

---

## 沒有動的地方

- **三個教學 bug**（M5-2 / M5-3 / M5-4 要用）
- **M4 的訓練參數**：`batch=2`、`grad_accum=4`、`max_steps=30`、`lr=2e-4`
- **M4 的 `SFTTrainer(tokenizer=...)`**：這是 unsloth 官方 vision notebook 的寫法，
  在 trl 0.22.2 下正確。若改成「全部裝最新」，這行會變成
  `TypeError: got an unexpected keyword argument 'tokenizer'`，要改成
  `processing_class = tokenizer.tokenizer`——這是選擇釘版本而非追最新的另一個理由
- **M3 的清洗邏輯**：`clean_caption` 會把 `wide-angle` 變成 `wideangle`，
  那是 M3-3 要討論的「清洗的代價」，不是要修的東西
- **M6 的存檔與 Gradio**
