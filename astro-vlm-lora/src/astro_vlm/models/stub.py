"""CPU 上的極小替身，只給 smoke test 用。

硬性規定 3 說「CI 必須綠燈，含一次用 1% 抽樣資料的 smoke training」。
GitHub Actions 的免費 runner 沒有 GPU，也裝不下 11B 的權重，所以 smoke
不可能跑真的模型。

這個 stub 誠實地界定了它驗證什麼：

  驗證  設定載入 → 合成資料 → 清洗 → 標籤 → 切分 → guardrail →
        對話格式 → 批次組裝 → 訓練迴圈骨架 → adapter 落檔 → MLflow 記錄
  不驗證  模型品質、CUDA kernel、量化、真實的 loss 下降

換句話說：它會抓到「管線斷掉」，抓不到「模型變爛」。後者靠
reports/results.md 的實測基準與人工重跑。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class StubProcessor:
    """把對話攤平成字串，並用空白切詞當作 tokenize。"""

    image_token = "<|image|>"

    def apply_chat_template(
        self, messages: list[dict[str, Any]], add_generation_prompt: bool = False
    ) -> str:
        parts = ["<|begin_of_text|>"]
        for msg in messages:
            parts.append(f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n")
            for item in msg["content"]:
                if item.get("type") == "image":
                    parts.append(self.image_token)
                elif item.get("type") == "text" and item.get("text"):
                    parts.append(item["text"])
            parts.append("<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        return [abs(hash(tok)) % 32000 for tok in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


@dataclass
class StubBatch:
    input_ids: list[list[int]]
    labels: list[list[int]]
    n_images: int

    @property
    def seq_len(self) -> int:
        return max((len(x) for x in self.input_ids), default=0)

    @property
    def masked_ratio(self) -> float:
        total = sum(len(x) for x in self.labels)
        masked = sum(1 for row in self.labels for v in row if v == -100)
        return masked / total if total else 0.0


class StubCollator:
    """模擬 UnslothVisionDataCollator 的介面與 response-only masking。

    `train_on_responses_only` 預設 **False**，跟真的 collator 一致 ——
    2026-08-20 的基準執行就是因為這個預設值，只有 4.4% 的 token 被遮成
    -100，模型連 prompt 一起學。這個 stub 保留同樣的預設，
    tests/test_collator_masking.py 才守得住這件事。
    """

    def __init__(self, processor: StubProcessor, train_on_responses_only: bool = False):
        self.processor = processor
        self.train_on_responses_only = train_on_responses_only

    def __call__(self, examples: list[dict[str, Any]]) -> StubBatch:
        input_ids, labels, n_images = [], [], 0
        for ex in examples:
            msgs = ex["messages"]
            n_images += sum(
                1 for p in msgs[0]["content"] if p.get("type") == "image" and p.get("image")
            )
            prompt = self.processor.apply_chat_template(msgs[:1], add_generation_prompt=True)
            answer = "".join(
                p["text"] for p in msgs[1]["content"] if p.get("type") == "text" and p.get("text")
            )
            p_ids = self.processor.encode(prompt)
            a_ids = self.processor.encode(answer)
            input_ids.append(p_ids + a_ids)
            labels.append(
                ([-100] * len(p_ids) if self.train_on_responses_only else list(p_ids)) + a_ids
            )
        return StubBatch(input_ids=input_ids, labels=labels, n_images=n_images)


@dataclass
class StubModel:
    """假的 LoRA 模型。`step()` 產生單調下降的 loss，讓訓練迴圈有東西可記。"""

    n_params: int = 10_737_395_235
    n_trainable: int = 67_174_400
    history: list[float] = field(default_factory=list)

    @property
    def trainable_pct(self) -> float:
        return 100.0 * self.n_trainable / self.n_params

    def step(self, batch: StubBatch) -> float:
        base = 2.5 / (1 + 0.35 * len(self.history))
        loss = round(base + 0.001 * (batch.seq_len % 7), 4)
        self.history.append(loss)
        return loss

    def generate_caption(self, reference: str | None = None) -> str:
        return (reference or "a stub caption").lower()

    def save_pretrained(self, path: str | Path) -> Path:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_config.json").write_text(
            json.dumps(
                {
                    "stub": True,
                    "note": "smoke-test artifact, not a real adapter",
                    "trainable_params": self.n_trainable,
                    "total_params": self.n_params,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (out / "loss_history.json").write_text(json.dumps(self.history), encoding="utf-8")
        return out


def load_stub() -> tuple[StubModel, StubProcessor]:
    return StubModel(), StubProcessor()
