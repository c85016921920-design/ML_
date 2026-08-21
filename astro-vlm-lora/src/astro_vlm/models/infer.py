"""推論邏輯的**唯一**來源。

守則四：評估路徑跟部署路徑，必須是同一段程式碼。

原專案的 `app.py` 有處理 prompt 回音，評估腳本卻忘了 —— 兩份 code 遲早
不一致，而不一致的那天，你會用錯誤的數字做決策。所以這裡只有一個
`generate_caption`，`models/evaluate.py`、`serving/api.py`、`serving/app.py`
全部呼叫它，沒有第二份實作。

tests/test_single_inference_path.py 會檢查沒有人偷偷寫第二份。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from astro_vlm.features.conversation import build_inference_messages


@dataclass(frozen=True)
class GenerationSettings:
    """從 configs/model/*.yaml 的 inference 區塊建出來。

    `do_sample` 一定要明寫。`temperature` / `top_p` / `min_p` 只有在
    `do_sample=True` 時才有作用 —— 沒傳 do_sample 就傳 temperature，
    參數會被默默忽略，而預設值來自模型自帶的 generation_config，
    同一行程式碼換個模型行為就變了。
    """

    max_new_tokens: int = 128
    do_sample: bool = False
    temperature: float = 0.0
    min_p: float = 0.0
    image_first: bool = True

    @classmethod
    def from_config(cls, cfg: Any) -> GenerationSettings:
        return cls(
            max_new_tokens=int(cfg.dot("inference.max_new_tokens", 128)),
            do_sample=bool(cfg.dot("inference.do_sample", False)),
            temperature=float(cfg.dot("inference.temperature", 0.0)),
            min_p=float(cfg.dot("inference.min_p", 0.0)),
            image_first=bool(cfg.dot("inference.image_first", True)),
        )

    def to_generate_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "use_cache": True,
        }
        # greedy 時不要傳 temperature / min_p，transformers 會警告
        # 「這些參數在 do_sample=False 下無效」。
        if self.do_sample:
            kwargs["temperature"] = max(self.temperature, 1e-5)
            if self.min_p > 0:
                kwargs["min_p"] = self.min_p
        return kwargs


def generate_caption(
    model: Any,
    processor: Any,
    image: Any,
    instruction: str,
    settings: GenerationSettings | None = None,
    **overrides: Any,
) -> str:
    """對一張 PIL 影像產生描述。評估與部署都走這一個函式。

    切掉 prompt 是靠 token 長度，不是靠 `split("assistant")[-1]`：
    後者在模型輸出裡剛好出現 "assistant" 時會把答案切斷。
    """
    settings = settings or GenerationSettings()
    messages = build_inference_messages(instruction, image_first=settings.image_first)
    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)

    inputs = processor(
        image,  # 第一個位置引數：圖片
        prompt_text,  # 第二個位置引數：文字（寫反不會噴錯，只會給你垃圾）
        add_special_tokens=False,  # template 已經加過開頭標記，再加會變兩份
        return_tensors="pt",
    ).to(model.device)

    kwargs = {**settings.to_generate_kwargs(), **overrides}
    output = model.generate(**inputs, **kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    return processor.decode(output[0][prompt_len:], skip_special_tokens=True).strip()


def generate_batch(
    model: Any,
    processor: Any,
    images: list[Any],
    instruction: str,
    settings: GenerationSettings | None = None,
    *,
    progress: bool = True,
) -> list[str]:
    """逐張生成。T4 上 batch>1 的 VLM 推論很容易 OOM，所以不做真批次。"""
    iterator: Any = images
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(images, desc="生成中")
    return [generate_caption(model, processor, img, instruction, settings) for img in iterator]
