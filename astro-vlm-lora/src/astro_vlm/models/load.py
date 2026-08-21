"""載入 4-bit 基礎模型並掛上 LoRA。需要 CUDA。

unsloth 必須是本 process 第一個被 import 的 HF 相關套件，所以這裡用
函式內 import —— 這個模組本身在沒有 GPU 的環境也 import 得起來。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from astro_vlm.config import Config


def vram_gb() -> tuple[float, float]:
    """(已配置, 總量)，單位 GB。沒有 CUDA 時回 (0, 0)。"""
    try:
        import torch
    except ImportError:
        return 0.0, 0.0
    if not torch.cuda.is_available():
        return 0.0, 0.0
    props = torch.cuda.get_device_properties(0)
    return (
        torch.cuda.memory_allocated() / 1024**3,
        props.total_memory / 1024**3,
    )


def load_base_model(cfg: Config, *, for_inference: bool = False) -> tuple[Any, Any]:
    """載入 4-bit 模型與 processor。

    回傳的第二個值習慣上叫 tokenizer，但它其實是 **AutoProcessor** ——
    後面要用 `processor(image, text, ...)` 這種兩個位置引數的呼叫法。
    """
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        cfg.dot("model.name"),
        load_in_4bit=bool(cfg.dot("model.load_in_4bit", True)),
        use_gradient_checkpointing=cfg.dot("model.gradient_checkpointing", "unsloth"),
        dtype=cfg.dot("model.dtype"),  # None = 讓 unsloth 自己選（T4 → float16）
    )

    used, total = vram_gb()
    print(f"權重載入後：{used:.2f} GB / {total:.2f} GB")

    if for_inference:
        FastVisionModel.for_inference(model)
    return model, processor


def attach_lora(model: Any, cfg: Config) -> Any:
    """掛上 LoRA adapter。"""
    from unsloth import FastVisionModel

    lora = cfg.dot("model.lora", {})
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=bool(lora.get("finetune_vision_layers", True)),
        finetune_language_layers=bool(lora.get("finetune_language_layers", True)),
        finetune_attention_modules=bool(lora.get("finetune_attention_modules", True)),
        finetune_mlp_modules=bool(lora.get("finetune_mlp_modules", True)),
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("lora_alpha", 16)),
        lora_dropout=float(lora.get("lora_dropout", 0.0)),
        bias=lora.get("bias", "none"),
        random_state=int(cfg.dot("seed", 3407)),
        use_rslora=bool(lora.get("use_rslora", False)),
        loftq_config=None,
    )
    return model


def load_adapter(cfg: Config, adapter_dir: str | Path) -> tuple[Any, Any]:
    """載入基礎模型 + 已訓練的 adapter，切成推論模式。給 serving 用。"""
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        str(adapter_dir),
        load_in_4bit=bool(cfg.dot("model.load_in_4bit", True)),
    )
    FastVisionModel.for_inference(model)
    return model, processor


def count_trainable(model: Any) -> tuple[int, int]:
    """(可訓練參數, 總參數)。

    注意 4-bit 量化下 `numel()` 算的是打包後的 uint8，總數會比真實參數量小，
    所以這個比例只能當相對指標，不要當成論文數字。真實數字看 unsloth
    啟動時印的 "Trainable parameters = 67,174,400 of 10,737,395,235"。
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
