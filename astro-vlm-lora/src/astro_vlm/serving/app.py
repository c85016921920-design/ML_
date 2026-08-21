"""Gradio demo。這一份就是要部署到 Hugging Face Spaces 的程式碼。

本機：
    make demo

部署到 HF Spaces：見 README「部署」一節。Space 直接 import 這個模組，
不會出現第二份推論邏輯 —— 這是守則四的具體長相。
"""

from __future__ import annotations

from typing import Any

from astro_vlm.config import load_config
from astro_vlm.models.infer import GenerationSettings, generate_caption

_STATE: dict[str, Any] = {}


def _ensure_loaded():
    if "model" not in _STATE:
        from astro_vlm.models.load import load_adapter

        cfg = load_config()
        adapter_dir = cfg.resolve("paths.models_dir") / "lora_adapter"
        model, processor = load_adapter(cfg, adapter_dir)
        _STATE.update(
            model=model,
            processor=processor,
            cfg=cfg,
            settings=GenerationSettings.from_config(cfg),
        )
    return _STATE["model"], _STATE["processor"], _STATE["cfg"], _STATE["settings"]


def analyze(image, prompt: str, temperature: float, max_tokens: int) -> str:
    if image is None:
        return "請先上傳一張圖片"
    model, processor, cfg, settings = _ensure_loaded()
    return generate_caption(
        model,
        processor,
        image.convert("RGB"),
        prompt.strip() or cfg.dot("inference.instruction"),
        settings,
        max_new_tokens=int(max_tokens),
        # 明寫 do_sample，不依賴模型自帶的 generation_config
        do_sample=temperature > 0,
        **({"temperature": float(temperature)} if temperature > 0 else {}),
    )


def build_interface():
    import gradio as gr

    cfg = load_config()
    return gr.Interface(
        fn=analyze,
        inputs=[
            gr.Image(type="pil", label="天文影像"),
            gr.Textbox(label="Prompt（留空用預設）", placeholder=cfg.dot("inference.instruction")),
            gr.Slider(0.0, 1.5, value=0.0, step=0.1, label="Temperature（0 = greedy）"),
            gr.Slider(32, 256, value=128, step=32, label="最多產生幾個 token"),
        ],
        outputs=gr.Textbox(label="模型輸出", lines=6),
        title="AstroVision — Llama-3.2-11B-Vision + QLoRA",
        description=(
            "在一張 T4 上微調的天文影像描述模型。"
            "**這是教學專案，不是天文判讀工具** —— 模型會很有自信地講錯，"
            "限制與不適用情境見 MODEL_CARD.md。"
        ),
        flagging_mode="never",
    )


def main() -> None:
    build_interface().launch(share=True, debug=False)


if __name__ == "__main__":
    main()
