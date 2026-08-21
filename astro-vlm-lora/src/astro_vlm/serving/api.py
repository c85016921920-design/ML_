"""FastAPI 推論服務。

啟動：
    make serve                       # uvicorn astro_vlm.serving.api:app --port 8000
    curl -F "file=@earth.jpg" localhost:8000/caption

模型採 lazy loading —— import 這個模組不會載 7 GB 權重，
所以 CI 可以 import 它做 smoke import 檢查而不需要 GPU。
"""

from __future__ import annotations

import io
import time
from typing import Any

from astro_vlm.config import load_config
from astro_vlm.models.infer import GenerationSettings, generate_caption

_STATE: dict[str, Any] = {"model": None, "processor": None, "cfg": None, "settings": None}


def _ensure_loaded() -> tuple[Any, Any, Any, GenerationSettings]:
    if _STATE["model"] is None:
        from astro_vlm.models.load import load_adapter

        cfg = load_config()
        adapter_dir = cfg.resolve("paths.models_dir") / "lora_adapter"
        if not adapter_dir.exists():
            raise RuntimeError(f"找不到 adapter：{adapter_dir}。先跑 `make train`。")
        model, processor = load_adapter(cfg, adapter_dir)
        _STATE.update(
            model=model,
            processor=processor,
            cfg=cfg,
            settings=GenerationSettings.from_config(cfg),
        )
    return _STATE["model"], _STATE["processor"], _STATE["cfg"], _STATE["settings"]


def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from PIL import Image

    app = FastAPI(
        title="AstroVision",
        description="Llama-3.2-11B-Vision + QLoRA，天文影像描述",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict:
        """給 readiness probe 用。不會觸發模型載入。"""
        return {"status": "ok", "model_loaded": _STATE["model"] is not None}

    @app.post("/caption")
    async def caption(
        file: UploadFile = File(..., description="天文影像"),
        prompt: str | None = Form(None, description="留空則用預設 instruction"),
        max_new_tokens: int | None = Form(None),
        temperature: float | None = Form(None),
    ) -> dict:
        try:
            model, processor, cfg, settings = _ensure_loaded()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="空檔案")
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"不是有效的影像：{exc}") from exc

        overrides: dict[str, Any] = {}
        if max_new_tokens:
            overrides["max_new_tokens"] = int(max_new_tokens)
        if temperature is not None:
            # do_sample 明寫，不依賴預設值。temperature=0 就是 greedy。
            overrides["do_sample"] = temperature > 0
            if temperature > 0:
                overrides["temperature"] = float(temperature)

        started = time.perf_counter()
        text = generate_caption(
            model,
            processor,
            image,
            prompt or cfg.dot("inference.instruction"),
            settings,
            **overrides,
        )
        return {
            "caption": text,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "greedy": not overrides.get("do_sample", settings.do_sample),
        }

    return app


app = create_app()
