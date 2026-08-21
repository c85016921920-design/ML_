"""QLoRA 訓練。

兩條路徑：

`make train`  真的在 GPU 上訓練。需要 --extra train 的依賴與 CUDA。
`make smoke`  1% 抽樣 + CPU stub，用於 CI（硬性規定 3）。不需要 GPU、
              不需要真實資料，幾秒跑完，只驗證管線沒斷。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from astro_vlm import tracking
from astro_vlm.config import Config, add_config_arg, load_config, set_seed
from astro_vlm.data.split import (
    Splits,
    assert_no_leakage,
    build_dataframe,
    image_keys,
    load_splits,
    split_dataframe,
)
from astro_vlm.features.conversation import convert_to_conversation


def _conversations(df: pd.DataFrame, cfg: Config, base_dir: Path | str) -> list[dict]:
    instruction = cfg.dot("inference.instruction")
    image_first = bool(cfg.dot("inference.image_first", True))
    return [
        convert_to_conversation(row, instruction, base_dir, image_first=image_first)
        for _, row in df.iterrows()
    ]


def _get_splits(cfg: Config) -> tuple[Splits, int]:
    """優先讀 `make features` 寫好的 CSV；沒有就當場切一次。"""
    split_dir = cfg.resolve("paths.data_dir") / "splits"
    try:
        splits = load_splits(split_dir)
        total = sum(splits.sizes().values())
    except FileNotFoundError:
        df = build_dataframe(cfg)
        splits = split_dataframe(df, cfg)
        total = len(df)

    assert_no_leakage(
        {name: image_keys(frame) for name, frame in splits.as_dict().items()},
        total_rows=total,
    )
    return splits, total


# ══════════════════════════════════════════════════════════════════════
# smoke：CPU、1% 抽樣、合成資料
# ══════════════════════════════════════════════════════════════════════


def _synthetic_dataframe(n: int = 60) -> pd.DataFrame:
    """CI 沒有真實資料（硬性規定 1：資料不進 Git），所以合成一份。

    刻意做成每個類別都有數筆，讓分層切分這條路也被走到。
    """
    templates = [
        ("Earth", "A satellite image of Earth showing the curvature over the Atlantic Ocean"),
        ("Mars", "A detailed orbital view of Mars highlighting dark dune fields"),
        ("Hubble", "An image showing the Hubble telescope glinting in sunlight"),
        ("Milky Way", "A wide-angle photograph of the Milky Way core above a desert"),
        ("Mars Rover", "The Curiosity rover laboratory traversing red Martian soil"),
    ]
    rows = []
    for i in range(n):
        _, caption = templates[i % len(templates)]
        rows.append(
            {
                "image_id": f"{i + 1:03d}",
                "text": f"{caption}, frame {i + 1}.",
                "image": f"images/{i + 1:03d}.jpg",
            }
        )
    return pd.DataFrame(rows)


def run_smoke(cfg: Config) -> dict[str, Any]:
    """端到端 smoke。不碰 GPU、不碰網路。"""
    from astro_vlm.features.cleaning import clean_caption, detect_label
    from astro_vlm.models.stub import StubCollator, load_stub

    seed = set_seed(int(cfg.dot("seed", 3407)))
    smoke = cfg.dot("smoke", {})

    # 1. 資料：有真的就用真的，沒有就合成
    try:
        df = build_dataframe(cfg)
        source = "real"
    except FileNotFoundError:
        df = _synthetic_dataframe()
        mode = cfg.dot("data.cleaning", "aggressive")
        df["text_raw"] = df["text"]
        df["text"] = df["text"].map(lambda t: clean_caption(t, mode))
        df["label"] = df["text_raw"].map(
            lambda t: detect_label(
                t, cfg.dot("data.label_rules", []), cfg.dot("data.label_default", "Unknown")
            )
        )
        source = "synthetic"

    # 2. 抽 1%
    frac = float(smoke.get("sample_frac", 0.01))
    n = max(int(smoke.get("min_samples", 4)), int(len(df) * frac))
    n = min(n, len(df))
    sample = df.sample(n=max(n, 10), random_state=seed).reset_index(drop=True)

    # 3. 切分 + guardrail（真正想在 CI 守住的東西）
    splits = split_dataframe(sample, cfg)
    assert_no_leakage(
        {name: image_keys(frame) for name, frame in splits.as_dict().items()},
        total_rows=len(sample),
    )

    # 4. 對話格式 + collator
    model, processor = load_stub()
    collator = StubCollator(
        processor,
        train_on_responses_only=bool(cfg.dot("train.train_on_responses_only", False)),
    )
    convos = _conversations(splits.train, cfg, cfg.dot("paths.data_dir"))
    if not convos:
        raise RuntimeError("smoke 抽不到訓練樣本")

    # 5. 訓練迴圈骨架
    batch_size = int(smoke.get("per_device_train_batch_size", 1))
    max_steps = int(smoke.get("max_steps", 2))
    losses = []
    for step in range(max_steps):
        start = (step * batch_size) % len(convos)
        batch = collator(convos[start : start + batch_size] or convos[:batch_size])
        losses.append(model.step(batch))

    # 6. 落檔
    out_dir = cfg.resolve("paths.models_dir") / "smoke_adapter"
    model.save_pretrained(out_dir)

    result = {
        "data_source": source,
        "n_sampled": len(sample),
        "splits": splits.sizes(),
        "steps": max_steps,
        "losses": losses,
        "final_loss": losses[-1],
        "masked_ratio": round(batch.masked_ratio, 4),
        "train_on_responses_only": collator.train_on_responses_only,
        "adapter_dir": str(out_dir),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nsmoke 通過：資料 → 切分 → guardrail → 對話 → collator → 訓練迴圈 → 落檔")
    print("注意：smoke **不驗證模型品質**，只驗證管線沒斷。")
    return result


# ══════════════════════════════════════════════════════════════════════
# 真的訓練
# ══════════════════════════════════════════════════════════════════════


def run_train(cfg: Config) -> dict[str, Any]:
    import torch
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    from astro_vlm.models.load import attach_lora, load_base_model

    seed = set_seed(int(cfg.dot("seed", 3407)))
    splits, _total = _get_splits(cfg)  # guardrail 已在 _get_splits 內跑過
    base_dir = cfg.resolve("paths.data_dir")

    model, processor = load_base_model(cfg)
    model = attach_lora(model, cfg)
    FastVisionModel.for_training(model)

    tcfg = cfg.dot("train", {})
    start_reserved = torch.cuda.max_memory_reserved() / 1024**3

    collator = UnslothVisionDataCollator(
        model,
        processor,
        # 預設 False —— 不寫死就會連 prompt 一起學。見 reports/results.md 已知問題 2。
        train_on_responses_only=bool(tcfg.get("train_on_responses_only", True)),
    )

    sft_args: dict[str, Any] = dict(
        per_device_train_batch_size=int(tcfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(tcfg.get("gradient_accumulation_steps", 4)),
        warmup_steps=int(tcfg.get("warmup_steps", 5)),
        learning_rate=float(tcfg.get("learning_rate", 2e-4)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "linear"),
        optim=tcfg.get("optim", "adamw_8bit"),
        logging_steps=int(tcfg.get("logging_steps", 1)),
        seed=seed,
        output_dir=str(cfg.resolve("train.output_dir", "outputs")),
        report_to="none",  # MLflow 由 astro_vlm.tracking 統一處理
        remove_unused_columns=False,  # collator 要用圖片路徑，別刪欄位
        dataset_text_field="",  # 沒有純文字欄位，別找了
        dataset_kwargs={"skip_prepare_dataset": True},  # 別預先 tokenize
        max_length=int(tcfg.get("max_length", 2048)),
        eval_strategy=tcfg.get("eval_strategy", "steps"),
        eval_steps=int(tcfg.get("eval_steps", 10)),
        save_strategy=tcfg.get("save_strategy", "no"),
    )
    if tcfg.get("max_steps"):
        sft_args["max_steps"] = int(tcfg["max_steps"])
    else:
        sft_args["num_train_epochs"] = float(tcfg.get("num_train_epochs", 2))

    from datasets import Dataset

    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        data_collator=collator,
        train_dataset=Dataset.from_list(_conversations(splits.train, cfg, base_dir)),
        eval_dataset=Dataset.from_list(_conversations(splits.valid, cfg, base_dir)),
        args=SFTConfig(**sft_args),
    )

    with tracking.start_run(
        cfg, run_name="train", extra_tags={"n_train": len(splits.train)}
    ) as run:
        stats = trainer.train()
        peak = torch.cuda.max_memory_reserved() / 1024**3
        metrics = {
            "train_runtime_s": float(stats.metrics["train_runtime"]),
            "train_loss": float(stats.metrics.get("train_loss", float("nan"))),
            "peak_vram_gb": round(peak, 3),
            "vram_for_training_gb": round(peak - start_reserved, 3),
        }
        run.metrics(metrics)

        adapter_dir = cfg.resolve("paths.models_dir") / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        processor.save_pretrained(str(adapter_dir))
        run.params({"adapter_dir": str(adapter_dir)})

    print(json.dumps(metrics, indent=2))
    print(f"adapter → {adapter_dir}")
    return metrics


def main() -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--smoke", action="store_true", help="1%% 抽樣 + CPU stub（CI 用）")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.smoke:
        with tracking.start_run(cfg, run_name="smoke") as run:
            result = run_smoke(cfg)
            run.metrics({"final_loss": result["final_loss"], "n_sampled": result["n_sampled"]})
    else:
        run_train(cfg)


if __name__ == "__main__":
    main()
