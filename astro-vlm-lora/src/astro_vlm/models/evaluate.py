"""在 held-out test set 上評估。

兩件從基準執行學到的事，寫死在流程裡：

1. **一定要切掉 prompt 再算分。** `model.generate` 回傳輸入＋輸出的完整
   序列，整條 decode 會把題目算進 BLEU 的分子。基準執行 length_ratio
   從 2.235 掉到 1.125，BLEU 從 0.0394 變成 0.0808 —— 差了一倍。
   這裡不提供「不切」的選項，切掉是唯一正確的做法。

2. **BLEU 對 captioning 本來就不適合。** 一張圖有無限多種正確描述，
   兩句都對但用字不重疊，BLEU 照樣給零分。所以報告會同時輸出
   ROUGE 與長度統計，而且 MODEL_CARD.md 明講這個限制。
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from astro_vlm import tracking
from astro_vlm.config import Config, add_config_arg, load_config, set_seed


def compute_metrics(predictions: list[str], references: list[str]) -> dict[str, Any]:
    """BLEU + ROUGE + 長度統計。"""
    from evaluate import load

    bleu, rouge = load("bleu"), load("rouge")
    bleu_res = bleu.compute(predictions=predictions, references=[[r] for r in references])
    rouge_res = rouge.compute(predictions=predictions, references=references)

    pred_words = [len(p.split()) for p in predictions]
    ref_words = [len(r.split()) for r in references]
    return {
        "bleu": float(bleu_res["bleu"]),
        "length_ratio": float(bleu_res["length_ratio"]),
        "translation_length": int(bleu_res["translation_length"]),
        "reference_length": int(bleu_res["reference_length"]),
        "rouge1": float(rouge_res["rouge1"]),
        "rouge2": float(rouge_res["rouge2"]),
        "rougeL": float(rouge_res["rougeL"]),
        "n": len(predictions),
        "mean_pred_words": sum(pred_words) / len(pred_words) if pred_words else 0.0,
        "mean_ref_words": sum(ref_words) / len(ref_words) if ref_words else 0.0,
    }


def evaluate_split(cfg: Config, split_name: str = "test") -> dict[str, Any]:
    from PIL import Image

    from astro_vlm.data.split import load_splits
    from astro_vlm.models.infer import GenerationSettings, generate_batch
    from astro_vlm.models.load import load_adapter

    set_seed(int(cfg.dot("seed", 3407)))
    base_dir = cfg.resolve("paths.data_dir")
    splits = load_splits(base_dir / "splits")
    frame: pd.DataFrame = splits.as_dict()[split_name]

    adapter_dir = cfg.resolve("paths.models_dir") / "lora_adapter"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"找不到 {adapter_dir} —— 先跑 `make train`")

    model, processor = load_adapter(cfg, adapter_dir)
    settings = GenerationSettings.from_config(cfg)
    instruction = cfg.dot("inference.instruction")

    images = [Image.open(base_dir / rel).convert("RGB") for rel in frame["image"]]
    # generate_caption 內部就會切掉 prompt —— 評估與部署走同一段程式碼。
    predictions = generate_batch(model, processor, images, instruction, settings)
    references = [str(t).strip() for t in frame["text"]]

    metrics = compute_metrics(predictions, references)
    metrics["split"] = split_name

    reports = cfg.resolve("paths.reports_dir")
    reports.mkdir(parents=True, exist_ok=True)

    if cfg.dot("evaluate.save_predictions", True):
        pred_path = reports / f"predictions_{split_name}.csv"
        pd.DataFrame(
            {"image": frame["image"], "prediction": predictions, "reference": references}
        ).to_csv(pred_path, index=False, encoding="utf-8")
        print(f"逐筆輸出 → {pred_path}")

    metrics_path = reports / f"metrics_{split_name}.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with tracking.start_run(cfg, run_name=f"eval-{split_name}") as run:
        run.metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        run.artifact(metrics_path)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    args = parser.parse_args()
    evaluate_split(load_config(args.config), args.split)


if __name__ == "__main__":
    main()
