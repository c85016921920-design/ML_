"""實驗追蹤（硬性規定 4）。

包一層薄的 MLflow：追蹤壞掉不該讓訓練壞掉，所以所有呼叫都不會 raise。
記錄的內容固定包含 config 快照、git commit、套件版本 —— 這三樣是
「三個月後還原這次結果」的最低需求。
"""

from __future__ import annotations

import json
import platform
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def env_versions() -> dict[str, str]:
    """記下實際跑起來的版本 —— 版本錯配是這個專案最常見的失敗來源。"""
    import importlib.metadata as md

    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in (
        "torch",
        "transformers",
        "unsloth",
        "unsloth_zoo",
        "trl",
        "peft",
        "bitsandbytes",
        "datasets",
        "huggingface_hub",
    ):
        try:
            versions[pkg] = md.version(pkg)
        except Exception:
            versions[pkg] = "-"
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            versions["gpu"] = f"{p.name} ({p.total_memory / 1024**3:.2f} GB, sm_{p.major}{p.minor})"
            versions["bf16_supported"] = str(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return versions


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[key] = v
        else:
            out[key] = json.dumps(v, ensure_ascii=False)[:480]
    return out


class Run:
    """MLflow run 的薄包裝。MLflow 不可用時全部退化成 no-op。"""

    def __init__(self, active: bool):
        self.active = active

    def params(self, data: dict) -> None:
        if not self.active:
            return
        try:
            import mlflow

            for key, value in _flatten(data).items():
                mlflow.log_param(key[:250], str(value)[:500])
        except Exception as exc:  # pragma: no cover
            print(f"[tracking] log_param 失敗（不影響訓練）：{exc}")

    def metric(self, key: str, value: float, step: int | None = None) -> None:
        if not self.active:
            return
        try:
            import mlflow

            mlflow.log_metric(key, float(value), step=step)
        except Exception as exc:  # pragma: no cover
            print(f"[tracking] log_metric 失敗：{exc}")

    def metrics(self, data: dict[str, float], step: int | None = None) -> None:
        for key, value in data.items():
            self.metric(key, value, step)

    def artifact(self, path: str | Path) -> None:
        if not self.active:
            return
        try:
            import mlflow

            mlflow.log_artifact(str(path))
        except Exception as exc:  # pragma: no cover
            print(f"[tracking] log_artifact 失敗：{exc}")


@contextmanager
def start_run(cfg: Any, run_name: str, extra_tags: dict | None = None):
    """開一個 MLflow run，並自動記下 config、git commit、套件版本。"""
    active = False
    try:
        import mlflow

        mlflow.set_tracking_uri(cfg.dot("tracking.tracking_uri", "file:./mlruns"))
        mlflow.set_experiment(cfg.dot("tracking.experiment_name", "astro-vlm-lora"))
        mlflow.start_run(run_name=run_name)
        active = True
    except Exception as exc:
        print(f"[tracking] MLflow 無法啟動，這次不追蹤：{exc}")

    run = Run(active)
    run.params({"config": dict(cfg), "git_commit": git_commit(), "env": env_versions()})
    if extra_tags:
        run.params(extra_tags)

    try:
        yield run
    finally:
        if active:
            try:
                import mlflow

                mlflow.end_run()
            except Exception:  # pragma: no cover
                pass
