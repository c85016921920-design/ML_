.DEFAULT_GOAL := help
SHELL := /bin/bash

UV      ?= uv
PY      ?= $(UV) run python
CONFIG  ?= configs/config.yaml

.PHONY: help setup data features train eval serve smoke lint fmt test ci clean

help:  ## 顯示這份說明
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

# ── 環境 ────────────────────────────────────────────────────────────────
setup:  ## 建立環境（CPU 核心依賴 + dev 工具）
	$(UV) sync --extra dev
	@echo ""
	@echo "  核心依賴已安裝。要在 GPU 上訓練另外跑："
	@echo "    uv sync --extra dev --extra train --extra serve"

setup-gpu:  ## 建立含 GPU 訓練套件的環境（需要 CUDA）
	$(UV) sync --extra dev --extra train --extra serve
	# unsloth 要 --no-deps，原因見 requirements-gpu.txt 開頭
	$(UV) pip install --no-deps -r requirements-gpu.txt

# ── 資料 ────────────────────────────────────────────────────────────────
data:  ## 從 Hugging Face 下載並重建資料集到 data/
	$(PY) scripts/download.py --config $(CONFIG)

features:  ## 驗證資料、產生對話格式與 train/valid/test 切分
	$(PY) -m astro_vlm.data.validate --config $(CONFIG)
	$(PY) -m astro_vlm.data.split --config $(CONFIG)

# ── 訓練與評估 ──────────────────────────────────────────────────────────
train:  ## QLoRA 微調（需要 GPU，約 13 分鐘 on T4）
	$(PY) -m astro_vlm.models.train --config $(CONFIG)

eval:  ## 在 held-out test set 上評估並寫入 reports/
	$(PY) -m astro_vlm.models.evaluate --config $(CONFIG)

serve:  ## 啟動 FastAPI 推論服務（需要 GPU 與已訓練的 adapter）
	$(UV) run uvicorn astro_vlm.serving.api:app --host 0.0.0.0 --port 8000

demo:  ## 啟動 Gradio demo（與 HF Space 同一份程式碼）
	$(PY) -m astro_vlm.serving.app

# ── 硬性規定 3：CI 必須綠燈 ─────────────────────────────────────────────
lint:  ## ruff 檢查
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

fmt:  ## ruff 自動修正 + 格式化
	$(UV) run ruff check --fix src tests scripts
	$(UV) run ruff format src tests scripts

test:  ## 跑 pytest（自動跳過需要 GPU 的測試）
	$(UV) run pytest

smoke:  ## 1% 抽樣的端到端 smoke training（CPU 可跑，CI 用這個）
	$(PY) -m astro_vlm.models.train --config $(CONFIG) --smoke

ci: lint test smoke  ## CI 跑的完整流程

clean:  ## 清掉快取與訓練產物（不會刪 data/）
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf outputs/ lora_model/
