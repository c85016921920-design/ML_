"""QLoRA fine-tuning of Llama-3.2-11B-Vision for astronomy image captioning on one T4."""

__version__ = "0.1.0"

# 這裡刻意不 import 任何子模組：models/ 需要 torch + unsloth，
# 但 data/ 與 features/ 在純 CPU 環境（含 CI）就要能用。
