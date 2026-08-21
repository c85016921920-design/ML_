"""模型層：載入、訓練、推論、評估。

注意這個 __init__ 不 import 任何子模組 —— load/train 需要 torch + unsloth，
但 CI 與 CPU 環境要能 import astro_vlm.models.stub 跑 smoke test。
"""
