"""部署層。FastAPI 與 Gradio 都只呼叫 astro_vlm.models.infer.generate_caption。

守則四：評估路徑跟部署路徑，必須是同一段程式碼。
這裡**不允許**出現第二份推論實作 —— tests/test_single_inference_path.py 會檢查。
"""
