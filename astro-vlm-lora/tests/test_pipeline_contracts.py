"""專案層級的契約：設定、種子、單一推論路徑、collator masking、smoke。

這幾條不是在測某個函式，是在測「這個 repo 說到做到」。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from astro_vlm.config import REPO_ROOT, set_seed

SRC = REPO_ROOT / "src" / "astro_vlm"


# ── 設定（禁止硬編碼超參數）────────────────────────────────────────────


def test_config_composes_all_includes(cfg):
    for key in ("seed", "paths", "data", "model", "inference", "train", "smoke", "tracking"):
        assert key in cfg, f"設定缺少 {key}"


def test_seed_is_single_sourced(cfg):
    assert cfg.dot("seed") == 3407


def test_no_hardcoded_hyperparams_in_src():
    """超參數只能來自 configs/。src 裡不該再出現 random_state=<literal>。"""
    offenders = []
    for path in SRC.rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"random_state\s*=\s*\d", line) or re.search(r"\bseed\s*=\s*\d{3,}", line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "超參數要放 configs/，不要寫死：\n" + "\n".join(offenders)


def test_set_seed_is_reproducible():
    import random

    set_seed(3407)
    a = [random.random() for _ in range(5)]
    set_seed(3407)
    assert [random.random() for _ in range(5)] == a


# ── 守則四：只能有一份推論邏輯 ─────────────────────────────────────────


def test_only_infer_module_calls_generate():
    """serving 與 evaluate 都必須呼叫 generate_caption，不准自己寫一份。

    原專案的 app.py 有處理 prompt 回音、評估腳本忘了，就是從這裡開始崩壞的。
    """
    allowed = {Path("src/astro_vlm/models/infer.py"), Path("src/astro_vlm/models/stub.py")}
    offenders = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(REPO_ROOT)
        if rel in allowed:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bmodel\.generate\s*\(", line):
                offenders.append(f"{rel}:{lineno}")
    assert not offenders, (
        "只有 models/infer.py 可以呼叫 model.generate，其餘一律走 generate_caption：\n"
        + "\n".join(offenders)
    )


def test_serving_imports_the_shared_path():
    for name in ("api.py", "app.py"):
        text = (SRC / "serving" / name).read_text(encoding="utf-8")
        assert "generate_caption" in text, f"serving/{name} 沒有用共用的推論函式"


def test_greedy_settings_omit_temperature():
    """do_sample=False 時不該傳 temperature，否則 transformers 會警告參數無效。"""
    from astro_vlm.models.infer import GenerationSettings

    kwargs = GenerationSettings(do_sample=False, temperature=1.0).to_generate_kwargs()
    assert kwargs["do_sample"] is False
    assert "temperature" not in kwargs

    kwargs = GenerationSettings(do_sample=True, temperature=0.7).to_generate_kwargs()
    assert kwargs["temperature"] == pytest.approx(0.7)


# ── collator masking（基準執行的已知問題 2）────────────────────────────


def test_collator_default_does_not_mask_prompt():
    """釘死觀察到的行為：預設不做 response-only masking。

    2026-08-20 的執行實測只有 4.4% 的 token 是 -100，而且 decode 出來的
    「會被學的內容」包含整段 user prompt —— 也就是模型連題目一起學。
    這條測試不是說那樣是對的，是確保這個事實不會被悄悄改掉又沒人發現。
    """
    from astro_vlm.features.conversation import convert_to_conversation
    from astro_vlm.models.stub import StubCollator, StubProcessor

    answer = "a caption here"
    convos = [
        convert_to_conversation(
            {"image": "a.jpg", "text": answer},
            "Describe accurately what you see in this astronomical image.",
        )
    ]
    processor = StubProcessor()
    loose = StubCollator(processor, train_on_responses_only=False)(convos)
    strict = StubCollator(processor, train_on_responses_only=True)(convos)

    n_answer = len(processor.encode(answer))
    n_total = len(strict.input_ids[0])

    # 預設：一個 token 都不遮，模型連 prompt 一起學
    assert loose.masked_ratio == 0.0
    assert -100 not in loose.labels[0]

    # 開啟後：遮掉的恰好是 prompt 那一段，答案原封不動
    assert strict.labels[0][:-n_answer] == [-100] * (n_total - n_answer)
    assert strict.labels[0][-n_answer:] == loose.labels[0][-n_answer:]


def test_project_default_enables_response_only(cfg):
    """專案的預設值要跟基準執行相反 —— 我們選擇修掉它。"""
    assert cfg.dot("train.train_on_responses_only") is True


# ── smoke（硬性規定 3）─────────────────────────────────────────────────


def test_smoke_runs_end_to_end(cfg, tmp_path, monkeypatch):
    """CI 每次 push 都會跑的那條路，這裡也跑一次，確保它沒斷。"""
    from astro_vlm.models.train import run_smoke

    monkeypatch.setitem(cfg, "paths", {**cfg["paths"], "models_dir": str(tmp_path / "models")})
    result = run_smoke(cfg)

    assert result["steps"] == cfg.dot("smoke.max_steps")
    assert result["final_loss"] > 0
    assert sum(result["splits"].values()) == result["n_sampled"]
    assert Path(result["adapter_dir"], "adapter_config.json").exists()


# ── 硬性規定 6：notebook 不放訓練邏輯 ──────────────────────────────────


def test_notebooks_contain_no_training_logic():
    """notebook 只能做 EDA。

    可重複執行的邏輯必須在 src/ 且可被測試 —— notebook 的執行順序不可靠、
    CI 驗不到、diff 也看不懂。這條規則用測試守，不是靠自律。
    """
    import json

    banned = [
        "SFTTrainer",
        "get_peft_model",
        "trainer.train",
        "model.generate",
        "FastVisionModel",
        "from_pretrained",
    ]
    offenders = []
    for nb_path in (REPO_ROOT / "notebooks").glob("*.ipynb"):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        offenders += [f"{nb_path.name}: {tok}" for tok in banned if tok in code]
    assert not offenders, "notebook 只能做 EDA，訓練邏輯請放進 src/：\n" + "\n".join(offenders)


def test_notebooks_import_from_src():
    """EDA 要重用 src 的函式，不准在 notebook 裡再抄一份清洗/切分邏輯。"""
    import json

    nb_path = REPO_ROOT / "notebooks" / "01_eda.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for expected in ("from astro_vlm.config import", "from astro_vlm.data.split import"):
        assert expected in code, f"01_eda.ipynb 應該 `{expected} ...` 而不是自己重寫"


def test_no_data_or_models_tracked_by_git():
    """硬性規定 1：資料與權重絕對不進 Git。"""
    import subprocess

    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    tracked = [line for line in out.stdout.splitlines() if line.strip()]
    bad = [
        f
        for f in tracked
        if f.startswith(("data/", "models/", "outputs/"))
        or f.endswith((".jpg", ".jpeg", ".safetensors", ".bin", ".pt", ".gguf"))
    ]
    assert not bad, "這些檔案不該進版控：\n" + "\n".join(bad)


def test_all_source_modules_are_tracked_by_git():
    """.gitignore 不可以把原始碼一起排除掉。

    第一次提交時 `.gitignore` 寫的是 `data/` 和 `models/`（沒有前置斜線），
    gitignore 的規則是「匹配任何層級的同名目錄」，於是
    src/astro_vlm/data/、src/astro_vlm/models/、configs/data/ 全部
    被靜靜排除，commit 少了 9 個檔案而且沒有任何警告。

    修法是錨定根目錄（/data/、/models/）。這條測試守住它不再發生。
    """
    import subprocess

    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    tracked = {line.strip() for line in out.stdout.splitlines() if line.strip()}

    required = [
        "src/astro_vlm/data/split.py",
        "src/astro_vlm/data/download.py",
        "src/astro_vlm/data/validate.py",
        "src/astro_vlm/models/train.py",
        "src/astro_vlm/models/evaluate.py",
        "src/astro_vlm/models/infer.py",
        "src/astro_vlm/models/load.py",
        "src/astro_vlm/models/stub.py",
        "configs/data/astronomy.yaml",
    ]
    missing = [f for f in required if f not in tracked]
    assert not missing, (
        "這些原始碼沒有進版控，多半是 .gitignore 的規則沒錨定根目錄：\n" + "\n".join(missing)
    )
