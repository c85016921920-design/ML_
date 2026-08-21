from __future__ import annotations

import pandas as pd
import pytest

from astro_vlm.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """50 筆合成資料，五個類別各 10 筆 —— 足夠讓分層切分成立。"""
    templates = [
        ("Earth", "A satellite image of Earth showing the curvature over the Atlantic Ocean"),
        ("Mars", "A detailed orbital view of Mars highlighting dark dune fields"),
        ("Hubble", "An image showing the Hubble telescope glinting in sunlight"),
        ("Milky Way", "A wide-angle photograph of the Milky Way core above a desert"),
        ("Mars Rover", "The Curiosity rover laboratory traversing red Martian soil"),
    ]
    rows = []
    for i in range(50):
        label, caption = templates[i % len(templates)]
        rows.append(
            {
                "image_id": f"{i + 1:03d}",
                "text": f"{caption}, frame {i + 1}.",
                "image": f"images/{i + 1:03d}.jpg",
                "label": label,
            }
        )
    return pd.DataFrame(rows)
