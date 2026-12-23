"""Shared small fixtures for recommendation correctness checks."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import generate_events
from src.model import fit_item_similarity
from src.preprocessing import last_event_holdout


@pytest.fixture(scope="session")
def dataset():
    return generate_events(seed=42, n_users=100)


@pytest.fixture(scope="session")
def split(dataset):
    return last_event_holdout(dataset[2])


@pytest.fixture(scope="session")
def model(split, dataset):
    return fit_item_similarity(split[0], dataset[0])


@pytest.fixture
def small_products():
    return pd.DataFrame(
        {
            "product_id": [f"P{i}" for i in range(1, 7)],
            "product_name": [f"Product {i}" for i in range(1, 7)],
            "category": ["A", "A", "A", "A", "A", "B"],
            "price_usd": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "base_popularity": [1.0] * 6,
        }
    )


@pytest.fixture
def small_events():
    timestamps = pd.date_range("2025-01-01", periods=7, freq="D")
    return pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(7)],
            "user_id": ["U1", "U1", "U2", "U2", "U3", "U3", "U1"],
            "product_id": ["P1", "P2", "P1", "P2", "P1", "P3", "P3"],
            "timestamp": timestamps,
            "event_type": ["purchase"] * 7,
            "is_repeat": [False] * 7,
            "category": ["A", "A", "A", "A", "A", "A", "A"],
        }
    )
