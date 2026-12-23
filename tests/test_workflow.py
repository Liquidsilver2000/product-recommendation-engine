"""Reset, comparison filters, and reproducible export checks."""

from __future__ import annotations

import io
import json

import pandas as pd

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def comparison_frame():
    return pd.DataFrame(
        {
            "user_id": ["U1"] * 3,
            "product_id": ["P1", "P2", "P3"],
            "product_name": ["One", "Two", "Three"],
            "category": ["A", "B", "B"],
            "price_usd": [10.0, 20.0, 30.0],
            "rank_relevance": [1.0, 2.0, float("nan")],
            "rank_diversity": [2.0, float("nan"), 1.0],
            "in_relevance": [True, True, False],
            "in_diversity": [True, False, True],
            "relevance_score": [0.8, 0.7, 0.6],
            "mmr_score": [0.5, 0.4, 0.3],
            "reason": ["shared", "removed", "added"],
        }
    )


def test_reset_restores_fresh_defaults():
    first = reset_settings()
    first["diversity_weight"] = 1.0
    second = reset_settings()
    assert second == DEFAULT_SETTINGS
    assert second["seed"] == 42
    assert second["n_users"] == 1_500
    assert second["diversity_weight"] == 0.35


def test_comparison_states_changed_settings():
    current = {**reset_settings(), "diversity_weight": 0.75, "n_users": 2_500}
    changes = settings_changes(current)
    assert any("35% → 75%" in change for change in changes)
    assert any("1,500 users → 2,500 users" in change for change in changes)
    assert settings_changes(reset_settings()) == []


def test_filters_identify_added_removed_and_shared():
    frame = comparison_frame()
    assert filter_results(frame, "Added by diversity")["product_id"].tolist() == ["P3"]
    assert filter_results(frame, "Removed by diversity")["product_id"].tolist() == ["P2"]
    assert filter_results(frame, "Shared by both")["product_id"].tolist() == ["P1"]
    assert len(filter_results(frame, "All current suggestions")) == 2


def test_csv_export_round_trip_has_exact_filtered_rows():
    frame = comparison_frame()
    filtered = filter_results(frame, "All current suggestions")
    restored = pd.read_csv(io.BytesIO(results_to_csv(filtered)))
    assert len(restored) == len(filtered)
    assert restored["product_id"].tolist() == filtered["product_id"].tolist()
    assert restored["in_diversity"].all()


def test_empty_export_keeps_header():
    empty = comparison_frame().iloc[0:0]
    restored = pd.read_csv(io.BytesIO(results_to_csv(empty)))
    assert restored.empty
    assert "product_id" in restored.columns


def test_json_export_contains_holdout_and_exclusion_controls():
    payload = json.loads(settings_to_json(reset_settings()))
    assert payload["settings"]["seed"] == 42
    assert payload["settings"]["n_users"] == 1_500
    assert "first-time acquisitions" in payload["holdout"]
    assert "training events only" in payload["similarity"]
    assert "owned items" in payload["exclusions"]
