"""Settings, comparison filters, and reproducible export helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_users": 1_500,
    "diversity_weight": 0.35,
    "workflow": "1 · Inputs",
    "result_filter": "All current suggestions",
    "selected_user": "U00001",
    "selected_product": None,
}


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {"seed": "random seed", "n_users": "user count", "diversity_weight": "diversity weight"}
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "diversity_weight":
                before = f"{before:.0%}"
                after = f"{after:.0%}"
            elif key == "n_users":
                before = f"{before:,} users"
                after = f"{after:,} users"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All current suggestions":
        return results.loc[results["in_diversity"]].copy()
    if filter_name == "Added by diversity":
        return results.loc[results["in_diversity"] & ~results["in_relevance"]].copy()
    if filter_name == "Removed by diversity":
        return results.loc[~results["in_diversity"] & results["in_relevance"]].copy()
    if filter_name == "Shared by both":
        return results.loc[results["in_diversity"] & results["in_relevance"]].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "user_id",
        "product_id",
        "product_name",
        "category",
        "price_usd",
        "rank_relevance",
        "rank_diversity",
        "in_relevance",
        "in_diversity",
        "relevance_score",
        "mmr_score",
        "reason",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Product Recommendation Engine",
        "data_kind": "fictional timestamped customer-product events",
        "settings": settings,
        "holdout": "last event per user with at least two events; first-time acquisitions",
        "similarity": "item-item cosine from training events only",
        "exclusions": "all previously owned items removed before ranking",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
