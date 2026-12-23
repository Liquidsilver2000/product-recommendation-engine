"""Similarity leakage, exclusions, ties, diversity, and evaluation checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import evaluate_recommendations
from src.model import compare_recommendations, fit_item_similarity, recommend


def test_similarity_uses_only_supplied_earlier_events(small_events, small_products):
    earlier = small_events.iloc[:6]
    model = fit_item_similarity(earlier, small_products)
    assert model.training_event_ids == frozenset(earlier["event_id"])
    assert np.isclose(model.similarities.loc["P1", "P2"], 2 / np.sqrt(6))
    assert np.isclose(model.similarities.loc["P1", "P3"], 1 / np.sqrt(3))
    assert "E6" not in model.training_event_ids


def test_owned_items_are_excluded_from_every_ranking(small_events, small_products):
    model = fit_item_similarity(small_events, small_products)
    for popularity_only in (False, True):
        suggestions = recommend("U1", model, small_products, k=5, popularity_only=popularity_only)
        assert not set(suggestions["product_id"]).intersection(model.owned_by_user["U1"])


def test_deterministic_ties_use_product_id(small_events, small_products):
    model = fit_item_similarity(small_events.iloc[0:0], small_products)
    model.owned_by_user["U1"] = {"P1"}
    first = recommend("U1", model, small_products, k=5, diversity_weight=0)
    second = recommend("U1", model, small_products, k=5, diversity_weight=0)
    assert first["product_id"].tolist() == ["P2", "P3", "P4", "P5", "P6"]
    assert first.equals(second)


def test_returns_fewer_than_five_when_catalog_is_mostly_owned(small_events, small_products):
    model = fit_item_similarity(small_events, small_products)
    model.owned_by_user["U1"] = {"P1", "P2", "P3", "P4", "P5"}
    suggestions = recommend("U1", model, small_products, k=5)
    assert suggestions["product_id"].tolist() == ["P6"]
    model.owned_by_user["U1"] = set(small_products["product_id"])
    assert recommend("U1", model, small_products, k=5).empty


def test_cold_start_uses_popularity_fallback(small_events, small_products):
    model = fit_item_similarity(small_events, small_products)
    suggestions = recommend("NEW-USER", model, small_products, k=5, diversity_weight=0)
    assert suggestions.iloc[0]["product_id"] == "P1"
    assert "Popular" in suggestions.iloc[0]["reason"]
    assert model.owned_by_user.get("NEW-USER", set()) == set()


def test_diversity_reranking_increases_category_spread(small_events, small_products):
    model = fit_item_similarity(small_events.iloc[0:0], small_products)
    model.owned_by_user["U1"] = {"P1"}
    relevance = recommend("U1", model, small_products, k=4, diversity_weight=0)
    diversity = recommend("U1", model, small_products, k=4, diversity_weight=0.35)
    assert relevance["category"].nunique() == 1
    assert diversity["category"].nunique() == 2
    assert not set(diversity["product_id"]).intersection({"P1"})


def test_recall_and_coverage_match_independent_calculation(small_events, small_products):
    model = fit_item_similarity(small_events, small_products)
    holdout = pd.DataFrame({"user_id": ["U1", "U2", "NEW"], "product_id": ["P4", "P5", "P6"]})
    metrics, details = evaluate_recommendations(model, small_products, holdout, k=2, diversity_weight=0)
    expected_hits = int(details["hit"].sum())
    recommended = {product for ids in details["recommended_ids"] for product in ids}
    assert metrics["recall_at_k"] == expected_hits / 3
    assert metrics["catalog_coverage"] == len(recommended) / 6
    assert metrics["targets"] == 3


def test_comparison_has_added_removed_flags_and_complete_details(small_events, small_products):
    model = fit_item_similarity(small_events, small_products)
    relevance = recommend("U1", model, small_products, k=3, diversity_weight=0)
    diversity = recommend("U1", model, small_products, k=3, diversity_weight=0.35)
    comparison = compare_recommendations(relevance, diversity, "U1")
    assert comparison["product_name"].notna().all()
    assert comparison["category"].notna().all()
    assert comparison["in_relevance"].sum() == len(relevance)
    assert comparison["in_diversity"].sum() == len(diversity)


def test_all_partitions_receive_finite_probabilistic_scores(model, dataset):
    suggestions = recommend("U00001", model, dataset[0], k=5)
    assert np.isfinite(suggestions[["relevance_score", "mmr_score"]].to_numpy()).all()
