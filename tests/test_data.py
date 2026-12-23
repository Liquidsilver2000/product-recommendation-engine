"""Event reproducibility, schema, and chronological holdout checks."""

from __future__ import annotations

import pandas as pd

from data.generate_data import CATEGORIES, generate_events
from src.preprocessing import event_quality


def test_generation_is_reproducible():
    first = generate_events(seed=42, n_users=100)
    second = generate_events(seed=42, n_users=100)
    for left, right in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(left, right)


def test_product_catalog_has_six_categories_and_sixty_products(dataset):
    products = dataset[0]
    assert len(products) == 60
    assert products["product_id"].is_unique
    assert products["product_name"].is_unique
    assert set(products["category"]) == set(CATEGORIES)
    assert products.groupby("category").size().eq(10).all()


def test_event_schema_timestamps_and_repeats(dataset):
    products, users, events = dataset
    assert set(events["product_id"]).issubset(set(products["product_id"]))
    assert events["event_id"].is_unique
    assert not events.isna().any().any()
    assert events["is_repeat"].sum() > 0
    for _, group in events.groupby("user_id"):
        assert group["timestamp"].is_monotonic_increasing


def test_dedicated_new_user_has_no_history(dataset):
    products, users, events = dataset
    new_user = users.iloc[-1]["user_id"]
    assert new_user not in set(events["user_id"])
    quality = event_quality(events, users)
    assert quality["no_history_users"] == 1
    assert quality["missing_values"] == 0


def test_holdout_excludes_targets_and_preserves_earlier_events(split):
    train, holdout = split
    assert set(train["event_id"]).isdisjoint(set(holdout["event_id"]))
    for row in holdout.itertuples(index=False):
        earlier = train.loc[train["user_id"] == row.user_id]
        assert not earlier.empty
        assert earlier["timestamp"].max() <= row.timestamp
        assert row.product_id not in set(earlier["product_id"])


def test_one_event_users_stay_in_training_without_holdout(split, dataset):
    train, holdout = split
    events = dataset[2]
    one_event_users = set(events.groupby("user_id").size().loc[lambda counts: counts == 1].index)
    assert one_event_users
    assert one_event_users.isdisjoint(set(holdout["user_id"]))
    assert one_event_users.issubset(set(train["user_id"]))
