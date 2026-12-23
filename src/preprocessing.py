"""Per-user chronological holdout and event-quality checks."""

from __future__ import annotations

import pandas as pd


def last_event_holdout(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each eligible user's final first-time acquisition.

    Users with one event remain in training but are not evaluated. Users with
    no history are absent. No held-out event is used for similarity fitting.
    """
    ordered = events.sort_values(["user_id", "timestamp", "event_id"]).copy()
    counts = ordered.groupby("user_id")["event_id"].transform("size")
    is_last = ~ordered["user_id"].duplicated(keep="last")
    holdout = ordered.loc[is_last & (counts >= 2)].copy()
    train = ordered.drop(holdout.index).copy()
    previous_products = train.groupby("user_id")["product_id"].agg(set)
    for row in holdout.itertuples(index=False):
        if row.product_id in previous_products.get(row.user_id, set()):
            raise AssertionError("holdout must be a first-time acquisition")
        user_train = train.loc[train["user_id"] == row.user_id]
        if not user_train.empty and user_train["timestamp"].max() > row.timestamp:
            raise AssertionError("training event occurs after holdout")
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def event_quality(events: pd.DataFrame, users: pd.DataFrame) -> dict[str, int]:
    """Report repeated interactions, missingness, and no-history users."""
    event_users = set(events["user_id"])
    no_history = sorted(set(users["user_id"]) - event_users)
    return {
        "events": len(events),
        "users": len(users),
        "event_users": len(event_users),
        "no_history_users": len(no_history),
        "repeat_events": int(events["is_repeat"].sum()),
        "missing_values": int(events.isna().sum().sum()),
        "duplicate_event_ids": int(events["event_id"].duplicated().sum()),
    }
