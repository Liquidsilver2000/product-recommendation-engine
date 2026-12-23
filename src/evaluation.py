"""Recall, catalog coverage, and exposure-segment evaluation."""

from __future__ import annotations

import pandas as pd

from src.model import ItemSimilarityModel, recommend


def evaluate_recommendations(
    model: ItemSimilarityModel,
    products: pd.DataFrame,
    holdout: pd.DataFrame,
    k: int = 5,
    diversity_weight: float = 0.35,
    popularity_only: bool = False,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Evaluate first-time acquisitions with owned items excluded everywhere."""
    details = []
    recommended_products: set[str] = set()
    for target in holdout.itertuples(index=False):
        suggestions = recommend(
            target.user_id,
            model,
            products,
            k=k,
            diversity_weight=diversity_weight,
            popularity_only=popularity_only,
        )
        ids = suggestions["product_id"].tolist()
        recommended_products.update(ids)
        details.append(
            {
                "user_id": target.user_id,
                "target_product": target.product_id,
                "hit": target.product_id in ids,
                "recommended_ids": ids,
                "category_count": suggestions["category"].nunique(),
            }
        )
    detail_frame = pd.DataFrame(details)
    targets = len(holdout)
    hits = int(detail_frame["hit"].sum()) if not detail_frame.empty else 0
    metrics = {
        "targets": targets,
        "hits": hits,
        "recall_at_k": hits / targets if targets else 0.0,
        "catalog_coverage": len(recommended_products) / len(products),
        "unique_products": len(recommended_products),
        "average_categories": float(detail_frame["category_count"].mean()) if not detail_frame.empty else 0.0,
        "k": k,
    }
    return metrics, detail_frame


def evaluation_summary(
    model: ItemSimilarityModel,
    products: pd.DataFrame,
    holdout: pd.DataFrame,
    diversity_weight: float = 0.35,
    k: int = 5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compare popularity and item similarity under identical holdout rules."""
    rows = []
    details = {}
    for name, weight, baseline in (
        ("Popularity baseline", 0.0, True),
        ("Item similarity · relevance-only", 0.0, False),
        ("Item similarity · diversity-aware", diversity_weight, False),
    ):
        metrics, detail = evaluate_recommendations(
            model,
            products,
            holdout,
            k=k,
            diversity_weight=weight,
            popularity_only=baseline,
        )
        rows.append({"method": name, "diversity_weight": weight, **metrics})
        details[name] = detail
    return pd.DataFrame(rows), details


def exposure_breakdown(
    model: ItemSimilarityModel,
    details: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Expose weak performance on products with fewer training interactions."""
    median_count = float(model.item_counts.median())
    exposure = model.item_counts.le(median_count)
    rows = []
    for method, frame in details.items():
        for label, mask in (
            ("Lower-exposure targets", exposure),
            ("Higher-exposure targets", ~exposure),
        ):
            subset = frame.loc[frame["target_product"].map(mask).fillna(False)]
            rows.append(
                {
                    "method": method,
                    "segment": label,
                    "targets": len(subset),
                    "recall_at_k": float(subset["hit"].mean()) if len(subset) else 0.0,
                }
            )
    return pd.DataFrame(rows)
