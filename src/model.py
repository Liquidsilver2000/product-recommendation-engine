"""Item-item similarity, popularity baseline, MMR reranking, and product graph."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class ItemSimilarityModel:
    item_counts: pd.Series
    similarities: pd.DataFrame
    owned_by_user: dict[str, set[str]]
    graph: nx.Graph
    training_event_ids: frozenset[str]


def fit_item_similarity(events: pd.DataFrame, products: pd.DataFrame) -> ItemSimilarityModel:
    """Build cosine similarities only from the supplied earlier events."""
    product_ids = products["product_id"].tolist()
    item_counts = events.groupby("product_id")["user_id"].nunique().reindex(product_ids, fill_value=0)
    co_counts = pd.DataFrame(0.0, index=product_ids, columns=product_ids)
    owned_by_user = events.groupby("user_id")["product_id"].agg(set).to_dict()
    for owned in owned_by_user.values():
        ordered = sorted(owned)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                co_counts.loc[left, right] += 1
                co_counts.loc[right, left] += 1
    similarities = pd.DataFrame(0.0, index=product_ids, columns=product_ids)
    for left in product_ids:
        for right in product_ids:
            if left == right or item_counts[left] == 0 or item_counts[right] == 0:
                continue
            similarities.loc[left, right] = co_counts.loc[left, right] / np.sqrt(
                item_counts[left] * item_counts[right]
            )

    graph = nx.Graph()
    graph.add_nodes_from(product_ids)
    for product_id in product_ids:
        neighbors = similarities.loc[product_id].nlargest(2)
        for neighbor, weight in neighbors.items():
            if weight > 0:
                graph.add_edge(product_id, neighbor, weight=float(weight))
    return ItemSimilarityModel(
        item_counts=item_counts,
        similarities=similarities,
        owned_by_user=owned_by_user,
        graph=graph,
        training_event_ids=frozenset(events["event_id"]),
    )


def popularity_scores(model: ItemSimilarityModel) -> pd.Series:
    scores = np.log1p(model.item_counts.astype(float))
    maximum = float(scores.max())
    return scores / maximum if maximum > 0 else scores


def _relevance(
    user_id: str,
    candidate_id: str,
    model: ItemSimilarityModel,
    popularity: pd.Series,
    popularity_only: bool,
) -> tuple[float, str, str | None]:
    owned = model.owned_by_user.get(user_id, set())
    if popularity_only or not owned:
        return float(popularity[candidate_id]), "Popular in training history", None
    nearest = max(
        owned,
        key=lambda owned_id: (model.similarities.loc[candidate_id, owned_id], owned_id),
    )
    strength = float(model.similarities.loc[candidate_id, nearest])
    if strength <= 0:
        return 0.05 * float(popularity[candidate_id]), "Popular fallback · no direct item link", None
    relevance = strength + 0.05 * float(popularity[candidate_id])
    return relevance, f"Similar to {nearest} · cosine {strength:.2f}", nearest


def recommend(
    user_id: str,
    model: ItemSimilarityModel,
    products: pd.DataFrame,
    k: int = 5,
    diversity_weight: float = 0.35,
    popularity_only: bool = False,
) -> pd.DataFrame:
    """Rank unowned products with deterministic relevance and category MMR."""
    if not 0 <= diversity_weight <= 1:
        raise ValueError("diversity_weight must be between 0 and 1")
    if k < 0:
        raise ValueError("k must be nonnegative")
    product_table = products.set_index("product_id")
    owned = model.owned_by_user.get(user_id, set())
    candidates = [product_id for product_id in product_table.index if product_id not in owned]
    popularity = popularity_scores(model)
    categories = product_table["category"].to_dict()
    similarity_values = model.similarities.to_dict()
    rows = []
    for candidate_id in candidates:
        relevance, reason, nearest = _relevance(user_id, candidate_id, model, popularity, popularity_only)
        rows.append(
            {
                "user_id": user_id,
                "product_id": candidate_id,
                "relevance_score": relevance,
                "reason": reason,
                "nearest_owned_id": nearest,
            }
        )
    remaining = pd.DataFrame(rows)
    selected: list[dict] = []
    while len(selected) < k and not remaining.empty:
        best = None
        for row in remaining.to_dict("records"):
            if selected:
                category_penalty = max(
                    1.0
                    if categories[row["product_id"]] == categories[other["product_id"]]
                    else 0.15 * similarity_values[row["product_id"]][other["product_id"]]
                    for other in selected
                )
            else:
                category_penalty = 0.0
            mmr = (1 - diversity_weight) * row["relevance_score"] - diversity_weight * category_penalty
            key = (round(mmr, 12), round(row["relevance_score"], 12))
            if best is None or key > best[0]:
                best = (key, row, mmr, category_penalty)
        assert best is not None
        _, chosen, mmr, penalty = best
        selected_categories = {categories[item["product_id"]] for item in selected}
        category = categories[chosen["product_id"]]
        reason = chosen["reason"]
        if diversity_weight > 0 and category not in selected_categories and selected:
            reason = f"{reason} · adds {category} diversity"
        selected.append(
            {**chosen, "mmr_score": float(mmr), "diversity_penalty": float(penalty), "reason": reason}
        )
        remaining = remaining.loc[remaining["product_id"] != chosen["product_id"]]

    output = pd.DataFrame(selected)
    if output.empty:
        return pd.DataFrame(
            columns=[
                "user_id",
                "rank",
                "product_id",
                "product_name",
                "category",
                "price_usd",
                "relevance_score",
                "mmr_score",
                "diversity_penalty",
                "reason",
                "nearest_owned_id",
            ]
        )
    output.insert(1, "rank", range(1, len(output) + 1))
    output["product_name"] = output["product_id"].map(product_table["product_name"])
    output["category"] = output["product_id"].map(product_table["category"])
    output["price_usd"] = output["product_id"].map(product_table["price_usd"])
    return output[
        [
            "user_id",
            "rank",
            "product_id",
            "product_name",
            "category",
            "price_usd",
            "relevance_score",
            "mmr_score",
            "diversity_penalty",
            "reason",
            "nearest_owned_id",
        ]
    ]


def compare_recommendations(relevance: pd.DataFrame, diversity: pd.DataFrame, user_id: str) -> pd.DataFrame:
    """Align relevance and diversity lists with deterministic added/removed flags."""
    left = relevance[["product_id", "rank", "relevance_score", "reason"]].rename(
        columns={"rank": "rank_relevance", "reason": "reason_relevance"}
    )
    right = diversity[["product_id", "rank", "relevance_score", "mmr_score", "reason"]].rename(
        columns={
            "rank": "rank_diversity",
            "relevance_score": "relevance_score_diversity",
            "reason": "reason_diversity",
        }
    )
    merged = left.merge(right, on="product_id", how="outer")
    merged["relevance_score"] = merged["relevance_score"].fillna(merged["relevance_score_diversity"])
    merged = merged.drop(columns="relevance_score_diversity")
    product_details = (
        pd.concat([relevance, diversity], ignore_index=True)
        .drop_duplicates("product_id")
        .set_index("product_id")
    )
    for column in ("product_name", "category", "price_usd"):
        merged[column] = merged["product_id"].map(product_details[column])
    merged["in_relevance"] = merged["rank_relevance"].notna()
    merged["in_diversity"] = merged["rank_diversity"].notna()
    merged["reason"] = merged["reason_diversity"].fillna(merged["reason_relevance"])
    merged["user_id"] = user_id
    return merged.sort_values(
        ["in_diversity", "rank_diversity", "rank_relevance", "product_id"],
        ascending=[False, True, True, True],
        na_position="last",
        ignore_index=True,
    )
