"""Accessible product-network and recommendation comparison charts."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from src.model import ItemSimilarityModel

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"
CATEGORY_COLORS = {
    "Audio": "#42DCE8",
    "Home": "#FFAD66",
    "Outdoors": "#7EDB9A",
    "Fitness": "#B7A6FF",
    "Learning": "#F4D35E",
    "Games": "#F28BA8",
}
CATEGORY_SYMBOLS = {
    "Audio": "circle",
    "Home": "diamond",
    "Outdoors": "square",
    "Fitness": "x",
    "Learning": "triangle-up",
    "Games": "cross",
}


def style_figure(figure: go.Figure, height: int = 400) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 54, "r": 24, "t": 48, "b": 52},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=[CYAN, ORANGE, "#B7A6FF"],
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def product_network_figure(
    model: ItemSimilarityModel,
    products: pd.DataFrame,
    suggestions: pd.DataFrame,
    selected_product: str | None,
) -> go.Figure:
    """Show item similarity with category shapes and recommendation outlines."""
    positions = nx.spring_layout(model.graph, seed=42, k=0.58, iterations=80)
    figure = go.Figure()
    for left, right, data in model.graph.edges(data=True):
        figure.add_trace(
            go.Scatter(
                x=[positions[left][0], positions[right][0]],
                y=[positions[left][1], positions[right][1]],
                mode="lines",
                line={"color": "rgba(157,176,195,0.22)", "width": 0.6 + data["weight"] * 3},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    product_table = products.set_index("product_id")
    for category in products["category"].unique():
        ids = products.loc[products["category"] == category, "product_id"].tolist()
        figure.add_trace(
            go.Scatter(
                x=[positions[product_id][0] for product_id in ids],
                y=[positions[product_id][1] for product_id in ids],
                mode="markers",
                name=category,
                marker={
                    "size": 11,
                    "color": CATEGORY_COLORS[category],
                    "symbol": CATEGORY_SYMBOLS[category],
                    "opacity": 0.78,
                },
                customdata=[
                    [product_id, product_table.loc[product_id, "product_name"], model.item_counts[product_id]]
                    for product_id in ids
                ],
                hovertemplate=(
                    "%{customdata[0]} · %{customdata[1]}"
                    "<br>Category " + category + "<br>Training users %{customdata[2]:,}<extra></extra>"
                ),
            )
        )
    recommended = [product_id for product_id in suggestions["product_id"] if product_id in positions]
    if recommended:
        figure.add_trace(
            go.Scatter(
                x=[positions[product_id][0] for product_id in recommended],
                y=[positions[product_id][1] for product_id in recommended],
                mode="markers+text",
                name="Top five",
                marker={
                    "size": 23,
                    "symbol": "circle-open",
                    "color": TEXT,
                    "line": {"width": 2},
                },
                text=[product_id for product_id in recommended],
                textposition="top center",
                textfont={"color": TEXT, "size": 10},
                hoverinfo="skip",
            )
        )
    if selected_product in positions:
        figure.add_trace(
            go.Scatter(
                x=[positions[selected_product][0]],
                y=[positions[selected_product][1]],
                mode="markers",
                name="Inspected",
                marker={
                    "size": 27,
                    "symbol": "diamond",
                    "color": "rgba(0,0,0,0)",
                    "line": {"color": ORANGE, "width": 3},
                },
                hoverinfo="skip",
            )
        )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return style_figure(figure, height=540)


def category_comparison_figure(relevance: pd.DataFrame, diversity: pd.DataFrame) -> go.Figure:
    categories = sorted(set(relevance["category"]) | set(diversity["category"]))
    figure = go.Figure()
    for frame, name, color, pattern in (
        (relevance, "Relevance-only · solid", CYAN, ""),
        (diversity, "Diversity-aware · striped", ORANGE, "/"),
    ):
        counts = frame["category"].value_counts()
        figure.add_trace(
            go.Bar(
                x=categories,
                y=[int(counts.get(category, 0)) for category in categories],
                name=name,
                marker={"color": color, "pattern": {"shape": pattern, "fgcolor": TEXT, "fgopacity": 0.35}},
                text=[int(counts.get(category, 0)) for category in categories],
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="Product category")
    figure.update_yaxes(title="Products in top five", dtick=1, range=[0, 5.4])
    return style_figure(figure, height=360)


def exposure_figure(breakdown: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for method, group in breakdown.groupby("method", sort=False):
        figure.add_trace(
            go.Bar(
                x=group["segment"],
                y=group["recall_at_k"],
                name=method,
                text=group["recall_at_k"].map(lambda value: f"{value:.1%}"),
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="Holdout target exposure segment")
    figure.update_yaxes(title="Recall at five", tickformat=".0%")
    return style_figure(figure, height=390)


def popularity_figure(model: ItemSimilarityModel, products: pd.DataFrame) -> go.Figure:
    top = model.item_counts.nlargest(15).sort_values()
    table = products.set_index("product_id")
    figure = go.Figure(
        go.Bar(
            x=top.to_numpy(),
            y=[f"{product_id} · {table.loc[product_id, 'product_name']}" for product_id in top.index],
            orientation="h",
            marker={
                "color": [CATEGORY_COLORS[table.loc[product_id, "category"]] for product_id in top.index]
            },
            hovertemplate="Training users %{x:,}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Users with earlier interactions")
    figure.update_yaxes(title="")
    return style_figure(figure, height=470)
