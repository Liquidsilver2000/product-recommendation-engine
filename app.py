"""Streamlit dashboard for the fictional Product Recommendation Engine."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data.generate_data import generate_events
from src.evaluation import evaluate_recommendations, evaluation_summary, exposure_breakdown
from src.model import compare_recommendations, fit_item_similarity, recommend
from src.preprocessing import event_quality, last_event_holdout
from src.visualization import (
    category_comparison_figure,
    exposure_figure,
    popularity_figure,
    product_network_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
st.set_page_config(
    page_title="Product Recommendation Engine", page_icon="◆", layout="wide", initial_sidebar_state="expanded"
)
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
    max-width:980px;
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] { color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: column; }
    h1 { font-size: 2.35rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating events and learning earlier-item similarities…")
def load_run(seed: int, n_users: int):
    products, users, events = generate_events(seed=seed, n_users=n_users)
    train, holdout = last_event_holdout(events)
    model = fit_item_similarity(train, products)
    summary, details = evaluation_summary(model, products, holdout, diversity_weight=0.35, k=5)
    return products, users, events, train, holdout, model, summary, details


@st.cache_data(show_spinner="Re-ranking the holdout with the selected diversity weight…")
def evaluate_custom_weight(_model, products, holdout, weight: float, training_event_ids: tuple[str, ...]):
    return evaluate_recommendations(model, products, holdout, k=5, diversity_weight=weight)


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_users = int(st.session_state.users_input)
    st.session_state.selected_user = "U00001"
    st.session_state.selected_product = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_users = defaults["n_users"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.users_input = defaults["n_users"]
    st.session_state.diversity_pct = int(defaults["diversity_weight"] * 100)
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_user = defaults["selected_user"]
    st.session_state.selected_product = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


def select_user() -> None:
    st.session_state.selected_user = st.session_state.user_select
    st.session_state.selected_product = None


def select_product() -> None:
    st.session_state.selected_product = st.session_state.product_select


def change_diversity() -> None:
    st.session_state.selected_product = None


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_users", DEFAULT_SETTINGS["n_users"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("show_case", False),
    ("selected_user", DEFAULT_SETTINGS["selected_user"]),
    ("selected_product", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Events change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[1_000, 1_500, 2_500],
        index=1,
        format_func=lambda value: f"{value:,} users · 60 products",
        key="users_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.slider(
        "Diversity weight",
        min_value=0,
        max_value=100,
        value=35,
        step=5,
        format="%d%%",
        key="diversity_pct",
        on_change=change_diversity,
        help="0% is relevance-only. Higher values penalize repeated categories in the top five.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 1,500 users, and a 35% diversity weight.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional users, products, and events only. Recall measures ranking; it does not "
        "estimate sales, conversion, customer satisfaction, or deployment impact."
    )

products, users, events, train, holdout, model, base_summary, base_details = load_run(
    int(st.session_state.active_seed), int(st.session_state.active_users)
)
diversity_weight = st.session_state.diversity_pct / 100
relevance_metrics = base_summary.loc[base_summary["method"] == "Item similarity · relevance-only"].iloc[0]
baseline_metrics = base_summary.loc[base_summary["method"] == "Popularity baseline"].iloc[0]
if diversity_weight == 0.35:
    current_metrics = base_summary.loc[base_summary["method"] == "Item similarity · diversity-aware"].iloc[0]
    current_details = base_details["Item similarity · diversity-aware"]
else:
    current_metrics, current_details = evaluate_custom_weight(
        model,
        products,
        holdout,
        diversity_weight,
        tuple(sorted(model.training_event_ids)),
    )
    current_metrics = pd.Series(
        {
            "method": "Item similarity · diversity-aware",
            "diversity_weight": diversity_weight,
            **current_metrics,
        }
    )
selected_user = st.session_state.selected_user
owned_ids = model.owned_by_user.get(selected_user, set())
relevance = recommend(selected_user, model, products, k=5, diversity_weight=0)
diversity = recommend(selected_user, model, products, k=5, diversity_weight=diversity_weight)
comparison = compare_recommendations(relevance, diversity, selected_user)
product_options = comparison.loc[comparison["in_diversity"], "product_id"].tolist()
if not product_options:
    product_options = comparison["product_id"].tolist()
if st.session_state.selected_product not in product_options and product_options:
    st.session_state.selected_product = product_options[0]
selected_product = st.session_state.selected_product
cold_user = users.iloc[-1]["user_id"]
cold_suggestions = recommend(cold_user, model, products, k=5, diversity_weight=diversity_weight)


@st.dialog("Product Recommendation Engine · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks how a fictional shop should rank five unowned products "
        f"for a customer. Across {int(current_metrics['targets']):,} first-time acquisition holdouts, "
        f"the current {diversity_weight:.0%} diversity setting achieves recall at five of "
        f"{current_metrics['recall_at_k']:.2%}, catalog coverage of "
        f"{current_metrics['catalog_coverage']:.2%}, "
        f"and {current_metrics['average_categories']:.2f} categories per list."
    )
    st.markdown("## Problem")
    st.write(
        "Relevance-only ranking can concentrate suggestions in a few categories. Diversity-aware "
        "reranking may expose more of the catalog, but it can also move the next acquisition out "
        "of the top five. The experiment makes that trade-off visible without claiming conversion "
        "or revenue effects."
    )
    st.markdown("## Data")
    st.write(
        f"The fixed run uses seed {st.session_state.active_seed}, {len(users):,} fictional users, "
        f"60 products across six categories, and {len(events):,} timestamped purchases. Repeated "
        f"interactions are present. {users.iloc[-1]['user_id']} has no history and demonstrates "
        f"cold-start behavior. Each eligible holdout is a first-time acquisition."
    )
    st.markdown("## Method")
    st.write(
        "A per-user last-event holdout separates later targets from earlier events. Item-item "
        "cosine similarity uses only training co-occurrences. The popularity baseline uses the "
        "same training events and excludes the same owned products. Diversity-aware reranking "
        "uses a deterministic category penalty while preserving relevance scores and tie-breaking."
    )
    st.markdown("## Measured results")
    display = base_summary.copy()
    if diversity_weight != 0.35:
        display = display.loc[display["method"] != "Item similarity · diversity-aware"].copy()
        display = pd.concat([display, pd.DataFrame([current_metrics])], ignore_index=True)
    display["recall_at_k"] = display["recall_at_k"].map(lambda value: f"{value:.2%}")
    display["catalog_coverage"] = display["catalog_coverage"].map(lambda value: f"{value:.2%}")
    display["average_categories"] = display["average_categories"].map(lambda value: f"{value:.2f}")
    display["diversity_weight"] = display["diversity_weight"].map(lambda value: f"{value:.0%}")
    st.dataframe(
        display[
            ["method", "diversity_weight", "hits", "recall_at_k", "catalog_coverage", "average_categories"]
        ],
        hide_index=True,
        width="stretch",
    )
    st.markdown("## Limitations")
    st.write(
        "Synthetic preferences make evaluation possible but do not prove real-world performance. "
        "The model ignores price sensitivity, inventory, product text, seasonality, and changing "
        "intent. Cold-start users receive popularity fallback rather than personalized evidence. "
        "Lower-exposure products can perform poorly because co-occurrence evidence is sparse."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"For {selected_user}, relevance-only suggests {relevance['category'].nunique()} categories, "
        f"while the current diversity-aware list suggests {diversity['category'].nunique()}. "
        f"Compare added and removed products, then inspect lower-exposure recall to see where the "
        f"method performs poorly. No owned item appears in any suggestion."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Product Recommendation Engine")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a ranking decision: how much category diversity should a '
        "fictional shop trade against relevance when suggesting five unowned products?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare relevance-only and diversity-aware top five.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed events · seed {st.session_state.active_seed} · '
    f"{len(users):,} users · diversity {diversity_weight:.0%} · customer {selected_user}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Ranking at a glance")
    recall_delta = (current_metrics["recall_at_k"] - relevance_metrics["recall_at_k"]) * 100
    coverage_delta = (current_metrics["catalog_coverage"] - relevance_metrics["catalog_coverage"]) * 100
    categories_delta = current_metrics["average_categories"] - relevance_metrics["average_categories"]
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Recall at five · first acquisitions",
        f"{current_metrics['recall_at_k']:.2%}",
        delta=f"{recall_delta:+.2f} pp vs relevance-only",
        delta_color="off",
    )
    kpi2.metric(
        "Catalog coverage · product share",
        f"{current_metrics['catalog_coverage']:.2%}",
        delta=f"{coverage_delta:+.2f} pp vs relevance-only",
        delta_color="off",
    )
    kpi3.metric(
        "Category spread · per top five",
        f"{current_metrics['average_categories']:.2f}",
        delta=f"{categories_delta:+.2f} vs relevance-only",
        delta_color="off",
    )
    kpi4.metric(
        "Holdout hits · count",
        f"{int(current_metrics['hits']):,}",
        delta=f"{int(current_metrics['hits']) - int(relevance_metrics['hits']):+,} vs relevance-only",
        delta_color="off",
    )

    st.subheader("Selected customer’s category mix")
    st.plotly_chart(category_comparison_figure(relevance, diversity))
    added = comparison.loc[comparison["in_diversity"] & ~comparison["in_relevance"]]
    removed = comparison.loc[~comparison["in_diversity"] & comparison["in_relevance"]]
    st.markdown(
        f"**What this means:** {selected_user}'s current list adds **{len(added)} products** and "
        f"removes **{len(removed)}** relative to relevance-only. Across the full holdout, "
        f"popularity-only recall is **{baseline_metrics['recall_at_k']:.2%}**. Diversity changes "
        f"ranking and category exposure; it does not establish sales or customer satisfaction."
    )
    with st.expander("Table alternative · current ranked suggestions"):
        st.dataframe(
            diversity[
                ["rank", "product_id", "product_name", "category", "relevance_score", "mmr_score", "reason"]
            ],
            hide_index=True,
            width="stretch",
        )
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("The fixed experiment")
        st.write(
            "Only **Generate fixed sample** regenerates events. Diversity and customer selection "
            "reuse the same training similarities. Every ranking excludes previously owned items "
            "and resolves ties by product ID."
        )
    with right:
        st.subheader("Cold-start behavior")
        st.write(
            f"**{cold_user}** has no history. Its first suggestion is "
            f"**{cold_suggestions.iloc[0]['product_name']}** from {cold_suggestions.iloc[0]['category']}, "
            f"using popularity rather than personalized similarity."
        )
        st.button("Inspect network and reasons", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → chronological preparation")
    st.write(
        "Each event is a fictional timestamped purchase. Per-user final events become holdout "
        "targets only when at least two events exist. Similarities use the remaining earlier "
        "events, never the held-out product."
    )
    st.dataframe(events.head(15), hide_index=True, width="stretch")
    quality = event_quality(events, users)
    quality_left, quality_right = st.columns([1, 1.4])
    with quality_left:
        st.markdown("### Event and holdout checks")
        checks = pd.DataFrame(
            [
                {"Check": "Users", "Value": quality["users"]},
                {"Check": "Timestamped events", "Value": quality["events"]},
                {"Check": "Repeated events", "Value": quality["repeat_events"]},
                {"Check": "No-history users", "Value": quality["no_history_users"]},
                {"Check": "Training events", "Value": len(train)},
                {"Check": "First-acquisition holdouts", "Value": len(holdout)},
                {"Check": "Missing values", "Value": quality["missing_values"]},
                {"Check": "Duplicate event IDs", "Value": quality["duplicate_event_ids"]},
            ]
        )
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption(
            "Users with one event remain in training but are not evaluated. The final user has "
            "no events and is excluded from recall because there is no later acquisition to predict."
        )
    with quality_right:
        st.plotly_chart(popularity_figure(model, products))
    st.info(
        "Modeling assumption: products bought by similar earlier audiences are relevant to the "
        "same customer. Cosine similarity captures co-occurrence, not product meaning, price, "
        "causality, inventory, or changing intent."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → product network and ranked reasons")
    st.write(
        "Select a customer and product. The network outlines the current top five, while the "
        "ranked table and product detail expose relevance, MMR score, category, and reason. "
        "Category shapes distinguish products independently of color."
    )
    user_options = users["user_id"].tolist()
    st.selectbox(
        "Selected customer",
        options=user_options,
        index=user_options.index(selected_user),
        key="user_select",
        on_change=select_user,
    )
    selected_user = st.session_state.selected_user
    owned_ids = model.owned_by_user.get(selected_user, set())
    relevance = recommend(selected_user, model, products, k=5, diversity_weight=0)
    diversity = recommend(selected_user, model, products, k=5, diversity_weight=diversity_weight)
    comparison = compare_recommendations(relevance, diversity, selected_user)
    product_options = comparison.loc[comparison["in_diversity"], "product_id"].tolist()
    if not product_options:
        product_options = comparison["product_id"].tolist()
    if st.session_state.selected_product not in product_options and product_options:
        st.session_state.selected_product = product_options[0]
    selected_product = st.session_state.selected_product
    st.plotly_chart(product_network_figure(model, products, diversity, selected_product))
    with st.expander("Table alternative · owned items excluded from ranking"):
        owned = products.loc[products["product_id"].isin(owned_ids)].copy()
        if owned.empty:
            st.info("This customer has no history, so no items are excluded. Popularity fallback is used.")
        else:
            st.dataframe(owned, hide_index=True, width="stretch")

    list_left, detail_right = st.columns([1.45, 0.75])
    with list_left:
        st.markdown("### Ranked suggestions and reasons")
        st.dataframe(
            diversity[
                ["rank", "product_id", "product_name", "category", "relevance_score", "mmr_score", "reason"]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(f"{len(owned_ids)} owned products are excluded before ranking.")
    with detail_right:
        st.markdown("### Product detail")
        if product_options:
            st.selectbox(
                "Inspected suggested product",
                options=product_options,
                index=product_options.index(selected_product),
                key="product_select",
                on_change=select_product,
            )
            selected_product = st.session_state.selected_product
            product = comparison.loc[comparison["product_id"] == selected_product].iloc[0]
            product_heading = f"{product['product_id']} · {product['product_name']}"
            st.markdown(
                f"<div class='decision-callout'><strong>{product_heading}</strong><br>"
                f"Category · <strong>{product['category']}</strong><br>"
                f"Price · <strong>USD {product['price_usd']:.2f}</strong><br>"
                f"Relevance · <strong>{product['relevance_score']:.4f}</strong><br>"
                f"Reason · {product['reason']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("No unowned products remain, so no product detail is available.")

    st.subheader("Category spread before and after reranking")
    st.plotly_chart(category_comparison_figure(relevance, diversity))

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → recall, coverage, and exposure")
    st.write(
        f"All methods use the same {len(holdout):,} first-time acquisitions and owned-item "
        f"exclusions. Catalog coverage is the share of all 60 products recommended to at least "
        f"one holdout customer. Category spread is the mean unique categories per top-five list."
    )
    display = base_summary.loc[base_summary["method"] != "Item similarity · diversity-aware"].copy()
    display = pd.concat([display, pd.DataFrame([current_metrics])], ignore_index=True)
    display["diversity_weight"] = display["diversity_weight"].map(lambda value: f"{value:.0%}")
    display["recall_at_k"] = display["recall_at_k"].map(lambda value: f"{value:.2%}")
    display["catalog_coverage"] = display["catalog_coverage"].map(lambda value: f"{value:.2%}")
    display["average_categories"] = display["average_categories"].map(lambda value: f"{value:.2f}")
    display.columns = [
        "Method",
        "Diversity weight",
        "Targets",
        "Hits",
        "Recall at five",
        "Catalog coverage",
        "Unique products",
        "Average categories",
        "K",
    ]
    st.dataframe(display, hide_index=True, width="stretch")

    st.subheader("A case where the method performs poorly")
    details_for_exposure = dict(base_details)
    details_for_exposure["Item similarity · diversity-aware"] = current_details
    breakdown = exposure_breakdown(model, details_for_exposure)
    st.plotly_chart(exposure_figure(breakdown))
    item_low = breakdown.loc[
        (breakdown["method"] == "Item similarity · relevance-only")
        & (breakdown["segment"] == "Lower-exposure targets")
    ].iloc[0]
    item_high = breakdown.loc[
        (breakdown["method"] == "Item similarity · relevance-only")
        & (breakdown["segment"] == "Higher-exposure targets")
    ].iloc[0]
    st.write(
        f"For item similarity without diversity, recall is **{item_low['recall_at_k']:.2%}** on "
        f"{int(item_low['targets']):,} lower-exposure targets versus **{item_high['recall_at_k']:.2%}** "
        f"on {int(item_high['targets']):,} higher-exposure targets. Sparse co-occurrence gives the "
        f"model less evidence for niche products. Cold-start users are a related limitation: only "
        f"popularity fallback is available."
    )
    with st.expander("Table alternative · exposure-segment recall"):
        table = breakdown.copy()
        table["recall_at_k"] = table["recall_at_k"].map(lambda value: f"{value:.2%}")
        st.dataframe(table, hide_index=True, width="stretch")

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → relevance-only versus diversity-aware")
    st.write(
        "Both rankings reuse the same earlier events, item similarities, owned-item exclusions, "
        "and holdout targets. Only the diversity weight changes. Added or removed products are "
        "identified deterministically for the selected customer."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 1,500 users · 35% diversity weight",
    )
    scenario_display = base_summary.loc[base_summary["method"] != "Item similarity · diversity-aware"].copy()
    scenario_display = pd.concat([scenario_display, pd.DataFrame([current_metrics])], ignore_index=True)
    scenario_display["diversity_weight"] = scenario_display["diversity_weight"].map(
        lambda value: f"{value:.0%}"
    )
    scenario_display["recall_at_k"] = scenario_display["recall_at_k"].map(lambda value: f"{value:.2%}")
    scenario_display["catalog_coverage"] = scenario_display["catalog_coverage"].map(
        lambda value: f"{value:.2%}"
    )
    scenario_display["average_categories"] = scenario_display["average_categories"].map(
        lambda value: f"{value:.2f}"
    )
    scenario_display.columns = [
        "Method",
        "Diversity weight",
        "Targets",
        "Hits",
        "Recall at five",
        "Catalog coverage",
        "Unique products",
        "Average categories",
        "K",
    ]
    st.dataframe(scenario_display, hide_index=True, width="stretch")

    added = comparison.loc[comparison["in_diversity"] & ~comparison["in_relevance"]]
    removed = comparison.loc[~comparison["in_diversity"] & comparison["in_relevance"]]
    st.markdown(
        f"**Plain-language reading:** {selected_user}'s diversity-aware list contains "
        f"**{diversity['category'].nunique()} categories**, compared with "
        f"**{relevance['category'].nunique()}** for relevance-only. It adds **{len(added)} products** "
        f"and removes **{len(removed)}**. Across the holdout, recall changes from "
        f"**{relevance_metrics['recall_at_k']:.2%}** to **{current_metrics['recall_at_k']:.2%}**. "
        f"This is a ranking trade-off, not a conversion estimate."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_users": int(st.session_state.active_users),
        "diversity_weight": diversity_weight,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success(
            "No settings changed: this is the default 35% diversity scenario with seed 42 and 1,500 users."
        )

    st.markdown("### Selected customer’s added and removed products")
    st.dataframe(
        comparison[
            [
                "product_id",
                "product_name",
                "category",
                "rank_relevance",
                "rank_diversity",
                "in_relevance",
                "in_diversity",
                "reason",
            ]
        ],
        hide_index=True,
        width="stretch",
    )

    st.markdown("### Cold-start comparison")
    cold_relevance = recommend(cold_user, model, products, k=5, diversity_weight=0)
    st.write(
        f"**{cold_user}** has no owned items. Relevance-only and diversity-aware suggestions use "
        f"popularity evidence rather than item-to-history similarity. The first five categories "
        f"are {', '.join(cold_relevance['category'])} before reranking and "
        f"{', '.join(cold_suggestions['category'])} after reranking."
    )
    st.dataframe(
        cold_suggestions[["rank", "product_id", "product_name", "category", "reason"]],
        hide_index=True,
        width="stretch",
    )

    st.subheader("Export the current comparison")
    st.selectbox(
        "Filter comparison products",
        ["All current suggestions", "Added by diversity", "Removed by diversity", "Shared by both"],
        key="result_filter",
    )
    filtered = filter_results(comparison, st.session_state.result_filter)
    if filtered.empty:
        st.info(
            "No products match this filter. Choose another filter for a populated CSV; "
            "an empty export keeps its header."
        )
    st.write(
        f"**{len(filtered):,} products** ready to export. Ranks and reasons reflect the current settings."
    )
    export_settings = {
        **current_settings,
        "selected_user": selected_user,
        "selected_product": selected_product,
        "result_filter": st.session_state.result_filter,
        "k": 5,
        "holdout_targets": len(holdout),
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered comparison · CSV",
        data=results_to_csv(filtered),
        file_name="product_recommendation_comparison.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="product_recommendation_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered, hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Product Recommendation Engine. "
    "Fictional users, products, and events only; no sales, conversion, or deployment claims."
)
