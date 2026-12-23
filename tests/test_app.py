"""Streamlit smoke and guided-interaction tests for the recommendation app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()


def click(app: AppTest, label: str) -> AppTest:
    return next(item for item in app.button if item.label == label).click().run()


def test_app_opens_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Product Recommendation Engine"
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Recall at five · first acquisitions"] == "18.07%"
    assert metrics["Catalog coverage · product share"] == "76.67%"
    assert metrics["Category spread · per top five"] == "5.00"
    assert metrics["Holdout hits · count"] == "260"


def test_relevance_only_setting_updates_holdout_metrics():
    app = make_app()
    next(item for item in app.slider if item.key == "diversity_pct").set_value(0).run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Recall at five · first acquisitions"] == "34.19%"
    assert metrics["Catalog coverage · product share"] == "91.67%"
    assert metrics["Category spread · per top five"] == "2.20"
    assert metrics["Holdout hits · count"] == "492"


def test_reset_restores_default_data_selection_and_metrics():
    app = make_app()
    next(item for item in app.slider if item.key == "diversity_pct").set_value(80).run()
    app = click(app, "Open guided experiment")
    app = click(app, "Reset everything")
    assert not app.exception
    assert app.session_state["active_seed"] == 42
    assert app.session_state["active_users"] == 1_500
    assert app.session_state["workflow"] == "1 · Inputs"
    assert app.session_state["selected_user"] == "U00001"
    assert next(item for item in app.slider if item.key == "diversity_pct").value == 35
    assert (
        next(item for item in app.metric if item.label == "Recall at five · first acquisitions").value
        == "18.07%"
    )


def test_case_study_dialog_opens_with_dynamic_results():
    app = make_app()
    app = click(app, "View Case Study")
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "Executive summary" in markdown
    assert "18.07%" in markdown
    assert "Measured results" in markdown
    assert "Guided experiment" in markdown
    app = click(app, "Close case study")
    assert not app.exception
    assert not app.session_state["show_case"]


def test_analysis_customer_and_product_selection_is_linked():
    app = make_app()
    app = click(app, "Inspect network and reasons")
    assert not app.exception
    assert app.session_state["workflow"] == "3 · Analysis"
    selector = next(item for item in app.selectbox if item.key == "user_select")
    selector.set_value("U00002").run()
    assert not app.exception
    assert app.session_state["selected_user"] == "U00002"
    assert app.session_state["selected_product"] is not None


def test_comparison_and_export_view_is_populated():
    app = make_app()
    app = click(app, "Open guided experiment")
    assert not app.exception
    assert app.session_state["workflow"] == "5 · Compare"
    text = "\n".join(item.value for item in app.markdown)
    assert "adds **4 products**" in text
    assert "removes **4**" in text
    filters = [item for item in app.selectbox if item.key == "result_filter"]
    assert len(filters) == 1
    filters[0].set_value("Added by diversity").run()
    assert not app.exception
    assert any("4 products" in item.value for item in app.markdown)
