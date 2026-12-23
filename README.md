# Product Recommendation Engine

**How much category diversity should a fictional shop trade against relevance when suggesting five unowned products?**

This standalone Streamlit project compares **relevance-only and diversity-aware top-five ranking**. It links an item-similarity network to ranked reasons, excludes owned items, demonstrates cold-start behavior, and reports recall and catalog coverage on first-time acquisitions.

![Populated Product Recommendation Engine dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Open the app directly to the populated dashboard.
2. Select **Open guided experiment**.
3. Compare recall, catalog coverage, category spread, and added or removed products.
4. Change the diversity weight or select a customer. Earlier events and item similarities stay fixed unless **Generate fixed sample** is explicitly chosen.
5. Export the current comparison as CSV and reproducible settings as JSON.

![Guided relevance-only versus diversity-aware experiment](assets/screenshots/experiment.png)

### Reproducible default findings

Seed **42**, **1,500** users, **60** products, and **1,439** first-acquisition targets:

| Method | Diversity weight | Hits | Recall at five | Catalog coverage | Average categories |
|---|---:|---:|---:|---:|---:|
| Popularity baseline | 0% | 187 | 13.00% | 20.00% | 2.80 |
| Item similarity · relevance-only | 0% | 492 | 34.19% | 91.67% | 2.20 |
| Item similarity · diversity-aware | 35% | 260 | 18.07% | 76.67% | 5.00 |

For **U00001**, relevance-only suggestions are all Games. The 35% diversity list spans **five categories**, adding four products and removing four. These are ranking measurements, not sales or conversion estimates.

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>seed · users · diversity] --> B[Preparation<br/>last-event holdout]
    B --> C[Analysis<br/>item network ↔ ranked reasons]
    C --> D[Evaluation<br/>recall@5 · coverage · exposure]
    D --> E[Compare<br/>relevance vs diversity · CSV/JSON]
    E -. decision only; fixed similarities .-> A
```

Every workflow step exposes events, transformations, calculations, or measured results. A keyboard-accessible case-study dialog explains the executive summary, problem, data, method, current results, limitations, and guided experiment.

## Setup

Requires **Python 3.11**, CPU only. Runtime uses no network, keys, external fonts, or remote assets. Direct dependencies are pinned in `requirements.txt`; development tools are in `requirements-dev.txt`.

### Windows PowerShell

```powershell
cd product-recommendation-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Linux / macOS Bash

```bash
cd product-recommendation-engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

## Verification

From the project root with the environment activated:

```bash
python -m pip check
python -m pytest -q
python -m ruff check .
jupyter execute --inplace notebooks/exploratory_analysis.ipynb
```

PowerShell uses the same commands after activation. The notebook begins with documented working-directory setup and imports the same local functions as the app. Tests cover reproducibility, chronological leakage, owned-item exclusions, deterministic ties, short lists, cold starts, independent recall and coverage calculations, reset, exports, and Streamlit interactions.

## Project guide

```text
product-recommendation-engine/
├── app.py                         # Streamlit workflow and native accessible dialog
├── .streamlit/config.toml         # Offline launch and navy/cyan theme
├── data/generate_data.py          # Fictional catalog and timestamped events
├── src/preprocessing.py           # Last-event holdout and event quality
├── src/model.py                   # Cosine similarity, MMR, product graph
├── src/evaluation.py              # Recall, coverage, exposure segments
├── src/visualization.py           # Product network and comparison charts
├── src/workflow.py                # Defaults, filters, CSV/JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                        # Unit and app interaction checks
├── docs/methodology.md            # Ranking formulas, findings, limitations
├── docs/data_dictionary.md        # Fields, units, and edge cases
└── assets/screenshots/            # Genuine app captures
```

To materialize the default event history outside the app:

```bash
python -m data.generate_data --seed 42 --users 1500 --output data/customer_product_events.csv
```

Generated CSVs and model artifacts are ignored; source generators remain tracked.

## Methodology and limitations

See [methodology](docs/methodology.md) for the holdout, cosine and MMR formulas, measured findings, and sparse-exposure failure example. See the [data dictionary](docs/data_dictionary.md) for field-level definitions and generation assumptions.

The simulator ignores price sensitivity, inventory, product text, seasonality, causality, and changing intent. Real recommendation systems need online evaluation, privacy and fairness review, monitoring, and business constraints that this educational project does not provide.
