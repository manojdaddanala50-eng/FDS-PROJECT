# DeliverIQ — Olist E-Commerce Late Delivery Intelligence

Interactive dark-navy Streamlit dashboard built with **Python, Streamlit, Pandas, Plotly, and PyArrow** for analyzing and predicting late deliveries on the Brazilian Olist e-commerce dataset.

## Structure

```text
├── .streamlit/config.toml         # Midnight navy theme defaults
├── app.py                         # Entry point, DeliverIQ sidebar nav, global filters & lazy CSV export
├── data_loader.py                 # Raw CSV loader (local) + compact Parquet bundle fallback (cloud)
├── styles.py                      # StockVision-inspired midnight navy design system & pure-CSS animations
├── final_model_comparison.csv     # Verified 4-model evaluation metrics (source of truth for Pages 4–5)
├── data/
│   ├── orders_cohort.parquet      # Pre-aggregated 96,456-order cohort (15.80 MB, zstd)
│   ├── review_themes.parquet      # Per-order Portuguese review keyword flags (0.75 MB, zstd)
│   └── quality_stats.json         # Exact cohort reconciliation metadata
├── pages_ui/
│   ├── overview.py                # Executive Overview + Executive Summary (.md) export
│   ├── delivery.py                # Delivery Analysis + Route Corridors + Seller Risk Drill-Down
│   ├── business.py                # Business Insights + Portuguese Review Comment Themes (NLP)
│   ├── ml_performance.py          # ML Model Performance (from final_model_comparison.csv)
│   └── methodology.py             # Project Methodology (Google Colab 4-model pipeline)
└── requirements.txt
```

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Key Verified Metrics
- **Eligible Cohort:** **96,456** unique delivered orders (`88,630` on-time = **91.89%**, `7,826` late = **8.11%**)
- **ML Evaluation (80/20 stratified split: 77,164 train / 19,292 test, 5-fold `StratifiedKFold`, OOF threshold tuning):**
  - **Random Forest (Final Model, t = 0.39):** Accuracy `0.846309` · Precision `0.265730` · Recall `0.507348` · F1 `0.348781` · ROC-AUC `0.776636` · PR-AUC `0.283036`
  - **Gradient Boosting (t = 0.16):** Highest PR-AUC `0.291660`
  - **Logistic Regression (t = 0.63):** ROC-AUC `0.705932` · PR-AUC `0.181126`
  - **Decision Tree (t = 0.80):** ROC-AUC `0.579091` · PR-AUC `0.112558`

## Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Select repository **`manojdaddanala50-eng/FDS-PROJECT`**, branch **`main`**, and main file path **`app.py`**.
3. Click **Deploy**.
