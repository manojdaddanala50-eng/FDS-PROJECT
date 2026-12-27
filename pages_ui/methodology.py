"""Page 5: Project Methodology (aligned with the Google Colab modeling pipeline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from styles import GRADIENTS, PALETTE, render_finding_card, render_kpi_card, render_page_header

APP_DIR = Path(__file__).resolve().parent.parent
COMPARISON_CSV_PATH = APP_DIR / "final_model_comparison.csv"


@st.cache_data(show_spinner=False)
def _load_comparison_csv(path: Path, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def render(df: pd.DataFrame, qstats: dict) -> None:
    render_page_header(
        kicker="Intelligence · Technical Documentation",
        title="Project Methodology",
        description=(
            "Complete documentation aligned with the original Google Colab modeling pipeline — "
            "dataset schema, data cleaning, stratified validation, OOF threshold tuning, and 4-model evaluation."
        ),
        pills=[
            ("9 CSV FILES", "blue", "cyan"),
            ("STRATIFIED 80/20", "teal", "green"),
            ("5-FOLD CV", "amber", "amber"),
        ],
    )

    comp_df = (
        _load_comparison_csv(COMPARISON_CSV_PATH, COMPARISON_CSV_PATH.stat().st_mtime).copy()
        if COMPARISON_CSV_PATH.exists()
        else None
    )

    # Top summary KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Source Datasets", "9 CSVs", "Olist schema", accent=PALETTE["primary"], gradient=GRADIENTS["blue"], icon="🗂️", badge="Read-only", delay_ms=0)
    with k2:
        render_kpi_card("Eligible Cohort", f"{qstats['eligible_orders']:,}", "77,164 / 19,292", accent=PALETTE["ontime"], gradient=GRADIENTS["emerald"], icon="✅", badge="0 dupes", delay_ms=65)
    with k3:
        render_kpi_card("Validation Setup", "5-Fold CV", "StratifiedKFold", accent=PALETTE["secondary"], gradient=GRADIENTS["cyan"], icon="🔁", badge="80/20 split", delay_ms=130)
    with k4:
        render_kpi_card("Algorithms Compared", "4 Models", "RF · GB · LR · DT", accent=PALETTE["purple"], gradient=GRADIENTS["purple"], icon="🤖", badge="Colab", delay_ms=195)

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    # 1. Problem Statement
    st.markdown(
        """
        <div class="method-card">
            <h4>1. Problem Statement &amp; Objectives</h4>
            <p>
                Late deliveries directly erode e-commerce customer satisfaction, trigger low star reviews,
                and increase support overhead. Using the public <b>Olist Brazilian E-Commerce Dataset</b>,
                this project integrates descriptive analytics and supervised machine learning:
            </p>
            <ul>
                <li><b>Diagnostic Analytics:</b> Identify temporal spikes, regional bottlenecks, product-category risk, freight effects, and review-score penalties linked to late deliveries.</li>
                <li><b>Predictive Modeling:</b> Predict whether an approved order will arrive after its promised estimated delivery timestamp, supporting proactive intervention and SLA tuning.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Dataset Description
    st.markdown('<div class="section-label">2. Dataset Description (9 Relational CSV Files)</div>', unsafe_allow_html=True)
    ds_df = pd.DataFrame(
        [
            ("olist_orders_dataset.csv", "99,441", "8", "order_id", "Core order status & 5 lifecycle timestamps"),
            ("olist_order_items_dataset.csv", "112,650", "7", "order_id + item_id", "Product, seller, price, freight & shipping limit"),
            ("olist_order_payments_dataset.csv", "103,886", "5", "order_id + seq", "Payment method, installments & total paid"),
            ("olist_order_reviews_dataset.csv", "99,224", "7", "review_id", "1–5★ review scores & Portuguese comments"),
            ("olist_customers_dataset.csv", "99,441", "5", "customer_id", "Customer zip prefix, city & state (27 states)"),
            ("olist_products_dataset.csv", "32,951", "9", "product_id", "Category name, weight & box dimensions"),
            ("olist_sellers_dataset.csv", "3,095", "4", "seller_id", "Seller zip prefix, city & state (23 states)"),
            ("olist_geolocation_dataset.csv", "1,000,163", "5", "zip_code_prefix", "Latitude/longitude coordinates across Brazil"),
            ("product_category_name_translation.csv", "71", "2", "category_name", "Portuguese → English category translation"),
        ],
        columns=["CSV File", "Rows", "Cols", "Grain / Key", "Role in Analysis"],
    )
    st.dataframe(ds_df, width="stretch", hide_index=True)

    # 3. Data Cleaning & Target Definition
    st.markdown(
        f"""
        <div class="method-card">
            <h4>3. Data Cleaning &amp; Integrity Pipeline</h4>
            <ul>
                <li><b>Cohort Filtering:</b> From <b>{qstats['total_raw_orders']:,}</b> raw orders, excluded <b>{qstats['excluded_non_delivered']:,}</b> non-delivered records and <b>{qstats['excluded_missing_timestamps']:,}</b> delivered orders missing approval, actual delivery, or estimate timestamps → yielding the exact <b>{qstats['eligible_orders']:,}-order ML-aligned cohort</b>.</li>
                <li><b>Strict 1:1 Pre-Join Aggregation:</b> <code>order_items</code>, <code>order_payments</code>, and <code>order_reviews</code> are aggregated to <b>1 row per <code>order_id</code></b> before left-joining to <code>orders</code>, preventing duplicate orders and inflated totals.</li>
                <li><b>Target Definition:</b> Binary classification target <code>is_late = 1</code> when <code>order_delivered_customer_date &gt; order_estimated_delivery_date</code> ({qstats['late_orders']:,} late orders, <b>{qstats['late_rate_pct']:.2f}%</b>). Because estimates are stored at <code>00:00:00</code>, date-only comparison (<b>{qstats['late_rate_date_only_pct']:.2f}%</b>) is also documented transparently.</li>
                <li><b>Geolocation Cleaning:</b> Removed <b>{qstats['geo_exact_duplicates_removed']:,}</b> exact duplicate rows and <b>{qstats['geo_outliers_removed']:,}</b> coordinates outside Brazil's bounding box before computing median lat/lng centroids per zip prefix.</li>
                <li><b>Category Translation &amp; UTF-8 BOM:</b> Read translation CSV with <code>utf-8-sig</code> and provided fallbacks for the 2 unmapped Portuguese categories (<code>pc_gamer</code>, <code>portateis_cozinha_e_preparadores_de_alimentos</code>) plus missing categories labeled <code>Unknown</code>.</li>
                <li><b>Timestamp Anomaly Guard:</b> Flagged <b>{qstats['carrier_before_approved_count']:,}</b> rows with <code>carrier &lt; approved</code> and <b>{qstats['cust_before_carrier_count']:,}</b> rows with <code>customer &lt; carrier</code>; excluded only from stage-duration averages while retaining full order KPI counts.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Feature Engineering & Leakage Prevention
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="method-card">
                <h4>4. Feature Engineering (Prediction-Time Inputs)</h4>
                <p>Model inputs are restricted to information available before parcel delivery, combining:</p>
                <ul>
                    <li><b>Temporal cues:</b> Purchase timing features (month, weekday, hour, seasonality).</li>
                    <li><b>SLA &amp; lead time:</b> Promised estimated delivery window, approval duration, and shipping limit lead time.</li>
                    <li><b>Order &amp; freight metrics:</b> Item count, seller count, price, freight cost, freight ratio, payment value, installments, and primary payment type.</li>
                    <li><b>Product attributes:</b> Weight, dimensions/volume, and translated English product category.</li>
                    <li><b>Geographic features:</b> Customer/seller states, same-state flag, and Haversine distance between zip centroids.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="method-card">
                <h4>Leakage Prevention</h4>
                <p>Post-approval outcome fields are excluded from model training so evaluation reflects real-world prediction:</p>
                <ul>
                    <li><code>order_delivered_carrier_date</code> &amp; <code>order_delivered_customer_date</code></li>
                    <li><code>actual_delivery_days</code>, <code>handover_days</code>, <code>transit_days</code></li>
                    <li><code>delay_vs_estimated_days</code> &amp; <code>seller_shipped_late</code></li>
                    <li><code>avg_review_score</code>, <code>min_review_score</code>, <code>has_review_comment</code></li>
                </ul>
                <p style="color:#7DD3FC;"><b>Threshold Leakage Prevention:</b> Decision thresholds were selected strictly from <b>out-of-fold training probabilities</b> — never tuned on the test set.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 5. Algorithms Used & 6. Model Evaluation Strategy
    c_alg, c_ev = st.columns(2)
    with c_alg:
        st.markdown(
            """
            <div class="method-card">
                <h4>5. Algorithms Used (4 Classifiers)</h4>
                <ul>
                    <li><b>Random Forest</b> <i>(Final Selected Model)</i>: Ensemble of decision trees trained with bagging and random feature subsets, capturing non-linear interactions robustly.</li>
                    <li><b>Gradient Boosting</b>: Sequential additive tree ensemble that iteratively corrects residual prediction errors; achieved the highest PR-AUC (<b>0.291660</b>).</li>
                    <li><b>Decision Tree</b>: Interpretable single-tree baseline partitioning orders via axis-aligned feature splits.</li>
                    <li><b>Logistic Regression</b>: Linear probabilistic baseline modeling log-odds of late delivery across standardized/encoded features.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_ev:
        st.markdown(
            """
            <div class="method-card">
                <h4>6. Validation &amp; Model Evaluation Strategy</h4>
                <ul>
                    <li><b>80/20 Stratified Train/Test Split:</b> Preserves the ~8.11% late-delivery class ratio across both partitions — <b>Training: 77,164 orders</b> and <b>Testing: 19,292 orders</b>.</li>
                    <li><b>Five-Fold StratifiedKFold CV:</b> Executed exclusively on the <b>77,164 training orders</b> to evaluate generalization reliably across balanced folds.</li>
                    <li><b>Out-of-Fold Threshold Optimization:</b> Decision thresholds were optimized using <b>out-of-fold (OOF) training probabilities</b> to maximize minority-class F1 balance without peeking at test data.</li>
                    <li><b>Imbalance-Aware Metrics:</b> Evaluated using <b>Accuracy</b>, <b>Precision</b>, <b>Recall</b>, <b>F1-score</b>, <b>ROC-AUC</b>, and <b>PR-AUC</b> alongside the test confusion matrix.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 7. Exact Model Comparison Results (from final_model_comparison.csv)
    st.markdown(
        '<div class="section-label">Final Model Comparison (from final_model_comparison.csv)</div>',
        unsafe_allow_html=True,
    )

    if comp_df is not None and not comp_df.empty:
        comp_sorted = comp_df.sort_values("F1 Score", ascending=False).reset_index(drop=True)
        comp_sorted["Status"] = np.where(
            comp_sorted["Model"] == "Random Forest", "Final Model", "Candidate"
        )
        cols = [
            "Model",
            "Status",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC",
        ]
        st.dataframe(
            comp_sorted[cols].style.format(
                {
                    "Threshold": "{:.2f}",
                    "Accuracy": "{:.6f}",
                    "Precision": "{:.6f}",
                    "Recall": "{:.6f}",
                    "F1 Score": "{:.6f}",
                    "ROC-AUC": "{:.6f}",
                    "PR-AUC": "{:.6f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        rf = comp_df[comp_df["Model"] == "Random Forest"].iloc[0]
        gb = comp_df[comp_df["Model"] == "Gradient Boosting"].iloc[0]

        s1, s2 = st.columns(2)
        with s1:
            render_finding_card(
                tag="Final Model Selection Rationale",
                title=f"Random Forest Selected (Threshold = {float(rf['Threshold']):.2f})",
                body=(
                    f"Random Forest achieved the best balance across 3 primary evaluation criteria:<br>"
                    f"• <b>Highest F1-score:</b> {float(rf['F1 Score']):.6f}<br>"
                    f"• <b>Highest Recall:</b> {float(rf['Recall']):.6f}<br>"
                    f"• <b>Highest ROC-AUC:</b> {float(rf['ROC-AUC']):.6f}"
                ),
                accent=PALETTE["ontime"],
                delay_ms=0,
            )
        with s2:
            render_finding_card(
                tag="Runner-Up Comparison Highlight",
                title="Gradient Boosting Achieved Highest PR-AUC",
                body=(
                    f"<b>Gradient Boosting</b> achieved the highest <b>PR-AUC of {float(gb['PR-AUC']):.6f}</b> "
                    f"(vs. Random Forest's {float(rf['PR-AUC']):.6f}), along with higher Accuracy "
                    f"({float(gb['Accuracy']):.6f}) and Precision ({float(gb['Precision']):.6f}), "
                    f"while capturing fewer late deliveries (Recall: {float(gb['Recall']):.6f})."
                ),
                accent=PALETTE["primary"],
                delay_ms=90,
            )
    else:
        st.warning("Could not load `final_model_comparison.csv` from `dashboard_app/`.")

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    # 8. Limitations & Future Scope
    st.markdown(
        """
        <div class="method-card">
            <h4>7. Project Limitations &amp; Future Scope</h4>
            <ul>
                <li><b>No carrier or courier identifier:</b> Olist does not disclose which logistics carrier handled each shipment, so delays are analyzed via seller handover vs. overall transit time rather than carrier identity.</li>
                <li><b>No external operational signals:</b> Weather events, strikes, road disruptions, public holidays, and real-time hub congestion are absent from the dataset.</li>
                <li><b>Timestamp anomalies &amp; missing fields:</b> Minor negative stage gaps (e.g., carrier scan before approval) and missing review or geolocation records require explicit handling during EDA.</li>
                <li><b>Future Scope:</b> Evaluate temporal/forward-chaining splits alongside stratified CV for future deployment readiness, add probability calibration, incorporate historical seller delay rates computed strictly from past orders, and deploy SHAP explanations for individual order alerts.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
