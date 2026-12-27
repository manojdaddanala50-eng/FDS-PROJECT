"""Page 4: ML Model Performance (sourced exclusively from final_model_comparison.csv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from styles import (
    GRADIENTS,
    PALETTE,
    render_chart_caption,
    render_finding_card,
    render_insight,
    render_kpi_card,
    render_page_header,
    style_fig,
)

APP_DIR = Path(__file__).resolve().parent.parent
COMPARISON_CSV_PATH = APP_DIR / "final_model_comparison.csv"

# Verified confusion matrix for the selected final model (Random Forest @ threshold 0.39)
FINAL_MODEL_NAME = "Random Forest"
FINAL_CM = np.array([[15533, 2194], [771, 794]], dtype=int)

MODEL_COLORS = {
    "Random Forest": PALETTE["ontime"],
    "Gradient Boosting": PALETTE["primary"],
    "Logistic Regression": PALETTE["secondary"],
    "Decision Tree": PALETTE["warning"],
}


@st.cache_data(show_spinner=False)
def _load_comparison_csv(path: Path, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def render(df: pd.DataFrame, qstats: dict) -> None:
    render_page_header(
        kicker="Intelligence · Predictive Modeling",
        title="ML Model Performance",
        description=(
            "Model comparison and final evaluation loaded directly from "
            "final_model_comparison.csv — Random Forest selected as final model."
        ),
        pills=[
            ("FINAL · RANDOM FOREST", "teal", "green"),
            ("THRESHOLD  0.39", "blue", "cyan"),
            ("4 MODELS", "amber", "amber"),
        ],
    )

    if not COMPARISON_CSV_PATH.exists():
        st.error(
            f"Could not find `{COMPARISON_CSV_PATH.name}` in `dashboard_app/`. "
            "Please make sure the file is present and reload."
        )
        return

    comp_df = _load_comparison_csv(
        COMPARISON_CSV_PATH, COMPARISON_CSV_PATH.stat().st_mtime
    ).copy()

    # Validate required columns
    required_cols = [
        "Model",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC",
    ]
    missing = [c for c in required_cols if c not in comp_df.columns]
    if missing:
        st.error(f"Missing required columns in `{COMPARISON_CSV_PATH.name}`: {missing}")
        return

    rf_rows = comp_df[comp_df["Model"] == FINAL_MODEL_NAME]
    if rf_rows.empty:
        st.error(f"Final model `{FINAL_MODEL_NAME}` not found in `{COMPARISON_CSV_PATH.name}`.")
        return

    rf = rf_rows.iloc[0]
    thr = float(rf["Threshold"])
    acc = float(rf["Accuracy"])
    prec = float(rf["Precision"])
    rec = float(rf["Recall"])
    f1 = float(rf["F1 Score"])
    roc_auc = float(rf["ROC-AUC"])
    pr_auc = float(rf["PR-AUC"])

    # Exact counts derived from the provided Random Forest confusion matrix
    tn, fp = int(FINAL_CM[0, 0]), int(FINAL_CM[0, 1])
    fn, tp = int(FINAL_CM[1, 0]), int(FINAL_CM[1, 1])
    test_total = tn + fp + fn + tp
    actual_ontime = tn + fp
    actual_late = fn + tp
    flagged_late = fp + tp
    late_rate = actual_late / test_total
    dummy_acc = actual_ontime / test_total

    # --- Summary Banner (3 equal-height cards) ---
    b1, b2, b3 = st.columns(3)
    with b1:
        render_finding_card(
            tag="Selected Final Model",
            title=f"{FINAL_MODEL_NAME} (t = {thr:.2f})",
            body=(
                f"Selected for highest <b>F1-score ({f1:.6f})</b>, "
                f"<b>Recall ({rec:.6f})</b>, and <b>ROC-AUC ({roc_auc:.6f})</b> "
                f"across all 4 evaluated models."
            ),
            accent=PALETTE["ontime"],
            delay_ms=0,
        )
    with b2:
        render_finding_card(
            tag="Evaluation Support (Confusion Matrix)",
            title=f"{test_total:,} Test Orders",
            body=(
                f"Actual On-Time: <b>{actual_ontime:,}</b> ({dummy_acc*100:.2f}%)<br>"
                f"Actual Late: <b>{actual_late:,}</b> ({late_rate*100:.2f}%)"
            ),
            accent=PALETTE["primary"],
            delay_ms=75,
        )
    with b3:
        render_finding_card(
            tag="Imbalanced Classification Note",
            title="Why Accuracy Alone Is Misleading",
            body=(
                f"Predicting <i>every</i> order On-Time achieves "
                f"<b>{dummy_acc*100:.2f}% accuracy</b> but catches <b>0% of late orders</b>. "
                f"Selection prioritizes <b>F1-score, Recall, ROC-AUC, and PR-AUC</b>."
            ),
            accent=PALETTE["warning"],
            delay_ms=150,
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # --- Random Forest Final KPI Cards (2 clean rows of 3) ---
    st.markdown(
        f'<div class="section-label">Final Model Metrics — {FINAL_MODEL_NAME} (Threshold = {thr:.2f})</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Accuracy",
            f"{acc:.6f}",
            f"{tn + tp:,} / {test_total:,} correct",
            accent=PALETTE["primary"],
            gradient=GRADIENTS["blue"],
            icon="🎯",
            badge=f"Dummy {dummy_acc:.3f}",
            delay_ms=0,
        )
    with k2:
        render_kpi_card(
            "Precision",
            f"{prec:.6f}",
            f"{tp:,} TP / {flagged_late:,} flagged",
            accent=PALETTE["secondary"],
            gradient=GRADIENTS["cyan"],
            icon="🔍",
            badge="Flagged late",
            delay_ms=65,
        )
    with k3:
        render_kpi_card(
            "Recall",
            f"{rec:.6f}",
            f"{tp:,} caught / {actual_late:,} late",
            accent=PALETTE["warning"],
            gradient=GRADIENTS["amber"],
            icon="📡",
            badge="Highest",
            delay_ms=130,
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    k4, k5, k6 = st.columns(3)
    with k4:
        render_kpi_card(
            "F1-Score",
            f"{f1:.6f}",
            "Balance of P & R",
            accent=PALETTE["purple"],
            gradient=GRADIENTS["purple"],
            icon="⚖️",
            badge="Highest",
            delay_ms=120,
        )
    with k5:
        render_kpi_card(
            "ROC-AUC",
            f"{roc_auc:.6f}",
            "Ranking separation",
            accent=PALETTE["ontime"],
            gradient=GRADIENTS["emerald"],
            icon="📈",
            badge="Highest",
            delay_ms=185,
        )
    with k6:
        render_kpi_card(
            "PR-AUC",
            f"{pr_auc:.6f}",
            f"Baseline: {late_rate:.4f}",
            accent=PALETTE["late"],
            gradient=GRADIENTS["rose"],
            icon="🚀",
            badge=f"{pr_auc / late_rate:.2f}× lift",
            delay_ms=250,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    # --- Confusion Matrix & Outcome Breakdown ---
    st.markdown(
        f'<div class="section-label">Confusion Matrix — {FINAL_MODEL_NAME} @ Threshold {thr:.2f}</div>',
        unsafe_allow_html=True,
    )

    cm_col, out_col = st.columns([1.05, 1.05])

    with cm_col:
        row_sums = FINAL_CM.sum(axis=1, keepdims=True)
        cm_pct = FINAL_CM / row_sums * 100.0
        labels_txt = [
            [
                f"<b>{tn:,}</b><br>{cm_pct[0, 0]:.1f}%<br>TN",
                f"<b>{fp:,}</b><br>{cm_pct[0, 1]:.1f}%<br>FP",
            ],
            [
                f"<b>{fn:,}</b><br>{cm_pct[1, 0]:.1f}%<br>FN",
                f"<b>{tp:,}</b><br>{cm_pct[1, 1]:.1f}%<br>TP",
            ],
        ]
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm_pct,
                x=["Pred: On-Time", "Pred: Late"],
                y=["Actual: On-Time", "Actual: Late"],
                colorscale=[[0.0, "#0F2942"], [0.45, "#1D4ED8"], [1.0, "#38BDF8"]],
                showscale=False,
                text=labels_txt,
                texttemplate="%{text}",
                textfont={"size": 12.5, "color": "#F8FAFC"},
                hovertemplate="%{y} / %{x}<br>Row Share: %{z:.2f}%<extra></extra>",
            )
        )
        style_fig(
            fig_cm,
            title="Confusion Matrix (Row-Normalized %)",
            height=360,
            x_title=f"{FINAL_MODEL_NAME} (t = {thr:.2f})",
            show_legend=False,
        )
        fig_cm.update_layout(margin={"r": 40})
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, width="stretch")
        render_chart_caption(
            "Exact matrix: [[15,533, 2,194], [771, 794]] — row % reflects class-wise accuracy for On-Time and Late orders."
        )

    with out_col:
        outcomes_df = pd.DataFrame(
            [
                ("FN", fn, PALETTE["late"], "False Negative — Missed late orders"),
                ("TP", tp, PALETTE["ontime"], "True Positive — Correctly flagged late"),
                ("FP", fp, PALETTE["warning"], "False Positive — On-time flagged late"),
                ("TN", tn, PALETTE["primary"], "True Negative — Correctly cleared on-time"),
            ],
            columns=["Outcome", "Orders", "Color", "Meaning"],
        )
        fig_out = go.Figure(
            go.Bar(
                x=outcomes_df["Orders"],
                y=outcomes_df["Outcome"],
                orientation="h",
                marker_color=outcomes_df["Color"],
                text=[f"{v:,} ({v/test_total*100:.1f}%)" for v in outcomes_df["Orders"]],
                textposition=["outside", "outside", "outside", "inside"],
                cliponaxis=False,
                insidetextfont={"color": "#FFFFFF", "size": 11.5},
                outsidetextfont={"color": "#E2E8F0", "size": 11.5},
                customdata=outcomes_df["Meaning"],
                hovertemplate="<b>%{customdata}</b><br>Orders: %{x:,}<extra></extra>",
            )
        )
        style_fig(
            fig_out,
            title="Classification Outcome Counts",
            height=360,
            x_title="Number of Test Orders",
            show_legend=False,
        )
        fig_out.update_xaxes(range=[0, tn * 1.18])
        fig_out.update_layout(margin={"l": 44, "r": 38})
        st.plotly_chart(fig_out, width="stretch")
        render_chart_caption(
            f"Flags {flagged_late:,} orders ({flagged_late/test_total*100:.1f}% of test set) to capture {rec*100:.1f}% of all late deliveries."
        )

    # --- Model Comparison Table (Direct from final_model_comparison.csv) ---
    st.markdown(
        '<div class="section-label">Model Comparison (from final_model_comparison.csv)</div>',
        unsafe_allow_html=True,
    )

    comp_sorted = comp_df.sort_values("F1 Score", ascending=False).reset_index(drop=True)
    comp_display = comp_sorted.copy()
    comp_display["Status"] = np.where(
        comp_display["Model"] == FINAL_MODEL_NAME, "Final Model", "Candidate"
    )
    comp_display = comp_display[
        [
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
    ]

    st.dataframe(
        comp_display.style.format(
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

    # --- Model Comparison Charts (all driven strictly by final_model_comparison.csv) ---
    short_labels = {
        "Random Forest": "Random<br>Forest",
        "Gradient Boosting": "Gradient<br>Boost",
        "Logistic Regression": "Logistic<br>Reg.",
        "Decision Tree": "Decision<br>Tree",
    }
    plain_labels = {
        "Random Forest": "Random Forest",
        "Gradient Boosting": "Gradient Boost.",
        "Logistic Regression": "Logistic Reg.",
        "Decision Tree": "Decision Tree",
    }
    x_names = [short_labels.get(m, m) for m in comp_sorted["Model"]]

    # Full-width grouped bar chart so all 4×4 bars & value labels breathe cleanly
    fig_metrics = go.Figure()
    for col_name, color in [
        ("ROC-AUC", PALETTE["ontime"]),
        ("PR-AUC", PALETTE["late"]),
        ("F1 Score", PALETTE["purple"]),
        ("Recall", PALETTE["warning"]),
    ]:
        fig_metrics.add_trace(
            go.Bar(
                x=x_names,
                y=comp_sorted[col_name],
                name=col_name,
                marker_color=color,
                text=[f"{v:.3f}" for v in comp_sorted[col_name]],
                textposition="outside",
                textfont={"size": 11},
                cliponaxis=False,
                hovertemplate=f"<b>%{{x}}</b><br>{col_name}: %{{y:.6f}}<extra></extra>",
            )
        )
    fig_metrics.update_layout(barmode="group", bargap=0.26, bargroupgap=0.08)
    style_fig(
        fig_metrics,
        title="Key Imbalance-Aware Metrics Across All 4 Models",
        height=370,
        y_title="Score",
    )
    fig_metrics.update_xaxes(tickangle=0)
    fig_metrics.update_yaxes(range=[0, 0.96])
    fig_metrics.update_layout(margin={"b": 100}, legend={"y": -0.24})
    st.plotly_chart(fig_metrics, width="stretch")
    render_chart_caption(
        "Random Forest leads on F1 Score (0.349), Recall (0.507), and ROC-AUC (0.777); Gradient Boosting slightly leads PR-AUC (0.292 vs 0.283)."
    )

    c1, c2 = st.columns(2)
    with c1:
        text_pos_map = {
            "Random Forest": "bottom center",
            "Gradient Boosting": "top center",
            "Logistic Regression": "bottom center",
            "Decision Tree": "top center",
        }
        fig_pr_scat = go.Figure()
        for _, row in comp_sorted.iterrows():
            m_name = row["Model"]
            is_final = m_name == FINAL_MODEL_NAME
            fig_pr_scat.add_trace(
                go.Scatter(
                    x=[float(row["Recall"])],
                    y=[float(row["Precision"])],
                    mode="markers+text",
                    name=plain_labels.get(m_name, m_name),
                    text=[plain_labels.get(m_name, m_name) + (" ★" if is_final else "")],
                    textposition=text_pos_map.get(m_name, "top center"),
                    textfont={"size": 10.5, "color": "#F8FAFC"},
                    marker={
                        "size": float(row["F1 Score"]) * 105 + 12,
                        "color": MODEL_COLORS.get(m_name, PALETTE["primary"]),
                        "line": {"color": "#F8FAFC" if is_final else "#0B1220", "width": 2.2 if is_final else 1.2},
                    },
                    hovertemplate=(
                        f"<b>{m_name}</b><br>"
                        f"Threshold: {float(row['Threshold']):.2f}<br>"
                        f"Recall: {float(row['Recall']):.6f}<br>"
                        f"Precision: {float(row['Precision']):.6f}<br>"
                        f"F1 Score: {float(row['F1 Score']):.6f}<extra></extra>"
                    ),
                )
            )
        style_fig(
            fig_pr_scat,
            title="Precision vs. Recall (size = F1 Score)",
            height=360,
            x_title="Recall",
            y_title="Precision",
        )
        fig_pr_scat.update_xaxes(range=[0.13, 0.64])
        fig_pr_scat.update_yaxes(range=[0.14, 0.36])
        fig_pr_scat.update_layout(margin={"b": 112}, legend={"y": -0.30, "font": {"size": 10}})
        st.plotly_chart(fig_pr_scat, width="stretch")
        render_chart_caption(
            "Larger bubbles indicate higher F1 Score. Random Forest achieves the strongest Recall–F1 balance."
        )

    with c2:
        fig_thr = go.Figure(
            go.Bar(
                x=x_names,
                y=comp_sorted["Threshold"],
                marker_color=[MODEL_COLORS.get(m, PALETTE["primary"]) for m in comp_sorted["Model"]],
                text=[f"{v:.2f}" for v in comp_sorted["Threshold"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Selected Threshold: %{y:.2f}<extra></extra>",
            )
        )
        style_fig(
            fig_thr,
            title="Decision Threshold by Model",
            height=360,
            y_title="Threshold",
            show_legend=False,
        )
        fig_thr.update_xaxes(tickangle=0)
        fig_thr.update_yaxes(range=[0, 0.98])
        st.plotly_chart(fig_thr, width="stretch")
        render_chart_caption(
            "Each model is evaluated at its reported operating decision threshold from final_model_comparison.csv."
        )

    fig_acc = go.Figure()
    fig_acc.add_trace(
        go.Bar(
            x=x_names,
            y=comp_sorted["Accuracy"],
            name="Accuracy",
            marker_color=PALETTE["primary"],
            text=[f"{v:.3f}" for v in comp_sorted["Accuracy"]],
            textposition="inside",
            textfont={"color": "#FFFFFF", "size": 11.5},
            hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.6f}<extra></extra>",
        )
    )
    fig_acc.add_trace(
        go.Bar(
            x=x_names,
            y=comp_sorted["F1 Score"],
            name="F1 Score",
            marker_color=PALETTE["purple"],
            text=[f"{v:.3f}" for v in comp_sorted["F1 Score"]],
            textposition="outside",
            textfont={"size": 11.5},
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>F1 Score: %{y:.6f}<extra></extra>",
        )
    )
    fig_acc.add_hline(
        y=dummy_acc,
        line_dash="dash",
        line_color=PALETTE["warning"],
        annotation_text=f"Always On-Time Dummy ({dummy_acc:.3f})",
        annotation_position="top left",
        annotation_yshift=6,
        annotation_font_color="#FCD34D",
    )
    fig_acc.update_layout(barmode="group", bargap=0.28)
    style_fig(
        fig_acc,
        title="Accuracy vs. F1 Score (Compared to Always On-Time Dummy Baseline)",
        height=340,
        y_title="Score",
    )
    fig_acc.update_xaxes(tickangle=0)
    fig_acc.update_yaxes(range=[0, 1.20])
    fig_acc.update_layout(margin={"b": 100}, legend={"y": -0.24})
    st.plotly_chart(fig_acc, width="stretch")

    # Download exact CSV source
    st.download_button(
        "⬇ Download final_model_comparison.csv",
        data=COMPARISON_CSV_PATH.read_bytes(),
        file_name="final_model_comparison.csv",
        mime="text/csv",
    )

    gb_pr = float(comp_df.loc[comp_df["Model"] == "Gradient Boosting", "PR-AUC"].iloc[0])
    render_insight(
        f"<b>Why {FINAL_MODEL_NAME} Was Chosen:</b> "
        f"Random Forest leads <b>3 key selection criteria</b> — <b>F1-score ({f1:.6f})</b>, "
        f"<b>Recall ({rec:.6f})</b>, and <b>ROC-AUC ({roc_auc:.6f})</b> — catching more than half "
        f"of all late deliveries (<b>{tp:,} of {actual_late:,}</b>) at threshold <b>{thr:.2f}</b>. "
        f"Gradient Boosting shows slightly higher raw Accuracy (0.873575), Precision (0.297310), "
        f"and PR-AUC ({gb_pr:.6f}), but misses more late deliveries (lower Recall: 0.409585).",
        kind="info",
    )

    with st.expander("📋 Data Source & Scope Transparency"):
        st.markdown(
            """
            - **Single source of truth:** All metrics, tables, and comparison charts on this page are loaded directly from `dashboard_app/final_model_comparison.csv` plus the verified Random Forest confusion matrix `[[15533, 2194], [771, 794]]` at threshold `0.39`.
            - **No mixed experiments:** Only summary evaluation metrics from `final_model_comparison.csv` and the verified Random Forest confusion matrix are displayed on this page. Interactive threshold sliders, ROC/PR curve arrays, and feature-importance plots are omitted because those per-order prediction arrays are not part of the summary CSV.
            - **Sidebar filters:** Pages 1–3 respond dynamically to sidebar filters; this page always displays the fixed held-out model comparison results.
            """
        )
