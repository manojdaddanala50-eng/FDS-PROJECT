"""Page 1: Executive Overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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


def render(df: pd.DataFrame, qstats: dict) -> None:
    if df.empty:
        render_page_header(
            kicker="Analytics · Executive Summary",
            title="Executive Overview",
            description="Consolidated fulfillment analytics across the ML-aligned Brazilian Olist e-commerce cohort.",
            pills=[("0 ORDERS", "amber", "amber")],
        )
        st.warning("No orders match the current sidebar filters. Try broadening or resetting filters.")
        return

    total_orders = len(df)
    late_orders = int(df["is_late"].sum())
    ontime_orders = total_orders - late_orders
    late_pct = (late_orders / total_orders) * 100.0
    ontime_pct = 100.0 - late_pct

    render_page_header(
        kicker="Analytics · Executive Summary",
        title="Executive Overview",
        description="Consolidated delivery analytics across the ML-aligned Brazilian Olist e-commerce cohort (2016–2018).",
        pills=[
            (f"ON-TIME  {ontime_orders:,}", "teal", "green"),
            (f"LATE  {late_orders:,}", "rose", ""),
            (f"COHORT · {total_orders:,} orders", "amber", "amber"),
        ],
    )

    # StockVision-style 2×2 Hero KPI Grid (the 4 core project metrics)
    h1, h2 = st.columns(2)
    with h1:
        render_kpi_card(
            "Total Eligible Orders",
            f"{total_orders:,}",
            f"{qstats['date_min']} to {qstats['date_max']}"
            if total_orders == qstats["eligible_orders"]
            else f"Filtered from {qstats['eligible_orders']:,} cohort",
            accent=PALETTE["primary"],
            gradient=GRADIENTS["blue"],
            icon="📦",
            badge="100% unique" if total_orders == qstats["eligible_orders"] else f"{total_orders / qstats['eligible_orders'] * 100:.1f}% share",
            hero=True,
            delay_ms=0,
        )
    with h2:
        render_kpi_card(
            "On-Time / Early Orders",
            f"{ontime_orders:,}",
            "Delivered on or before estimated SLA",
            accent=PALETTE["ontime"],
            gradient=GRADIENTS["emerald"],
            icon="✅",
            badge=f"{ontime_pct:.2f}% share",
            hero=True,
            delay_ms=60,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    h3, h4 = st.columns(2)
    with h3:
        render_kpi_card(
            "Late Orders",
            f"{late_orders:,}",
            "Actual delivery > estimated timestamp",
            accent=PALETTE["late"],
            gradient=GRADIENTS["rose"],
            icon="⏰",
            badge="Target = 1",
            hero=True,
            delay_ms=120,
        )
    with h4:
        render_kpi_card(
            "Late Delivery Rate",
            f"{late_pct:.2f}%",
            "Share of delivered orders arriving late",
            accent=PALETTE["secondary"],
            gradient=GRADIENTS["cyan"],
            icon="📈",
            badge="Core KPI" if late_pct >= 5 else "Below 5%",
            hero=True,
            delay_ms=180,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    # KPI Row 2 — Operational & Business Impact
    avg_actual = df["actual_delivery_days"].mean()
    avg_est = df["estimated_delivery_days"].mean()
    late_review = df.loc[df["is_late"] == 1, "avg_review_score"].mean()
    ontime_review = df.loc[df["is_late"] == 0, "avg_review_score"].mean()
    rev_drop = ontime_review - late_review if pd.notna(late_review) and pd.notna(ontime_review) else 0.0
    total_gmv = df["total_order_value"].sum()
    late_gmv = df.loc[df["is_late"] == 1, "total_order_value"].sum()
    late_days_avg = df.loc[df["is_late"] == 1, "delay_vs_estimated_days"].mean()

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card(
            "Avg Delivery Time",
            f"{avg_actual:.1f} days",
            f"Promised: {avg_est:.1f}d",
            accent=PALETTE["secondary"],
            gradient=GRADIENTS["cyan"],
            icon="🚚",
            badge=f"Δ {avg_actual - avg_est:+.1f}d",
            delay_ms=160,
        )
    with s2:
        if pd.notna(late_review) and pd.notna(ontime_review):
            rev_sub = f"On-time: {ontime_review:.2f}★"
            rev_badge = f"−{rev_drop:.2f}★ drop"
        elif pd.notna(late_review):
            rev_sub = "No on-time reviews"
            rev_badge = "Late only"
        elif pd.notna(ontime_review):
            rev_sub = f"On-time: {ontime_review:.2f}★"
            rev_badge = "No late"
        else:
            rev_sub = "No reviews"
            rev_badge = "N/A"
        render_kpi_card(
            "Late Review Score",
            f"{late_review:.2f} / 5" if pd.notna(late_review) else "N/A",
            rev_sub,
            accent=PALETTE["purple"],
            gradient=GRADIENTS["purple"],
            icon="⭐",
            badge=rev_badge,
            delay_ms=210,
        )
    with s3:
        render_kpi_card(
            "Order Value (GMV)",
            f"R$ {total_gmv / 1e6:.2f}M" if total_gmv >= 1e6 else f"R$ {total_gmv:,.0f}",
            "Items + freight",
            accent=PALETTE["primary"],
            gradient=GRADIENTS["blue"],
            icon="💰",
            badge=f"Late R$ {late_gmv / 1e6:.2f}M" if late_gmv >= 1e6 else f"Late R$ {late_gmv / 1e3:,.0f}K",
            delay_ms=260,
        )
    with s4:
        render_kpi_card(
            "Avg Delay (Late)",
            f"{late_days_avg:.1f} days" if pd.notna(late_days_avg) else "N/A",
            "Past estimate",
            accent=PALETTE["warning"],
            gradient=GRADIENTS["amber"],
            icon="📉",
            badge="Late only",
            delay_ms=310,
        )

    # Monthly aggregation (used for Findings + Charts)
    monthly = (
        df.groupby("purchase_year_month", as_index=False)
        .agg(total_orders=("order_id", "count"), late_orders=("is_late", "sum"))
        .sort_values("purchase_year_month")
    )
    monthly["ontime_orders"] = monthly["total_orders"] - monthly["late_orders"]
    monthly["late_pct"] = (monthly["late_orders"] / monthly["total_orders"]) * 100.0

    # --- Key Project Findings (3 automatically generated data-driven insights) ---
    st.markdown('<div class="section-label">Key Project Findings (Auto-Generated from Active Selection)</div>', unsafe_allow_html=True)

    # Finding 1: Peak late month (ignore tiny months <20 when larger months exist)
    valid_months = monthly[monthly["total_orders"] >= 20]
    tiny_months = monthly[monthly["total_orders"] < 20]
    if valid_months.empty:
        valid_months = monthly
    peak_m = valid_months.loc[valid_months["late_pct"].idxmax()]
    best_m = valid_months.loc[valid_months["late_pct"].idxmin()]

    if len(valid_months) == 1:
        f1_title = f"{peak_m['purchase_year_month']}: {peak_m['late_pct']:.2f}% Late"
        f1_body = (
            f"Single eligible month selected — <b>{int(peak_m['late_orders']):,}</b> of "
            f"<b>{int(peak_m['total_orders']):,}</b> orders arrived past their estimated delivery timestamp."
        )
    else:
        f1_title = f"Peak Delays Hit in {peak_m['purchase_year_month']}"
        f1_body = (
            f"Late delivery spiked to <b>{peak_m['late_pct']:.2f}%</b> "
            f"({int(peak_m['late_orders']):,} of {int(peak_m['total_orders']):,} orders), "
            f"compared to a low of <b>{best_m['late_pct']:.2f}%</b> in {best_m['purchase_year_month']}."
        )

    # Finding 2: Worst customer state (with clean single-state handling & grammar)
    state_agg = df.groupby("customer_state", as_index=False).agg(
        orders=("order_id", "count"), late=("is_late", "sum")
    )
    state_agg["late_pct"] = state_agg["late"] / state_agg["orders"] * 100.0
    min_st = 50 if total_orders >= 5000 else 1
    state_elig = state_agg[state_agg["orders"] >= min_st]
    if state_elig.empty:
        state_elig = state_agg
    worst_st = state_elig.loc[state_elig["late_pct"].idxmax()]
    if len(state_agg) == 1:
        f2_title = f"Selected State: {worst_st['customer_state']}"
        f2_body = (
            f"Customer state <b>{worst_st['customer_state']}</b> recorded "
            f"<b>{worst_st['late_pct']:.2f}%</b> late delivery "
            f"({int(worst_st['late']):,} late of {int(worst_st['orders']):,} orders) "
            f"in the active filter selection."
        )
    else:
        sp_note = ""
        if "SP" in state_agg["customer_state"].values and worst_st["customer_state"] != "SP":
            sp_rate = float(state_agg.loc[state_agg["customer_state"] == "SP", "late_pct"].iloc[0])
            sp_note = f" vs. <b>{sp_rate:.2f}%</b> in SP"
        f2_title = f"{worst_st['customer_state']} Leads Late Delivery Risk"
        f2_body = (
            f"Customer state <b>{worst_st['customer_state']}</b> recorded "
            f"<b>{worst_st['late_pct']:.2f}%</b> late delivery ({int(worst_st['late']):,} late of "
            f"{int(worst_st['orders']):,} orders){sp_note}, highlighting regional fulfillment risk."
        )

    # Finding 3: Review score & revenue impact (fully NaN-safe)
    share_gmv_late = (late_gmv / total_gmv * 100.0) if total_gmv > 0 else 0.0
    delay_phrase = (
        f" with an average delay of <b>{late_days_avg:.1f} days</b>."
        if pd.notna(late_days_avg)
        else "."
    )
    if pd.notna(late_review) and pd.notna(ontime_review):
        f3_title = f"−{rev_drop:.2f}★ Review Drop on Late Orders"
        f3_body = (
            f"Late orders average <b>{late_review:.2f}★</b> vs. <b>{ontime_review:.2f}★</b> on-time "
            f"and represent <b>R$ {late_gmv/1e6:.2f}M</b> ({share_gmv_late:.1f}% of GMV){delay_phrase}"
        )
    elif pd.notna(late_review):
        f3_title = f"Late Orders Average {late_review:.2f}★"
        f3_body = (
            f"Late orders account for <b>R$ {late_gmv/1e6:.2f}M</b> ({share_gmv_late:.1f}% of GMV)"
            f"{delay_phrase} (No on-time reviews in selection.)"
        )
    else:
        f3_title = "Late Order Revenue Exposure"
        f3_body = (
            f"Late orders represent <b>R$ {late_gmv/1e6:.2f}M</b> ({share_gmv_late:.1f}% of GMV)"
            f"{delay_phrase}"
            if late_orders > 0
            else "No late deliveries recorded in the active filter selection."
        )

    f1, f2, f3 = st.columns(3)
    with f1:
        render_finding_card(
            tag="Finding 01 · Temporal Surge",
            title=f1_title,
            body=f1_body,
            accent=PALETTE["late"],
            delay_ms=0,
        )
    with f2:
        render_finding_card(
            tag="Finding 02 · Regional Hotspots",
            title=f2_title,
            body=f2_body,
            accent=PALETTE["warning"],
            delay_ms=80,
        )
    with f3:
        render_finding_card(
            tag="Finding 03 · Customer & Revenue Impact",
            title=f3_title,
            body=f3_body,
            accent=PALETTE["purple"],
            delay_ms=160,
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # --- Monthly Delivery Trends (Dual-axis) + On-Time vs Late Donut ---
    show_tiny_months = False
    has_tiny_months = (not tiny_months.empty) and (len(monthly[monthly["total_orders"] >= 20]) > 0)
    if has_tiny_months:
        show_tiny_months = st.checkbox(
            "Include tiny months (<20 orders) in monthly late-rate line",
            value=False,
            key="ov_show_tiny_months",
        )
    trend_df = monthly if (show_tiny_months or not has_tiny_months) else monthly[monthly["total_orders"] >= 20]

    left, right = st.columns([1.95, 1.05])

    with left:
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(
                x=trend_df["purchase_year_month"],
                y=trend_df["ontime_orders"],
                name="On-Time",
                marker_color=PALETTE["ontime"],
                marker_line_width=0,
                opacity=0.88,
                hovertemplate="<b>%{x}</b><br>On-Time: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Bar(
                x=trend_df["purchase_year_month"],
                y=trend_df["late_orders"],
                name="Late",
                marker_color=PALETTE["late"],
                marker_line_width=0,
                hovertemplate="<b>%{x}</b><br>Late: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["purchase_year_month"],
                y=trend_df["late_pct"],
                name="Late Rate (%)",
                mode="lines+markers",
                line={"color": PALETTE["warning"], "width": 2.8},
                marker={"size": 7, "color": PALETTE["warning"], "line": {"color": "#0B1220", "width": 1.2}},
                hovertemplate="<b>%{x}</b><br>Late Rate: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        # Highlight peak late rate point
        fig_trend.add_annotation(
            x=peak_m["purchase_year_month"],
            y=peak_m["late_pct"],
            yref="y2",
            text=f"Peak {peak_m['late_pct']:.1f}%",
            showarrow=True,
            arrowhead=2,
            arrowcolor=PALETTE["warning"],
            font={"size": 10.5, "color": "#FDE68A"},
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor=PALETTE["warning"],
            borderwidth=1,
            ax=0,
            ay=-28,
        )
        fig_trend.update_layout(barmode="stack")
        style_fig(
            fig_trend,
            title="Monthly Delivery Volume & Late Rate (%)",
            height=400,
            x_title="Purchase Month",
        )
        max_late_line = float(trend_df["late_pct"].max()) if not trend_df.empty else 0.0
        y2_top = max(5.0, float(np.ceil((max_late_line * 1.22) / 5.0) * 5.0))
        fig_trend.update_yaxes(title_text="Orders", secondary_y=False, gridcolor=PALETTE["grid"], rangemode="tozero")
        fig_trend.update_yaxes(
            title_text="Late Rate (%)",
            secondary_y=True,
            showgrid=False,
            range=[0, y2_top],
            dtick=5 if y2_top <= 35 else 20,
            ticksuffix="%",
            tickfont={"color": "#FCD34D"},
            title_font={"color": "#FCD34D"},
        )
        st.plotly_chart(fig_trend, width="stretch")
        if has_tiny_months and not show_tiny_months:
            hidden_txt = ", ".join(
                f"{r['purchase_year_month']} ({int(r['total_orders'])} order{'s' if r['total_orders'] != 1 else ''})"
                for _, r in tiny_months.iterrows()
            )
            render_chart_caption(
                f"Tiny-sample months hidden from trend chart to prevent axis distortion: {hidden_txt}. All orders remain included in KPIs."
            )
        else:
            render_chart_caption(
                "Stacked bars track monthly order volume while the amber line highlights the exact monthly late delivery percentage."
            )

    with right:
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["On-Time", "Late"],
                    values=[ontime_orders, late_orders],
                    hole=0.64,
                    marker={
                        "colors": [PALETTE["ontime"], PALETTE["late"]],
                        "line": {"color": "#111C31", "width": 3},
                    },
                    textinfo="percent",
                    textfont={"size": 13, "color": "#FFFFFF"},
                    hovertemplate="<b>%{label}</b><br>Orders: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        style_fig(fig_donut, title="On-Time vs. Late", height=400, show_legend=True)
        fig_donut.add_annotation(
            text=f"<b>{late_pct:.2f}%</b><br><span style='font-size:11px;color:#94A3B8'>Late Rate</span>",
            x=0.5,
            y=0.5,
            font={"size": 21, "color": PALETTE["heading"]},
            showarrow=False,
        )
        st.plotly_chart(fig_donut, width="stretch")
        render_chart_caption(
            f"Target class split: {late_orders:,} late vs. {ontime_orders:,} on-time orders."
        )

    # --- Review score comparison & Executive Recommendations ---
    b1, b2 = st.columns([1.3, 1.0])

    with b1:
        rev_valid = df.dropna(subset=["avg_review_score"]).copy()
        if not rev_valid.empty:
            rev_valid["score_bucket"] = rev_valid["avg_review_score"].round().clip(1, 5).astype(int)
            score_dist = (
                rev_valid.groupby(["delivery_status", "score_bucket"], as_index=False)
                .size()
                .rename(columns={"size": "orders"})
            )
            totals = score_dist.groupby("delivery_status")["orders"].transform("sum")
            score_dist["pct"] = score_dist["orders"] / totals * 100.0

            fig_rev = go.Figure()
            for status, color in [("On-Time", PALETTE["ontime"]), ("Late", PALETTE["late"])]:
                sub = score_dist[score_dist["delivery_status"] == status].sort_values("score_bucket")
                fig_rev.add_trace(
                    go.Bar(
                        x=[f"{s} ★" for s in sub["score_bucket"]],
                        y=sub["pct"],
                        name=status,
                        marker_color=color,
                        hovertemplate="<b>%{x} (" + status + ")</b><br>Share: %{y:.1f}%<extra></extra>",
                    )
                )
            fig_rev.update_layout(barmode="group")
            style_fig(
                fig_rev,
                title="Review Score Distribution: On-Time vs. Late",
                height=330,
                x_title="Order Review Score",
                y_title="Share (%)",
            )
            fig_rev.update_yaxes(ticksuffix="%")
            st.plotly_chart(fig_rev, width="stretch")
            render_chart_caption(
                "Late deliveries cluster heavily at 1★ reviews, directly quantifying customer dissatisfaction risk."
            )

    with b2:
        render_finding_card(
            tag="Strategic Recommendations",
            title="3 Priority Actions to Reduce Late Deliveries",
            body=(
                "<b>1. Recalibrate promised SLAs:</b> Add region- and season-aware buffer days during "
                "high-volume peaks (e.g., Black Friday &amp; Q1 surges).<br>"
                "<b>2. Flag high-risk orders at approval:</b> Score orders using predicted probability "
                "to prioritize early dispatch and proactive customer alerts.<br>"
                "<b>3. Target regional corridors:</b> Audit long-haul seller→customer routes with "
                "consistently high delay rates before expanding next-day promises."
            ),
            accent=PALETTE["secondary"],
        )
        render_insight(
            f"<b>Late Definition Note:</b> Because <code>order_estimated_delivery_date</code> is stored "
            f"at <code>00:00:00</code> in Olist, exact timestamp comparison yields "
            f"<b>{qstats['late_rate_pct']:.2f}%</b> late on the full 96,456-order cohort "
            f"(vs. {qstats['late_rate_date_only_pct']:.2f}% using calendar dates only).",
            kind="note",
        )

    # One-click Executive Summary Report Export (lazy generation)
    def _build_summary_md() -> bytes:
        late_rev_txt = f"{late_review:.2f} / 5" if pd.notna(late_review) else "N/A"
        on_rev_txt = f"{ontime_review:.2f} / 5" if pd.notna(ontime_review) else "N/A"
        delay_txt = f"{late_days_avg:.1f} days" if pd.notna(late_days_avg) else "N/A"
        md = (
            "# Olist Late Delivery — Executive Summary\n\n"
            f"- **Eligible Orders:** {total_orders:,}\n"
            f"- **Late Orders:** {late_orders:,} ({late_pct:.2f}%)\n"
            f"- **On-Time Orders:** {ontime_orders:,} ({ontime_pct:.2f}%)\n"
            f"- **Avg Delivery Time:** {avg_actual:.1f} days (promised: {avg_est:.1f} days)\n"
            f"- **Avg Delay (Late Orders):** {delay_txt}\n"
            f"- **Review Score Impact:** Late {late_rev_txt} vs. On-Time {on_rev_txt}\n"
            f"- **Order Value (GMV):** R$ {total_gmv:,.2f} (Late GMV: R$ {late_gmv:,.2f})\n\n"
            "## Key Project Findings\n"
            f"1. **{f1_title}** — {f1_body.replace('<b>', '**').replace('</b>', '**')}\n"
            f"2. **{f2_title}** — {f2_body.replace('<b>', '**').replace('</b>', '**')}\n"
            f"3. **{f3_title}** — {f3_body.replace('<b>', '**').replace('</b>', '**')}\n"
        )
        return md.encode("utf-8")

    st.download_button(
        label="⬇ Download Executive Summary (.md)",
        data=_build_summary_md,
        file_name="olist_executive_summary.md",
        mime="text/markdown",
    )

    # Collapsible cohort reconciliation audit
    with st.expander("📋 Data Integrity & Cohort Reconciliation (Full Dataset)"):
        audit_df = pd.DataFrame(
            [
                ("Raw orders in olist_orders_dataset.csv", f"{qstats['total_raw_orders']:,}", "Starting table"),
                ("Excluded: non-delivered statuses", f"−{qstats['excluded_non_delivered']:,}", "shipped, canceled, unavailable, etc."),
                ("Delivered orders", f"{qstats['delivered_raw_orders']:,}", "order_status == 'delivered'"),
                (
                    "Excluded: missing required timestamps",
                    f"−{qstats['excluded_missing_timestamps']:,}",
                    f"{qstats['missing_approved_in_delivered']} no approval, {qstats['missing_actual_delivery_in_delivered']} no actual delivery, {qstats['missing_estimated_delivery_in_delivered']} no estimate",
                ),
                ("ML-aligned eligible cohort", f"{qstats['eligible_orders']:,}", "100% unique order_id (0 duplicates)"),
                ("Geolocation exact duplicates removed", f"{qstats['geo_exact_duplicates_removed']:,}", "Before median centroid aggregation"),
                ("Geolocation out-of-Brazil outliers removed", f"{qstats['geo_outliers_removed']:,}", "Outside lat [-34, 6], lng [-74, -34]"),
                (
                    "Anomalous timestamps flagged (stage charts)",
                    f"{qstats['carrier_before_approved_count']:,} / {qstats['cust_before_carrier_count']:,}",
                    "carrier < approved / customer < carrier",
                ),
            ],
            columns=["Integrity Check", "Count", "Notes"],
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)
