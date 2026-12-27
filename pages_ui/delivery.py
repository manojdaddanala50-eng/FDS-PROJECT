"""Page 2: Delivery Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from styles import (
    PALETTE,
    render_chart_caption,
    render_finding_card,
    render_insight,
    render_page_header,
    style_fig,
)


def _state_summary(df: pd.DataFrame, col: str, min_orders: int) -> pd.DataFrame:
    agg = df.groupby(col, as_index=False).agg(
        orders=("order_id", "count"),
        late_orders=("is_late", "sum"),
        avg_delivery_days=("actual_delivery_days", "mean"),
        avg_est_days=("estimated_delivery_days", "mean"),
    )
    agg["late_pct"] = agg["late_orders"] / agg["orders"] * 100.0
    return agg[agg["orders"] >= min_orders].sort_values("late_pct", ascending=False)


def render(df: pd.DataFrame, qstats: dict) -> None:
    render_page_header(
        kicker="Analytics · Operational Diagnostics",
        title="Delivery Analysis",
        description=(
            "Diagnose seasonal spikes, state bottlenecks, route corridors, seller handover "
            "vs. carrier transit delays, and early-to-late distributions."
        ),
        pills=[
            (f"ORDERS  {len(df):,}", "blue", "cyan"),
            (f"LATE  {df['is_late'].mean()*100:.2f}%" if not df.empty else "0 ORDERS", "rose" if not df.empty else "amber", ""),
        ],
    )

    if df.empty:
        st.warning("No orders match the current sidebar filters. Try broadening or resetting filters.")
        return

    overall_late = df["is_late"].mean() * 100.0

    # --- 1) Monthly Late Delivery Rate ---
    monthly = (
        df.groupby("purchase_year_month", as_index=False)
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_actual_days=("actual_delivery_days", "mean"),
        )
        .sort_values("purchase_year_month")
    )
    monthly["late_pct"] = monthly["late_orders"] / monthly["orders"] * 100.0

    tiny_months_del = monthly[monthly["orders"] < 20]
    has_tiny_del = (not tiny_months_del.empty) and (len(monthly[monthly["orders"] >= 20]) > 0)
    show_tiny_del = False
    if has_tiny_del:
        show_tiny_del = st.checkbox(
            "Include tiny months (<20 orders) in monthly late-rate trend",
            value=False,
            key="del_show_tiny_months",
        )
    monthly_plot = monthly if (show_tiny_del or not has_tiny_del) else monthly[monthly["orders"] >= 20]

    fig_m = go.Figure()
    fig_m.add_trace(
        go.Scatter(
            x=monthly_plot["purchase_year_month"],
            y=monthly_plot["late_pct"],
            mode="lines+markers",
            name="Monthly Late Rate (%)",
            fill="tozeroy",
            fillcolor="rgba(244, 63, 94, 0.14)",
            line={"color": PALETTE["late"], "width": 2.8},
            marker={"size": 7, "color": PALETTE["late"], "line": {"color": "#0B1220", "width": 1.2}},
            customdata=np.stack([monthly_plot["orders"], monthly_plot["late_orders"], monthly_plot["avg_actual_days"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Late Rate: %{y:.2f}%<br>"
                "Late / Total: %{customdata[1]:,.0f} / %{customdata[0]:,.0f}<br>"
                "Avg Delivery: %{customdata[2]:.1f} days<extra></extra>"
            ),
        )
    )
    fig_m.add_hline(
        y=overall_late,
        line_dash="dash",
        line_color=PALETTE["secondary"],
        annotation_text=f"Cohort Avg: {overall_late:.2f}%",
        annotation_position="top left",
        annotation_yshift=6,
        annotation_font_color="#7DD3FC",
    )
    style_fig(
        fig_m,
        title="Monthly Late Delivery Rate (%)",
        height=350,
        x_title="Purchase Month",
        y_title="Late Rate (%)",
        show_legend=False,
    )
    m_max = float(monthly_plot["late_pct"].max()) if not monthly_plot.empty else 0.0
    m_top = max(5.0, float(np.ceil((max(m_max, overall_late) * 1.22) / 5.0) * 5.0))
    fig_m.update_yaxes(ticksuffix="%", range=[0, m_top])
    st.plotly_chart(fig_m, width="stretch")
    if has_tiny_del and not show_tiny_del:
        hidden_txt = ", ".join(
            f"{r['purchase_year_month']} ({int(r['orders'])} order{'s' if r['orders'] != 1 else ''})"
            for _, r in tiny_months_del.iterrows()
        )
        render_chart_caption(
            f"Tiny-sample months excluded from trend line to prevent axis distortion: {hidden_txt}. Compare remaining months against the dashed cohort average."
        )
    else:
        render_chart_caption("Compare each month against the dashed cohort average to distinguish chronic delays from seasonal surges.")

    # --- 2) Top 10 Worst Customer States & Best/Worst Seller States ---
    st.markdown('<div class="section-label">State-Level Performance Rankings</div>', unsafe_allow_html=True)
    min_orders = st.slider(
        "Minimum orders per state for fair ranking (reduces small-sample noise)",
        min_value=1,
        max_value=500,
        value=100 if len(df) >= 5000 else 10,
        step=10,
    )

    cust_state_df = _state_summary(df, "customer_state", min_orders)
    sell_state_df = _state_summary(df, "primary_seller_state", min_orders)

    c1, c2 = st.columns(2)

    with c1:
        top10_worst_cust = cust_state_df.head(10).sort_values("late_pct", ascending=True)
        if top10_worst_cust.empty:
            st.info("No customer states meet the minimum order threshold.")
        else:
            fig_cw = go.Figure(
                go.Bar(
                    x=top10_worst_cust["late_pct"],
                    y=top10_worst_cust["customer_state"],
                    orientation="h",
                    marker={
                        "color": top10_worst_cust["late_pct"],
                        "colorscale": [[0, "#F59E0B"], [1, "#F43F5E"]],
                    },
                    text=[f"{v:.1f}%" for v in top10_worst_cust["late_pct"]],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack(
                        [top10_worst_cust["orders"], top10_worst_cust["late_orders"], top10_worst_cust["avg_delivery_days"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>Customer State: %{y}</b><br>"
                        "Late Rate: %{x:.2f}%<br>"
                        "Late / Total: %{customdata[1]:,.0f} / %{customdata[0]:,.0f}<br>"
                        "Avg Delivery: %{customdata[2]:.1f} days<extra></extra>"
                    ),
                )
            )
            style_fig(
                fig_cw,
                title="Top 10 Worst Customer States",
                height=390,
                x_title="Late Rate (%)",
                show_legend=False,
            )
            fig_cw.update_xaxes(ticksuffix="%", range=[0, top10_worst_cust["late_pct"].max() * 1.24])
            st.plotly_chart(fig_cw, width="stretch")
            render_chart_caption("Northeast and North states show higher late rates due to long-haul distances from Southeast fulfillment hubs.")

    with c2:
        if len(sell_state_df) >= 2:
            n_each = min(5, max(1, len(sell_state_df) // 2))
            worst_s = sell_state_df.head(n_each).assign(group="Worst")
            best_s = sell_state_df.tail(n_each).assign(group="Best")
            sb_plot = pd.concat([best_s, worst_s]).drop_duplicates(subset=["primary_seller_state"])
            sb_plot = sb_plot.sort_values("late_pct", ascending=True)
            colors = [PALETTE["ontime"] if g == "Best" else PALETTE["late"] for g in sb_plot["group"]]

            fig_sw = go.Figure(
                go.Bar(
                    x=sb_plot["late_pct"],
                    y=sb_plot["primary_seller_state"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:.1f}%" for v in sb_plot["late_pct"]],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack(
                        [sb_plot["orders"], sb_plot["late_orders"], sb_plot["avg_delivery_days"], sb_plot["group"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>Seller State: %{y} (%{customdata[3]})</b><br>"
                        "Late Rate: %{x:.2f}%<br>"
                        "Late / Total: %{customdata[1]:,.0f} / %{customdata[0]:,.0f}<br>"
                        "Avg Delivery: %{customdata[2]:.1f} days<extra></extra>"
                    ),
                )
            )
            style_fig(
                fig_sw,
                title="Best vs. Worst Seller States",
                height=390,
                x_title="Late Rate (%)",
                show_legend=False,
            )
            fig_sw.update_xaxes(ticksuffix="%", range=[0, sb_plot["late_pct"].max() * 1.28])
            fig_sw.update_layout(margin={"r": 44})
            st.plotly_chart(fig_sw, width="stretch")
            render_chart_caption("Green bars highlight top-performing seller states; coral bars flag states needing SLA or dispatch audits.")
        else:
            st.info("Not enough seller states meet the minimum order threshold for a best-vs-worst comparison.")

    # --- 3) Delivery Performance Heatmap ---
    st.markdown('<div class="section-label">Delivery Performance Heatmap</div>', unsafe_allow_html=True)

    hm_mode = st.radio(
        "Heatmap View",
        options=["Top 12 Customer States × Month", "Purchase Month × Weekday"],
        horizontal=True,
    )

    if hm_mode == "Top 12 Customer States × Month":
        top_states = df["customer_state"].value_counts().head(12).index.tolist()
        hm_src = df[df["customer_state"].isin(top_states)]
        piv_rate = (
            hm_src.pivot_table(index="customer_state", columns="purchase_month", values="is_late", aggfunc="mean") * 100.0
        )
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        piv_rate = piv_rate.rename(columns=month_names)
        # Order rows by overall late rate descending
        row_order = hm_src.groupby("customer_state")["is_late"].mean().sort_values(ascending=False).index.tolist()
        piv_rate = piv_rate.reindex(row_order)
        hm_title = "Late Delivery Rate (%) — Top 12 Customer States × Month"
    else:
        dow_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        piv_rate = (
            df.pivot_table(index="purchase_dayofweek", columns="purchase_month", values="is_late", aggfunc="mean") * 100.0
        )
        piv_rate = piv_rate.rename(index=dow_names, columns=month_names)
        hm_title = "Late Delivery Rate (%) — Purchase Weekday × Month"

    fig_hm = go.Figure(
        go.Heatmap(
            z=piv_rate.values,
            x=list(piv_rate.columns),
            y=list(piv_rate.index),
            colorscale=[[0.0, "#0F2942"], [0.35, "#0284C7"], [0.68, "#F59E0B"], [1.0, "#F43F5E"]],
            text=np.where(np.isnan(piv_rate.values), "", np.round(piv_rate.values, 1)),
            texttemplate="%{text}",
            textfont={"size": 10.5, "color": "#F8FAFC"},
            colorbar={"title": "Late %", "ticksuffix": "%"},
            hovertemplate="<b>%{y} · %{x}</b><br>Late Rate: %{z:.2f}%<extra></extra>",
        )
    )
    style_fig(fig_hm, title=hm_title, height=400, x_title="Purchase Month", show_legend=False)
    fig_hm.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_hm, width="stretch")
    render_chart_caption("Hotter amber/coral cells reveal acute seasonal-regional bottlenecks where carrier capacity or SLA buffers broke down.")

    # --- 4) Seller Handover vs. Transit Delay Analysis ---
    st.markdown('<div class="section-label">Seller Handover vs. Carrier Transit Delay</div>', unsafe_allow_html=True)

    valid_stage = df[
        (df["approval_hours"] >= 0)
        & (df["handover_days"] >= 0)
        & (df["transit_days"] >= 0)
        & df["order_delivered_carrier_date"].notna()
    ].copy()
    valid_stage["approval_days"] = valid_stage["approval_hours"] / 24.0
    excluded_stage = len(df) - len(valid_stage)

    t1, t2 = st.columns([1.15, 1.0])

    with t1:
        stage_summary = valid_stage.groupby("delivery_status", as_index=False).agg(
            approval=("approval_days", "mean"),
            handover=("handover_days", "mean"),
            transit=("transit_days", "mean"),
        )
        fig_stage = go.Figure()
        for col_name, label, color in [
            ("approval", "Approval", PALETTE["secondary"]),
            ("handover", "Seller Handover", PALETTE["warning"]),
            ("transit", "Carrier Transit", PALETTE["purple"]),
        ]:
            fig_stage.add_trace(
                go.Bar(
                    x=stage_summary["delivery_status"],
                    y=stage_summary[col_name],
                    name=label,
                    marker_color=color,
                    text=[f"{v:.2f}d" for v in stage_summary[col_name]],
                    textposition="inside",
                    hovertemplate="<b>%{x}</b><br>" + label + ": %{y:.2f} days<extra></extra>",
                )
            )
        fig_stage.update_layout(barmode="stack")
        style_fig(
            fig_stage,
            title="Avg Stage Duration: On-Time vs. Late",
            height=360,
            y_title="Average Days",
        )
        st.plotly_chart(fig_stage, width="stretch")

    with t2:
        # Compare Handover vs Transit ratio inside Late orders + box/stats
        late_st = valid_stage[valid_stage["is_late"] == 1]
        ontime_st = valid_stage[valid_stage["is_late"] == 0]
        if not late_st.empty and not ontime_st.empty:
            app_diff = float(late_st["approval_days"].mean() - ontime_st["approval_days"].mean())
            hand_diff = float(late_st["handover_days"].mean() - ontime_st["handover_days"].mean())
            tran_diff = float(late_st["transit_days"].mean() - ontime_st["transit_days"].mean())
            diffs = [app_diff, hand_diff, tran_diff]
            y_lo = min(0.0, min(diffs)) * 1.28 if min(diffs) < 0 else 0.0
            y_hi = max(0.5, max(diffs)) * 1.28 if max(diffs) > 0 else 0.5
            shipped_late_pct = float(valid_stage.loc[valid_stage["is_late"] == 1, "seller_shipped_late"].mean() * 100.0)
            shipped_late_ontime = float(valid_stage.loc[valid_stage["is_late"] == 0, "seller_shipped_late"].mean() * 100.0)

            fig_diff = go.Figure(
                go.Bar(
                    x=["Approval", "Handover", "Transit"],
                    y=diffs,
                    marker_color=[PALETTE["secondary"], PALETTE["warning"], PALETTE["late"]],
                    text=[f"{d:+.2f}d" for d in diffs],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            style_fig(
                fig_diff,
                title="Extra Delay on Late Orders",
                height=360,
                y_title="Late − On-Time (Days)",
                show_legend=False,
            )
            fig_diff.update_yaxes(range=[y_lo, y_hi])
            st.plotly_chart(fig_diff, width="stretch")

    if not late_st.empty and not ontime_st.empty:
        render_insight(
            f"<b>Handover vs. Transit Driver:</b> Late orders spend <b>+{tran_diff:.1f} extra days in carrier transit</b> "
            f"compared to <b>+{hand_diff:.1f} extra days in seller handover</b>. However, "
            f"<b>{shipped_late_pct:.1f}%</b> of late orders missed the seller's shipping limit date "
            f"(vs. {shipped_late_ontime:.1f}% of on-time orders). "
            f"<span style='color:#FDE68A;'>({excluded_stage:,} orders with missing/negative stage timestamps excluded only from stage charts.)</span>",
            kind="info",
        )

    # --- 5) Early vs. Late Delivery Distribution ---
    st.markdown('<div class="section-label">Early vs. Late Delivery Distribution</div>', unsafe_allow_html=True)

    e1, e2 = st.columns([1.45, 1.0])

    with e1:
        delay_clipped = df["delay_vs_estimated_days"].clip(-30, 30)
        fig_delay = go.Figure()
        fig_delay.add_trace(
            go.Histogram(
                x=delay_clipped[df["is_late"] == 0],
                name="On-Time (Early)",
                nbinsx=35,
                marker_color=PALETTE["ontime"],
                opacity=0.82,
            )
        )
        fig_delay.add_trace(
            go.Histogram(
                x=delay_clipped[df["is_late"] == 1],
                name="Late (Delayed)",
                nbinsx=35,
                marker_color=PALETTE["late"],
                opacity=0.88,
            )
        )
        fig_delay.add_vline(
            x=0,
            line_dash="dash",
            line_color="#F8FAFC",
            annotation_text="Estimated SLA (0d)",
            annotation_position="top right",
            annotation_xshift=8,
            annotation_font_color="#F8FAFC",
        )
        fig_delay.update_layout(barmode="overlay")
        style_fig(
            fig_delay,
            title="Days Early (−) vs. Days Late (+)",
            height=350,
            x_title="Actual − Estimated (days, clipped ±30)",
            y_title="Orders",
        )
        st.plotly_chart(fig_delay, width="stretch")

    with e2:
        buckets = pd.cut(
            df["delay_vs_estimated_days"],
            bins=[-1000, -14, -7, 0, 7, 14, 1000],
            labels=[">14d Early", "7–14d Early", "0–7d Early", "0–7d Late", "7–14d Late", ">14d Late"],
        )
        b_df = buckets.value_counts().reindex(
            [">14d Early", "7–14d Early", "0–7d Early", "0–7d Late", "7–14d Late", ">14d Late"]
        ).fillna(0).astype(int).reset_index()
        b_df.columns = ["Bucket", "Orders"]
        b_df["Share %"] = b_df["Orders"] / len(df) * 100.0
        st.dataframe(
            b_df.style.format({"Orders": "{:,}", "Share %": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )
        median_delay = float(df["delay_vs_estimated_days"].median())
        late_only_delays = df.loc[df["is_late"] == 1, "delay_vs_estimated_days"]
        if len(late_only_delays) > 0:
            takeaway_body = (
                f"Median delivery arrives <b>{abs(median_delay):.1f} days "
                f"{'early' if median_delay <= 0 else 'late'}</b>, yet long-tail late failures push "
                f"the average late delay to <b>{late_only_delays.mean():.1f} days</b>."
            )
        else:
            takeaway_body = (
                f"Median delivery arrives <b>{abs(median_delay):.1f} days early</b>. "
                f"No late deliveries in the current filter selection."
            )
        render_finding_card(
            tag="Operational Takeaway",
            title="Conservative Promises Mask Tail Delays" if len(late_only_delays) > 0 else "All Filtered Orders Arrived On Time",
            body=takeaway_body,
            accent=PALETTE["primary"],
        )

    # --- 6) Route Corridor & Seller-Level Drill-Down ---
    st.markdown('<div class="section-label">Route Corridors &amp; Seller-Level Risk</div>', unsafe_allow_html=True)

    cor_df = (
        df.assign(route=df["primary_seller_state"] + " → " + df["customer_state"])
        .groupby("route", as_index=False)
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_days=("actual_delivery_days", "mean"),
        )
    )
    cor_df["late_pct"] = cor_df["late_orders"] / cor_df["orders"] * 100.0
    cor_top = cor_df.sort_values(["late_orders", "orders"], ascending=False).head(15)

    r1, r2 = st.columns([1.05, 1.05])
    with r1:
        cor_plot = cor_top.sort_values("late_orders", ascending=True)
        fig_cor = go.Figure(
            go.Bar(
                x=cor_plot["late_orders"],
                y=cor_plot["route"],
                orientation="h",
                marker={
                    "color": cor_plot["late_pct"],
                    "colorscale": [[0.0, "#3B82F6"], [0.5, "#F59E0B"], [1.0, "#F43F5E"]],
                    "showscale": False,
                },
                text=[f"{int(l):,} ({p:.1f}%)" for l, p in zip(cor_plot["late_orders"], cor_plot["late_pct"])],
                textposition="auto",
                insidetextfont={"color": "#FFFFFF", "size": 10.5},
                outsidetextfont={"color": "#E2E8F0", "size": 10.5},
                customdata=np.stack([cor_plot["orders"], cor_plot["late_pct"], cor_plot["avg_days"]], axis=-1),
                hovertemplate=(
                    "<b>Route %{y}</b><br>"
                    "Late Orders: %{x:,}<br>"
                    "Total Orders: %{customdata[0]:,.0f}<br>"
                    "Late Rate: %{customdata[1]:.2f}%<br>"
                    "Avg Delivery: %{customdata[2]:.1f} days<extra></extra>"
                ),
            )
        )
        style_fig(
            fig_cor,
            title="Top 15 Corridors by Late Orders",
            height=470,
            x_title="Late Orders",
            show_legend=False,
        )
        fig_cor.update_yaxes(type="category", automargin=True)
        fig_cor.update_layout(margin={"b": 62, "r": 36, "t": 54})
        st.plotly_chart(fig_cor, width="stretch")
        render_chart_caption("Ranking by actual late-order count isolates the corridors generating the largest operational impact. Bar color reflects Late % (blue → amber → coral).")

    with r2:
        st.dataframe(
            cor_top.rename(
                columns={
                    "route": "Route",
                    "orders": "Orders",
                    "late_orders": "Late",
                    "late_pct": "Late %",
                    "avg_days": "Avg d",
                }
            ).style.format({"Orders": "{:,}", "Late": "{:,}", "Late %": "{:.1f}%", "Avg d": "{:.1f}"}),
            width="stretch",
            hide_index=True,
            height=470,
        )

    with st.expander("🏪 Seller-Level Risk Drill-Down (Top 20 Worst & Highest-Volume Sellers)"):
        min_seller_orders = st.slider(
            "Minimum orders per seller",
            min_value=5,
            max_value=200,
            value=30 if len(df) >= 10000 else 5,
            step=5,
            key="del_min_seller_orders",
        )
        sel_df = df.groupby(["primary_seller_id", "primary_seller_city", "primary_seller_state"], as_index=False).agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_delivery_days=("actual_delivery_days", "mean"),
        )
        sel_df["late_pct"] = sel_df["late_orders"] / sel_df["orders"] * 100.0
        sel_df["seller_short"] = sel_df["primary_seller_id"].str[:8] + "…"
        sel_elig = sel_df[sel_df["orders"] >= min_seller_orders]
        if sel_elig.empty:
            st.info("No sellers meet the selected minimum order threshold.")
        else:
            t_worst, t_vol = st.tabs(["Top 20 Worst Sellers (Late %)", "Top 20 Highest-Volume Sellers"])
            cols_show = ["seller_short", "primary_seller_city", "primary_seller_state", "orders", "late_orders", "late_pct", "avg_delivery_days"]
            rename_map = {
                "seller_short": "Seller ID",
                "primary_seller_city": "City",
                "primary_seller_state": "State",
                "orders": "Orders",
                "late_orders": "Late",
                "late_pct": "Late %",
                "avg_delivery_days": "Avg Days",
            }
            fmt_map = {"Orders": "{:,}", "Late": "{:,}", "Late %": "{:.2f}%", "Avg Days": "{:.1f}"}
            with t_worst:
                st.dataframe(
                    sel_elig.sort_values(["late_pct", "late_orders"], ascending=False).head(20)[cols_show]
                    .rename(columns=rename_map).style.format(fmt_map),
                    width="stretch",
                    hide_index=True,
                )
            with t_vol:
                st.dataframe(
                    sel_elig.sort_values("orders", ascending=False).head(20)[cols_show]
                    .rename(columns=rename_map).style.format(fmt_map),
                    width="stretch",
                    hide_index=True,
                )

    with st.expander("📄 Complete Customer & Seller State Rankings Table"):
        tab_c, tab_s = st.tabs(["Customer States", "Seller States"])
        with tab_c:
            st.dataframe(
                cust_state_df.rename(
                    columns={
                        "customer_state": "Customer State",
                        "orders": "Orders",
                        "late_orders": "Late Orders",
                        "late_pct": "Late %",
                        "avg_delivery_days": "Avg Actual Days",
                        "avg_est_days": "Avg Est Days",
                    }
                ).style.format({"Late %": "{:.2f}%", "Avg Actual Days": "{:.1f}", "Avg Est Days": "{:.1f}"}),
                width="stretch",
                hide_index=True,
            )
        with tab_s:
            st.dataframe(
                sell_state_df.rename(
                    columns={
                        "primary_seller_state": "Seller State",
                        "orders": "Orders",
                        "late_orders": "Late Orders",
                        "late_pct": "Late %",
                        "avg_delivery_days": "Avg Actual Days",
                        "avg_est_days": "Avg Est Days",
                    }
                ).style.format({"Late %": "{:.2f}%", "Avg Actual Days": "{:.1f}", "Avg Est Days": "{:.1f}"}),
                width="stretch",
                hide_index=True,
            )
