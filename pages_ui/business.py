"""Page 3: Business Insights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import DATA_DIR
from styles import (
    PALETTE,
    render_chart_caption,
    render_finding_card,
    render_insight,
    render_page_header,
    style_fig,
)


@st.cache_data(show_spinner=False)
def _load_review_theme_flags() -> pd.DataFrame:
    """Load Portuguese review theme flags (CSV locally, compact Parquet in cloud)."""
    from data_loader import APP_DIR

    csv_path = DATA_DIR / "olist_order_reviews_dataset.csv"
    parquet_path = APP_DIR / "data" / "review_themes.parquet"
    if not csv_path.exists() and parquet_path.exists():
        return pd.read_parquet(parquet_path)

    rev = pd.read_csv(
        csv_path,
        usecols=["order_id", "review_comment_message"],
    )
    rev["msg"] = rev["review_comment_message"].fillna("").str.lower().str.strip()
    non_empty = rev[rev["msg"] != ""].copy()
    agg = non_empty.groupby("order_id", as_index=False)["msg"].agg(" ".join)

    themes = {
        "Delay / Late (atraso)": r"atras",
        "Not Received (não recebi)": r"não\s*receb|nao\s*receb|não\s*cheg|nao\s*cheg",
        "Took Too Long (demora)": r"demor",
        "Product Issue (defeito)": r"defeit|quebrad|errad|diferent",
        "Fast / Early (antes do prazo)": r"antes\s*do\s*prazo|chegou\s*antes|super\s*r[aá]pid",
        "Praise (recomendo / ótimo)": r"recomendo|[oó]timo|excelente|perfeit",
    }
    out = pd.DataFrame({"order_id": agg["order_id"]})
    for label, pattern in themes.items():
        out[label] = agg["msg"].str.contains(pattern, regex=True).astype(int)
    return out


def _safe_axis_max(values, mult: float = 1.28, fallback: float = 5.0) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return fallback
    mx = float(arr.max())
    return mx * mult if mx > 0 else fallback


def _binned_stats(df: pd.DataFrame, col: str, bins: list[float], labels: list[str]) -> pd.DataFrame:
    cat = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    tmp = pd.DataFrame(
        {
            "bin": cat,
            "is_late": df["is_late"],
            "actual_days": df["actual_delivery_days"],
            "delay_days": df["delay_vs_estimated_days"],
        }
    ).dropna(subset=["bin"])
    agg = tmp.groupby("bin", observed=False, as_index=False).agg(
        orders=("is_late", "count"),
        late_orders=("is_late", "sum"),
        avg_days=("actual_days", "mean"),
        avg_delay_late=("delay_days", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
    )
    agg["late_pct"] = np.where(agg["orders"] > 0, agg["late_orders"] / agg["orders"] * 100.0, np.nan)
    return agg


def render(df: pd.DataFrame, qstats: dict) -> None:
    render_page_header(
        kicker="Analytics · Commercial & Geographic Drivers",
        title="Business Insights",
        description=(
            "Explore top product categories, sales vs. late-rate trade-offs, freight cost vs. "
            "delivery delay, review themes, and Brazil-wide geographical risk."
        ),
        pills=[
            (f"CATEGORIES  {df['primary_category'].nunique()}" if not df.empty else "0 ORDERS", "teal", "green"),
            (f"STATES  {df['customer_state'].nunique()}" if not df.empty else "0 STATES", "blue", "cyan"),
        ],
    )

    if df.empty:
        st.warning("No orders match the current sidebar filters. Try broadening or resetting filters.")
        return

    # --- 1) Top 10 Product Categories & Sales vs. Late Delivery Rate ---
    st.markdown('<div class="section-label">Product Category Performance &amp; Sales Risk</div>', unsafe_allow_html=True)

    ctl1, ctl2 = st.columns([1.4, 1.0])
    with ctl1:
        min_cat_orders = st.slider(
            "Minimum orders per product category",
            min_value=10,
            max_value=1000,
            value=250 if len(df) >= 10000 else 20,
            step=10,
        )
    with ctl2:
        rank_by = st.radio(
            "Rank Top 10 Categories by",
            options=["Late Rate (%)", "Total Sales (R$)"],
            horizontal=True,
        )

    cat_df = df.groupby("primary_category", as_index=False).agg(
        orders=("order_id", "count"),
        late_orders=("is_late", "sum"),
        total_sales=("total_price", "sum"),
        avg_price=("total_price", "mean"),
        avg_freight=("total_freight", "mean"),
        avg_delivery_days=("actual_delivery_days", "mean"),
    )
    cat_df["late_pct"] = cat_df["late_orders"] / cat_df["orders"] * 100.0
    cat_filtered = cat_df[cat_df["orders"] >= min_cat_orders].copy()

    c1, c2 = st.columns(2)
    with c1:
        if cat_filtered.empty:
            st.info("No product categories meet the selected minimum order threshold.")
        else:
            sort_col = "late_pct" if rank_by == "Late Rate (%)" else "total_sales"
            top10 = cat_filtered.sort_values(sort_col, ascending=False).head(10).sort_values(sort_col, ascending=True)
            top10["short_cat"] = top10["primary_category"].apply(
                lambda s: s if len(s) <= 22 else s[:20].rstrip() + "…"
            )
            x_vals = top10["late_pct"] if sort_col == "late_pct" else top10["total_sales"] / 1e3
            txt_vals = (
                [f"{v:.1f}%" for v in x_vals]
                if sort_col == "late_pct"
                else [f"R$ {v:,.0f}K" for v in x_vals]
            )
            bar_color = PALETTE["late"] if sort_col == "late_pct" else PALETTE["primary"]
            fig_cat = go.Figure(
                go.Bar(
                    x=x_vals,
                    y=top10["short_cat"],
                    orientation="h",
                    marker_color=bar_color,
                    text=txt_vals,
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack(
                        [top10["primary_category"], top10["orders"], top10["late_pct"], top10["total_sales"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Orders: %{customdata[1]:,.0f}<br>"
                        "Late Rate: %{customdata[2]:.2f}%<br>"
                        "Total Sales: R$ %{customdata[3]:,.0f}<extra></extra>"
                    ),
                )
            )
            style_fig(
                fig_cat,
                title=f"Top 10 Categories by {rank_by}",
                height=420,
                x_title="Late Rate (%)" if sort_col == "late_pct" else "Sales (R$ K)",
                show_legend=False,
            )
            if sort_col == "late_pct":
                fig_cat.update_xaxes(ticksuffix="%", range=[0, _safe_axis_max(x_vals, 1.32, 5.0)])
            else:
                fig_cat.update_xaxes(range=[0, _safe_axis_max(x_vals, 1.38, 10.0)])
            fig_cat.update_layout(margin={"r": 46})
            st.plotly_chart(fig_cat, width="stretch")
            render_chart_caption("Switch ranking metric above to compare highest-risk categories against highest-revenue categories.")

    with c2:
        if not cat_filtered.empty:
            med_sales = float(cat_filtered["total_sales"].median())
            med_late = float(cat_filtered["late_pct"].median())
            fig_scat = px.scatter(
                cat_filtered,
                x="total_sales",
                y="late_pct",
                size="orders",
                color="avg_freight",
                hover_name="primary_category",
                color_continuous_scale="Plasma",
                labels={
                    "total_sales": "Total Sales (R$)",
                    "late_pct": "Late Rate (%)",
                    "orders": "Orders",
                    "avg_freight": "Avg Freight (R$)",
                },
            )
            fig_scat.update_traces(marker={"opacity": 0.86, "line": {"width": 0.8, "color": "#0B1220"}})
            fig_scat.add_hline(y=med_late, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            fig_scat.add_vline(x=med_sales, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            style_fig(
                fig_scat,
                title="Sales vs. Late Rate (size = orders)",
                height=420,
                x_title="Total Category Sales (R$)",
                y_title="Late Rate (%)",
                show_legend=False,
            )
            fig_scat.update_yaxes(ticksuffix="%")
            st.plotly_chart(fig_scat, width="stretch")
            render_chart_caption("Top-right quadrant highlights high-sales, high-delay categories offering the highest ROI for SLA improvements.")

    # --- 2) Freight Cost vs. Delivery Delay Analysis ---
    st.markdown('<div class="section-label">Freight Cost, Price &amp; Delivery Delay</div>', unsafe_allow_html=True)

    f1, f2 = st.columns([1.08, 1.0])

    with f1:
        freight_stats = _binned_stats(
            df,
            "total_freight",
            bins=[0, 12, 18, 25, 40, 70, 10000],
            labels=["≤R$12", "R$12–18", "R$18–25", "R$25–40", "R$40–70", ">R$70"],
        )
        fig_fr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_fr.add_trace(
            go.Bar(
                x=freight_stats["bin"].astype(str),
                y=freight_stats["late_pct"],
                name="Late Rate (%)",
                marker_color=PALETTE["warning"],
                text=[f"{v:.1f}%" if pd.notna(v) else "" for v in freight_stats["late_pct"]],
                textposition="inside",
                insidetextanchor="start",
                textangle=0,
                textfont={"color": "#0B1220", "size": 10.5},
                customdata=freight_stats["orders"],
                hovertemplate="<b>Freight %{x}</b><br>Late Rate: %{y:.2f}%<br>Orders: %{customdata:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_fr.add_trace(
            go.Scatter(
                x=freight_stats["bin"].astype(str),
                y=freight_stats["avg_days"],
                name="Avg Delivery Days",
                mode="lines+markers",
                line={"color": PALETTE["secondary"], "width": 2.6},
                marker={"size": 8, "color": PALETTE["secondary"], "line": {"color": "#0B1220", "width": 1}},
                hovertemplate="<b>Freight %{x}</b><br>Avg Delivery: %{y:.1f} days<extra></extra>",
            ),
            secondary_y=True,
        )
        style_fig(fig_fr, title="Freight Cost vs. Late Rate & Delay", height=360)
        fig_fr.update_xaxes(type="category", range=[-0.6, len(freight_stats) - 0.4])
        fr_y2_max = _safe_axis_max(freight_stats["avg_days"], 1.25, 10.0)
        fr_y2_top = float(np.ceil(fr_y2_max / 5.0) * 5.0)
        fig_fr.update_yaxes(
            title_text="Late Rate (%)",
            secondary_y=False,
            ticksuffix="%",
            range=[0, _safe_axis_max(freight_stats["late_pct"], 1.28, 5.0)],
        )
        fig_fr.update_yaxes(
            title_text="Avg Days",
            secondary_y=True,
            showgrid=False,
            range=[0, fr_y2_top],
            dtick=5 if fr_y2_top <= 35 else 10,
            tickfont={"color": "#7DD3FC"},
            title_font={"color": "#7DD3FC"},
        )
        fig_fr.update_layout(margin={"l": 46, "r": 46})
        st.plotly_chart(fig_fr, width="stretch")
        render_chart_caption("Higher freight costs strongly reflect heavier/bulkier or long-distance shipments, correlating with longer delivery durations.")

    with f2:
        price_stats = _binned_stats(
            df,
            "total_price",
            bins=[0, 50, 100, 150, 250, 500, 100000],
            labels=["≤R$50", "R$50–100", "R$100–150", "R$150–250", "R$250–500", ">R$500"],
        )
        fig_pr = go.Figure(
            go.Bar(
                x=price_stats["bin"].astype(str),
                y=price_stats["late_pct"],
                marker_color=PALETTE["primary"],
                text=[f"{v:.1f}%" if pd.notna(v) else "" for v in price_stats["late_pct"]],
                textposition="outside",
                cliponaxis=False,
                customdata=price_stats["orders"],
                hovertemplate="<b>Price %{x}</b><br>Late Rate: %{y:.2f}%<br>Orders: %{customdata:,}<extra></extra>",
            )
        )
        style_fig(fig_pr, title="Late Rate by Order Price Tier", height=360, y_title="Late Rate (%)", show_legend=False)
        fig_pr.update_xaxes(type="category", range=[-0.6, len(price_stats) - 0.4])
        fig_pr.update_yaxes(ticksuffix="%", range=[0, _safe_axis_max(price_stats["late_pct"], 1.26, 5.0)])
        fig_pr.update_layout(margin={"l": 46, "r": 40})
        st.plotly_chart(fig_pr, width="stretch")
        render_chart_caption("High-value orders can still suffer delays — prioritizing them for tracking alerts protects key revenue.")

    # --- 3) Customer Satisfaction & Payment Analysis ---
    st.markdown('<div class="section-label">Customer Satisfaction &amp; Payment Methods</div>', unsafe_allow_html=True)

    s1, s2 = st.columns(2)

    with s1:
        rev_valid = df.dropna(subset=["avg_review_score"]).copy()
        if not rev_valid.empty:
            rev_valid["score_bucket"] = rev_valid["avg_review_score"].round().clip(1, 5).astype(int)
            sat = rev_valid.groupby("score_bucket", as_index=False).agg(
                orders=("order_id", "count"),
                late_orders=("is_late", "sum"),
                comment_rate=("has_review_comment", "mean"),
            )
            sat["late_pct"] = sat["late_orders"] / sat["orders"] * 100.0
            sat["comment_pct"] = sat["comment_rate"] * 100.0

            fig_sat = go.Figure(
                go.Bar(
                    x=[f"{s} ★" for s in sat["score_bucket"]],
                    y=sat["late_pct"],
                    marker={
                        "color": sat["late_pct"],
                        "colorscale": [[0, PALETTE["ontime"]], [0.45, PALETTE["warning"]], [1, PALETTE["late"]]],
                    },
                    text=[f"{v:.1f}%" for v in sat["late_pct"]],
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack([sat["orders"], sat["comment_pct"]], axis=-1),
                    hovertemplate=(
                        "<b>%{x} Reviews</b><br>"
                        "Late Order Share: %{y:.2f}%<br>"
                        "Total Orders: %{customdata[0]:,.0f}<br>"
                        "Written Comment Rate: %{customdata[1]:.1f}%<extra></extra>"
                    ),
                )
            )
            style_fig(
                fig_sat,
                title="Late Delivery Share by Review Score",
                height=350,
                x_title="Customer Review Score",
                y_title="% Delivered Late",
                show_legend=False,
            )
            fig_sat.update_yaxes(ticksuffix="%", range=[0, _safe_axis_max(sat["late_pct"], 1.25, 5.0)])
            st.plotly_chart(fig_sat, width="stretch")
            render_chart_caption("Orders rated 1★ exhibit a dramatically higher late delivery share than 4★–5★ orders.")

    with s2:
        pay_df = (
            df.groupby("primary_payment_type", as_index=False)
            .agg(
                orders=("order_id", "count"),
                late_orders=("is_late", "sum"),
                avg_payment=("total_payment_value", "mean"),
                avg_installments=("max_installments", "mean"),
            )
            .sort_values("orders", ascending=False)
        )
        pay_df["late_pct"] = pay_df["late_orders"] / pay_df["orders"] * 100.0
        pay_excluded = pay_df[pay_df["orders"] < 10]
        pay_plot = pay_df[pay_df["orders"] >= 10]
        if pay_plot.empty:
            pay_plot = pay_df
            pay_excluded = pay_df.iloc[0:0]
        fig_pay = make_subplots(specs=[[{"secondary_y": True}]])
        fig_pay.add_trace(
            go.Bar(
                x=pay_plot["primary_payment_type"],
                y=pay_plot["orders"],
                name="Orders",
                marker_color=PALETTE["primary"],
                hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_pay.add_trace(
            go.Scatter(
                x=pay_plot["primary_payment_type"],
                y=pay_plot["late_pct"],
                name="Late Rate (%)",
                mode="lines+markers",
                line={"color": PALETTE["late"], "width": 2.6},
                marker={"size": 9, "color": PALETTE["late"]},
                hovertemplate="<b>%{x}</b><br>Late Rate: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        style_fig(fig_pay, title="Payment Method: Volume & Late %", height=350)
        fig_pay.update_yaxes(title_text="Orders", secondary_y=False, rangemode="tozero")
        fig_pay.update_yaxes(
            title_text="Late Rate (%)",
            secondary_y=True,
            showgrid=False,
            range=[0, _safe_axis_max(pay_plot["late_pct"], 1.30, 5.0)],
            ticksuffix="%",
            tickfont={"color": "#FDA4AF"},
        )
        st.plotly_chart(fig_pay, width="stretch")
        if not pay_excluded.empty:
            excl_n = int(pay_excluded["orders"].sum())
            excl_lbl = ", ".join(pay_excluded["primary_payment_type"].tolist())
            render_chart_caption(
                f"Multi-payment orders use their highest-value primary method. Tiny group excluded from chart axis: {excl_lbl} ({excl_n} order{'s' if excl_n != 1 else ''}; still included in KPIs)."
            )
        else:
            render_chart_caption("Multi-payment orders use their highest-value primary method to prevent double-counting.")

    # --- 4) Brazil Geographical Visualization ---
    st.markdown('<div class="section-label">Brazil Geographical Risk Map</div>', unsafe_allow_html=True)

    loc1, loc2 = st.columns([1.35, 1.0])

    with loc1:
        geo_df = df.dropna(subset=["customer_lat", "customer_lng"]).copy()
        state_map = geo_df.groupby("customer_state", as_index=False).agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_days=("actual_delivery_days", "mean"),
            lat=("customer_lat", "median"),
            lng=("customer_lng", "median"),
        )
        state_map["late_pct"] = state_map["late_orders"] / state_map["orders"] * 100.0

        fig_map = px.scatter_geo(
            state_map,
            lat="lat",
            lon="lng",
            size="orders",
            color="late_pct",
            hover_name="customer_state",
            hover_data={
                "orders": ":,",
                "late_orders": ":,",
                "late_pct": ":.2f",
                "avg_days": ":.1f",
                "lat": False,
                "lng": False,
            },
            size_max=44,
            color_continuous_scale=[[0.0, "#10B981"], [0.45, "#F59E0B"], [1.0, "#F43F5E"]],
            scope="south america",
            labels={"late_pct": "Late %", "orders": "Orders", "avg_days": "Avg Days"},
        )
        fig_map.update_traces(
            marker={"opacity": 0.9, "line": {"width": 1.2, "color": "#0B1220"}},
        )
        fig_map.update_geos(
            center={"lat": -14.2, "lon": -51.9},
            lataxis_range=[-34.5, 6.0],
            lonaxis_range=[-75.0, -33.0],
            bgcolor="rgba(0,0,0,0)",
            showland=True,
            landcolor="#16243F",
            showcountries=True,
            countrycolor="#334155",
            showcoastlines=True,
            coastlinecolor="#475569",
            showocean=True,
            oceancolor="#0B1220",
        )
        style_fig(
            fig_map,
            title="Customer States Map (Late %)",
            height=440,
            show_legend=False,
        )
        st.plotly_chart(fig_map, width="stretch")

    with loc2:
        dist_stats = _binned_stats(
            df,
            "distance_km",
            bins=[0, 100, 300, 600, 1000, 2000, 6000],
            labels=["≤100 km", "100–300", "300–600", "600–1k", "1k–2k", ">2k km"],
        )
        fig_dist = go.Figure(
            go.Bar(
                x=dist_stats["bin"].astype(str),
                y=dist_stats["late_pct"],
                marker_color=PALETTE["purple"],
                text=[f"{v:.1f}%" if pd.notna(v) else "" for v in dist_stats["late_pct"]],
                textposition="outside",
                cliponaxis=False,
                customdata=dist_stats["orders"],
                hovertemplate="<b>Distance %{x}</b><br>Late Rate: %{y:.2f}%<br>Orders: %{customdata:,}<extra></extra>",
            )
        )
        style_fig(fig_dist, title="Late Rate by Distance", height=265, y_title="Late %", show_legend=False)
        fig_dist.update_yaxes(ticksuffix="%", range=[0, _safe_axis_max(dist_stats["late_pct"], 1.28, 5.0)])
        st.plotly_chart(fig_dist, width="stretch")

        route_df = (
            df.assign(route_type=np.where(df["is_same_state"] == 1, "Intra-State", "Inter-State"))
            .groupby("route_type", as_index=False)
            .agg(orders=("order_id", "count"), late_orders=("is_late", "sum"), avg_days=("actual_delivery_days", "mean"))
        )
        route_df["late_pct"] = route_df["late_orders"] / route_df["orders"] * 100.0
        st.dataframe(
            route_df.rename(
                columns={"route_type": "Route", "orders": "Orders", "late_orders": "Late", "late_pct": "Late %", "avg_days": "Avg Days"}
            ).style.format({"Orders": "{:,}", "Late": "{:,}", "Late %": "{:.2f}%", "Avg Days": "{:.1f}"}),
            width="stretch",
            hide_index=True,
        )

    render_finding_card(
        tag="Commercial Recommendations",
        title="Convert Analytics Into Lower Late Rates & Higher Ratings",
        body=(
            "<b>1. Focus on high-sales / high-risk categories:</b> Prioritize SLA buffer tuning and seller audits for categories in the top-right quadrant above.<br>"
            "<b>2. Proactive alerts on long-haul orders (&gt;1,000 km):</b> Automated mid-transit updates mitigate 1★ surprise reviews when delays exceed expectations.<br>"
            "<b>3. Regional warehouse expansion:</b> Positioning fast-moving SKUs closer to Northeast/North hubs addresses the sharpest distance-driven delay gap."
        ),
        accent=PALETTE["ontime"],
    )

    # --- 5) Review Comment Theme Analysis (Portuguese NLP Keywords) ---
    st.markdown('<div class="section-label">Review Comment Themes (Portuguese NLP Keywords)</div>', unsafe_allow_html=True)
    theme_flags = _load_review_theme_flags()
    rev_joined = df[["order_id", "is_late"]].merge(theme_flags, on="order_id", how="inner")
    theme_cols = [c for c in theme_flags.columns if c != "order_id"]
    if len(rev_joined) >= 10 and (rev_joined["is_late"] == 1).any() and (rev_joined["is_late"] == 0).any():
        late_sub = rev_joined[rev_joined["is_late"] == 1]
        ontime_sub = rev_joined[rev_joined["is_late"] == 0]
        rows = []
        for col in theme_cols:
            rows.append(
                {
                    "Theme": col,
                    "Late %": float(late_sub[col].mean() * 100.0),
                    "On-Time %": float(ontime_sub[col].mean() * 100.0),
                    "Late Mentions": int(late_sub[col].sum()),
                    "On-Time Mentions": int(ontime_sub[col].sum()),
                }
            )
        t_df = pd.DataFrame(rows)
        fig_nlp = go.Figure()
        fig_nlp.add_trace(
            go.Bar(
                x=t_df["Theme"],
                y=t_df["On-Time %"],
                name="On-Time Comments",
                marker_color=PALETTE["ontime"],
                text=[f"{v:.1f}%" for v in t_df["On-Time %"]],
                textposition="outside",
                cliponaxis=False,
                customdata=t_df["On-Time Mentions"],
                hovertemplate="<b>%{x} (On-Time)</b><br>Share: %{y:.1f}%<br>Orders: %{customdata:,}<extra></extra>",
            )
        )
        fig_nlp.add_trace(
            go.Bar(
                x=t_df["Theme"],
                y=t_df["Late %"],
                name="Late Comments",
                marker_color=PALETTE["late"],
                text=[f"{v:.1f}%" for v in t_df["Late %"]],
                textposition="outside",
                cliponaxis=False,
                customdata=t_df["Late Mentions"],
                hovertemplate="<b>%{x} (Late)</b><br>Share: %{y:.1f}%<br>Orders: %{customdata:,}<extra></extra>",
            )
        )
        fig_nlp.update_layout(barmode="group")
        style_fig(
            fig_nlp,
            title=f"Keyword Mention Share Among Commented Orders (n = {len(rev_joined):,})",
            height=360,
            y_title="% of Commented Orders",
        )
        fig_nlp.update_yaxes(ticksuffix="%", range=[0, _safe_axis_max(np.concatenate([t_df["Late %"], t_df["On-Time %"]]), 1.25, 10.0)])
        fig_nlp.update_xaxes(tickangle=-12)
        st.plotly_chart(fig_nlp, width="stretch")
        render_chart_caption("Derived directly from Portuguese review comments (1 row per order). Delay and non-receipt keywords surge sharply on late orders.")
    else:
        st.info("Not enough commented late and on-time orders in the active selection to compare review themes.")

    with st.expander("🏙️ Top 25 Customer Cities & Category Table Export"):
        tab_city, tab_cat = st.tabs(["Top 25 Cities", "All Eligible Categories"])
        with tab_city:
            city_df = (
                df.groupby(["customer_city", "customer_state"], as_index=False)
                .agg(
                    orders=("order_id", "count"),
                    late_orders=("is_late", "sum"),
                    avg_delivery_days=("actual_delivery_days", "mean"),
                    avg_freight=("total_freight", "mean"),
                )
                .sort_values("orders", ascending=False)
                .head(25)
            )
            city_df["late_pct"] = city_df["late_orders"] / city_df["orders"] * 100.0
            st.dataframe(
                city_df.rename(
                    columns={
                        "customer_city": "City", "customer_state": "State", "orders": "Orders",
                        "late_orders": "Late Orders", "late_pct": "Late %",
                        "avg_delivery_days": "Avg Days", "avg_freight": "Avg Freight (R$)",
                    }
                ).style.format({"Late %": "{:.2f}%", "Avg Days": "{:.1f}", "Avg Freight (R$)": "R$ {:.2f}"}),
                width="stretch",
                hide_index=True,
            )
        with tab_cat:
            cat_out = cat_filtered.sort_values("late_pct", ascending=False)
            st.dataframe(
                cat_out.rename(
                    columns={
                        "primary_category": "Category", "orders": "Orders", "late_orders": "Late",
                        "late_pct": "Late %", "total_sales": "Sales (R$)", "avg_price": "Avg Price (R$)",
                        "avg_freight": "Avg Freight (R$)", "avg_delivery_days": "Avg Days",
                    }
                ).style.format(
                    {
                        "Late %": "{:.2f}%",
                        "Sales (R$)": "R$ {:,.0f}",
                        "Avg Price (R$)": "R$ {:.2f}",
                        "Avg Freight (R$)": "R$ {:.2f}",
                        "Avg Days": "{:.1f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "⬇ Download Category Summary CSV",
                data=cat_out.to_csv(index=False).encode("utf-8"),
                file_name="olist_category_summary.csv",
                mime="text/csv",
            )
