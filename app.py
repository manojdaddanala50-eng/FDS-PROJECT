"""E-commerce Late Delivery Analysis & Prediction Dashboard (Olist Brazil)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data_loader import get_cached_data
from pages_ui import business, delivery, methodology, ml_performance, overview
from styles import inject_css

st.set_page_config(
    page_title="DeliverIQ · Late Delivery Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

MONTH_LABELS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

# Organized StockVision-style sidebar sections
NAV_SECTIONS = [
    (
        "ANALYTICS",
        [
            ("overview", "⊞  Executive Overview", overview.render),
            ("delivery", "⇄  Delivery Analysis", delivery.render),
            ("business", "◈  Business Insights", business.render),
        ],
    ),
    (
        "INTELLIGENCE",
        [
            ("ml", "∿  ML Model Performance", ml_performance.render),
            ("methodology", "▤  Project Methodology", methodology.render),
        ],
    ),
]

PAGE_MAP = {key: fn for _, items in NAV_SECTIONS for key, _, fn in items}

LOGO_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M3 17L8.5 11.5L13 15L21 6.5" stroke="url(#olist_grad)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M16 6.5H21V11.5" stroke="#22D3EE" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="8.5" cy="11.5" r="1.6" fill="#60A5FA"/>
  <circle cx="13" cy="15" r="1.6" fill="#14B8A6"/>
  <defs>
    <linearGradient id="olist_grad" x1="3" y1="17" x2="21" y2="6.5" gradientUnits="userSpaceOnUse">
      <stop stop-color="#3B82F6"/>
      <stop offset="1" stop-color="#22D3EE"/>
    </linearGradient>
  </defs>
</svg>
"""

EXPORT_COLS = [
    "order_id",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "is_late",
    "delivery_status",
    "actual_delivery_days",
    "estimated_delivery_days",
    "delay_vs_estimated_days",
    "customer_state",
    "customer_city",
    "primary_seller_state",
    "primary_seller_city",
    "primary_category",
    "primary_payment_type",
    "item_count",
    "total_price",
    "total_freight",
    "total_order_value",
    "distance_km",
    "avg_review_score",
]


def _reset_filters() -> None:
    """Clear all sidebar filters before Streamlit re-instantiates widgets."""
    for key in ("flt_year", "flt_month", "flt_cust_state", "flt_sell_state"):
        st.session_state[key] = []
    st.session_state["_show_reset_toast"] = True


def _set_page(page_key: str) -> None:
    st.session_state["active_page"] = page_key


def _to_csv_bytes(export_df: pd.DataFrame) -> bytes:
    """Serialize filtered order-level data lazily only when user clicks Download."""
    return export_df.to_csv(index=False).encode("utf-8")


def main() -> None:
    df, qstats = get_cached_data()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGE_MAP:
        st.session_state["active_page"] = "overview"

    active_page = st.session_state["active_page"]

    with st.sidebar:
        # StockVision-inspired logo + wordmark
        st.markdown(
            f"""
            <div class="sv-brand">
                <div class="sv-logo">{LOGO_SVG}</div>
                <div>
                    <div class="sv-brand-title">Deliver<span>IQ</span></div>
                    <div class="sv-brand-sub">Late Delivery Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Organized navigation sections
        for section_title, items in NAV_SECTIONS:
            st.markdown(f'<div class="sv-nav-section">{section_title}</div>', unsafe_allow_html=True)
            for page_key, label, _ in items:
                is_active = active_page == page_key
                st.button(
                    label,
                    key=f"nav_{page_key}",
                    type="primary" if is_active else "secondary",
                    on_click=_set_page,
                    args=(page_key,),
                )

        st.markdown("---")
        st.markdown(
            '<div class="sv-nav-section" style="margin-top:0.1rem;">GLOBAL FILTERS</div>',
            unsafe_allow_html=True,
        )

        years = sorted(df["purchase_year"].unique().tolist())
        months = sorted(df["purchase_month"].unique().tolist())
        cust_states = sorted(df["customer_state"].unique().tolist())
        sell_states = sorted(df["primary_seller_state"].unique().tolist())

        for key in ("flt_year", "flt_month", "flt_cust_state", "flt_sell_state"):
            if key not in st.session_state:
                st.session_state[key] = []

        sel_years = st.multiselect("Year", options=years, key="flt_year", placeholder="All years")
        sel_months = st.multiselect(
            "Month",
            options=months,
            format_func=lambda m: f"{m:02d} – {MONTH_LABELS[m]}",
            key="flt_month",
            placeholder="All months",
        )
        sel_cust_states = st.multiselect(
            "Customer State",
            options=cust_states,
            key="flt_cust_state",
            placeholder="All customer states",
        )
        sel_sell_states = st.multiselect(
            "Seller State",
            options=sell_states,
            key="flt_sell_state",
            placeholder="All seller states",
        )

        st.markdown('<div class="sv-reset-wrap">', unsafe_allow_html=True)
        st.button("↺  Reset All Filters", key="btn_reset_filters", on_click=_reset_filters)
        st.markdown("</div>", unsafe_allow_html=True)

        # Apply filters
        filtered = df
        if sel_years:
            filtered = filtered[filtered["purchase_year"].isin(sel_years)]
        if sel_months:
            filtered = filtered[filtered["purchase_month"].isin(sel_months)]
        if sel_cust_states:
            filtered = filtered[filtered["customer_state"].isin(sel_cust_states)]
        if sel_sell_states:
            filtered = filtered[filtered["primary_seller_state"].isin(sel_sell_states)]

        active_filters = sum(bool(x) for x in (sel_years, sel_months, sel_cust_states, sel_sell_states))
        filter_note = f"{active_filters} active filter(s)" if active_filters else "Full eligible cohort"

        if not filtered.empty:
            cols_present = [c for c in EXPORT_COLS if c in filtered.columns]
            export_slice = filtered[cols_present]
            st.download_button(
                label="⬇  Export Filtered CSV",
                data=lambda _df=export_slice: _to_csv_bytes(_df),
                file_name="olist_filtered_orders.csv",
                mime="text/csv",
                help="Lazily generates and downloads the currently filtered order-level dataset (1 row per order).",
            )

        # StockVision-style bottom version/archive card
        st.markdown(
            f"""
            <div class="sv-sidebar-footer">
                <span class="live-dot"></span><strong>DeliverIQ v1.0</strong><br>
                Showing: <strong>{len(filtered):,}</strong> / {len(df):,} orders<br>
                {filter_note} · Brazil 2016–2018
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.pop("_show_reset_toast", False):
        st.toast(f"Filters reset — showing full {len(df):,}-order cohort", icon="✨")

    # Render active page
    PAGE_MAP[active_page](filtered, qstats)


if __name__ == "__main__":
    main()
