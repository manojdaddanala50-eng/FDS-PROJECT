"""Read-only data loader and order-level feature builder for the Olist dataset.

Strict data rules enforced:
- Original 9 CSV files in parent folder are never modified.
- ML-aligned cohort: order_status == 'delivered' with non-null purchase,
  approval, actual delivery, and estimated delivery timestamps.
- Target definition: is_late = 1 if actual delivery timestamp > estimated
  delivery timestamp else 0.
- order_items, order_payments, order_reviews, and geolocation are aggregated
  to 1 row per key BEFORE joining to orders to guarantee zero duplicate orders
  and no inflated totals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent

FALLBACK_CATEGORY_TRANSLATIONS = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "small_kitchen_appliances",
}


def _haversine_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Vectorized Haversine great-circle distance in kilometers."""
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def _format_category(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return "Unknown"
    return name.replace("_", " ").strip().title().replace("Confort", "Comfort")


def _format_payment_type(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return "Unknown"
    return name.replace("_", " ").strip().title()


def build_order_level_dataset(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, dict]:
    """Load the 9 raw CSVs read-only and build the clean order-level ML-aligned dataset.

    Returns (df, quality_stats).
    """
    orders = pd.read_csv(
        data_dir / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = pd.read_csv(
        data_dir / "olist_order_items_dataset.csv",
        parse_dates=["shipping_limit_date"],
    )
    payments = pd.read_csv(data_dir / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(data_dir / "olist_order_reviews_dataset.csv")
    customers = pd.read_csv(
        data_dir / "olist_customers_dataset.csv",
        dtype={"customer_zip_code_prefix": str},
    )
    products = pd.read_csv(data_dir / "olist_products_dataset.csv")
    sellers = pd.read_csv(
        data_dir / "olist_sellers_dataset.csv",
        dtype={"seller_zip_code_prefix": str},
    )
    geo = pd.read_csv(
        data_dir / "olist_geolocation_dataset.csv",
        dtype={"geolocation_zip_code_prefix": str},
    )
    trans = pd.read_csv(
        data_dir / "product_category_name_translation.csv",
        encoding="utf-8-sig",
    )

    total_raw_orders = len(orders)
    delivered_raw = orders[orders["order_status"] == "delivered"].copy()
    delivered_raw_count = len(delivered_raw)

    # Track exclusions transparently
    missing_actual_del = int(delivered_raw["order_delivered_customer_date"].isna().sum())
    missing_est_del = int(delivered_raw["order_estimated_delivery_date"].isna().sum())
    missing_approved = int(delivered_raw["order_approved_at"].isna().sum())

    # Filter to ML-aligned cohort
    valid_mask = (
        delivered_raw["order_purchase_timestamp"].notna()
        & delivered_raw["order_approved_at"].notna()
        & delivered_raw["order_delivered_customer_date"].notna()
        & delivered_raw["order_estimated_delivery_date"].notna()
    )
    df = delivered_raw.loc[valid_mask].copy()

    # Target variable: exact timestamp comparison
    df["is_late"] = (
        df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]
    ).astype(int)
    df["delivery_status"] = np.where(df["is_late"] == 1, "Late", "On-Time")

    # Also compute date-only late flag strictly for methodology transparency
    df["is_late_date_only"] = (
        df["order_delivered_customer_date"].dt.normalize()
        > df["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)

    # Time features & durations (days / hours)
    df["purchase_year"] = df["order_purchase_timestamp"].dt.year
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_year_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    df["purchase_quarter"] = df["order_purchase_timestamp"].dt.quarter
    df["purchase_dayofweek"] = df["order_purchase_timestamp"].dt.day_of_week
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["is_weekend"] = (df["purchase_dayofweek"] >= 5).astype(int)

    df["actual_delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    df["estimated_delivery_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    df["delay_vs_estimated_days"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0
    df["approval_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0
    df["handover_days"] = (
        df["order_delivered_carrier_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 86400.0
    df["transit_days"] = (
        df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]
    ).dt.total_seconds() / 86400.0

    # Anomaly flags for timestamp consistency (kept in cohort, filtered only for stage-duration stats)
    df["has_carrier_before_approved"] = (
        df["order_delivered_carrier_date"].notna() & (df["handover_days"] < 0)
    )
    df["has_cust_before_carrier"] = (
        df["order_delivered_carrier_date"].notna() & (df["transit_days"] < 0)
    )

    # --- 1) Clean product metadata + translations ---
    trans_map = dict(zip(trans["product_category_name"], trans["product_category_name_english"]))
    trans_map.update(FALLBACK_CATEGORY_TRANSLATIONS)

    products["category_english_raw"] = (
        products["product_category_name"].map(trans_map).fillna(products["product_category_name"])
    )
    products["category_english"] = products["category_english_raw"].apply(_format_category)
    products["volume_cm3"] = (
        products["product_length_cm"]
        * products["product_height_cm"]
        * products["product_width_cm"]
    )

    # --- 2) Clean geolocation (deduplicate + remove out-of-Brazil outliers + median centroid) ---
    geo_valid = geo.drop_duplicates().copy()
    in_brazil = geo_valid["geolocation_lat"].between(-34.0, 6.0) & geo_valid[
        "geolocation_lng"
    ].between(-74.0, -34.0)
    geo_outliers_removed = int((~in_brazil).sum())
    geo_clean = (
        geo_valid.loc[in_brazil]
        .groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(geo_lat=("geolocation_lat", "median"), geo_lng=("geolocation_lng", "median"))
    )

    # --- 3) Aggregate order_items to 1 row per order_id ---
    items_enriched = items.merge(
        products[["product_id", "category_english", "product_weight_g", "volume_cm3"]],
        on="product_id",
        how="left",
    ).merge(
        sellers[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]],
        on="seller_id",
        how="left",
    )

    items_agg = items_enriched.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("volume_cm3", "sum"),
        min_shipping_limit_date=("shipping_limit_date", "min"),
        max_shipping_limit_date=("shipping_limit_date", "max"),
    )

    # Deterministic primary item per order (highest price, tie-broken by order_item_id)
    primary_item = (
        items_enriched.sort_values(
            ["order_id", "price", "order_item_id"], ascending=[True, False, True]
        )
        .drop_duplicates(subset=["order_id"], keep="first")
        [
            [
                "order_id",
                "product_id",
                "category_english",
                "seller_id",
                "seller_zip_code_prefix",
                "seller_city",
                "seller_state",
            ]
        ]
        .rename(
            columns={
                "product_id": "primary_product_id",
                "category_english": "primary_category",
                "seller_id": "primary_seller_id",
                "seller_zip_code_prefix": "primary_seller_zip",
                "seller_city": "primary_seller_city",
                "seller_state": "primary_seller_state",
            }
        )
    )
    items_order = items_agg.merge(primary_item, on="order_id", how="left")
    items_order["total_order_value"] = items_order["total_price"] + items_order["total_freight"]
    items_order["freight_ratio"] = np.where(
        items_order["total_price"] > 0,
        items_order["total_freight"] / items_order["total_price"],
        np.nan,
    )

    # --- 4) Aggregate order_payments to 1 row per order_id ---
    pay_agg = payments.groupby("order_id", as_index=False).agg(
        total_payment_value=("payment_value", "sum"),
        payment_count=("payment_sequential", "count"),
        max_installments=("payment_installments", "max"),
    )
    primary_pay = (
        payments.sort_values(
            ["order_id", "payment_value", "payment_sequential"],
            ascending=[True, False, True],
        )
        .drop_duplicates(subset=["order_id"], keep="first")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )
    primary_pay["primary_payment_type"] = primary_pay["primary_payment_type"].apply(
        _format_payment_type
    )
    pay_order = pay_agg.merge(primary_pay, on="order_id", how="left")

    # --- 5) Aggregate order_reviews to 1 row per order_id ---
    reviews["has_comment"] = reviews["review_comment_message"].fillna("").str.strip().ne("").astype(int)
    rev_order = reviews.groupby("order_id", as_index=False).agg(
        review_count=("review_id", "count"),
        avg_review_score=("review_score", "mean"),
        min_review_score=("review_score", "min"),
        has_review_comment=("has_comment", "max"),
    )

    # --- 6) Join all aggregated tables to ML-aligned orders (1:1 left joins) ---
    df = df.merge(
        customers[
            [
                "customer_id",
                "customer_unique_id",
                "customer_zip_code_prefix",
                "customer_city",
                "customer_state",
            ]
        ],
        on="customer_id",
        how="left",
    )
    df = df.merge(items_order, on="order_id", how="left")
    df = df.merge(pay_order, on="order_id", how="left")
    df = df.merge(rev_order, on="order_id", how="left")

    # Shipping limit lead time (prediction-time feature)
    df["shipping_limit_days"] = (
        df["min_shipping_limit_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 86400.0
    df["seller_shipped_late"] = (
        df["order_delivered_carrier_date"].notna()
        & df["max_shipping_limit_date"].notna()
        & (df["order_delivered_carrier_date"] > df["max_shipping_limit_date"])
    )

    # Join geolocation centroids for distance calculation
    cust_geo = geo_clean.rename(
        columns={
            "geolocation_zip_code_prefix": "customer_zip_code_prefix",
            "geo_lat": "customer_lat",
            "geo_lng": "customer_lng",
        }
    )
    sell_geo = geo_clean.rename(
        columns={
            "geolocation_zip_code_prefix": "primary_seller_zip",
            "geo_lat": "seller_lat",
            "geo_lng": "seller_lng",
        }
    )
    df = df.merge(cust_geo, on="customer_zip_code_prefix", how="left")
    df = df.merge(sell_geo, on="primary_seller_zip", how="left")

    df["distance_km"] = _haversine_km(
        df["seller_lat"], df["seller_lng"], df["customer_lat"], df["customer_lng"]
    )
    df["is_same_state"] = (df["customer_state"] == df["primary_seller_state"]).astype(int)

    # Clean display labels for nulls
    df["primary_category"] = df["primary_category"].fillna("Unknown")
    df["primary_payment_type"] = df["primary_payment_type"].fillna("Unknown")
    df["customer_state"] = df["customer_state"].fillna("Unknown")
    df["primary_seller_state"] = df["primary_seller_state"].fillna("Unknown")
    df["customer_city"] = df["customer_city"].fillna("Unknown").str.title()
    df["primary_seller_city"] = df["primary_seller_city"].fillna("Unknown").str.title()

    # Safety assertion: strictly 1 row per order_id
    assert df["order_id"].is_unique, "Duplicate order_ids detected after joins!"

    quality_stats = {
        "total_raw_orders": total_raw_orders,
        "delivered_raw_orders": delivered_raw_count,
        "eligible_orders": len(df),
        "excluded_non_delivered": total_raw_orders - delivered_raw_count,
        "excluded_missing_timestamps": delivered_raw_count - len(df),
        "missing_actual_delivery_in_delivered": missing_actual_del,
        "missing_estimated_delivery_in_delivered": missing_est_del,
        "missing_approved_in_delivered": missing_approved,
        "late_orders": int(df["is_late"].sum()),
        "ontime_orders": int((df["is_late"] == 0).sum()),
        "late_rate_pct": float(df["is_late"].mean() * 100.0),
        "late_rate_date_only_pct": float(df["is_late_date_only"].mean() * 100.0),
        "carrier_before_approved_count": int(df["has_carrier_before_approved"].sum()),
        "cust_before_carrier_count": int(df["has_cust_before_carrier"].sum()),
        "missing_carrier_date_in_cohort": int(df["order_delivered_carrier_date"].isna().sum()),
        "orders_without_reviews": int(df["avg_review_score"].isna().sum()),
        "orders_without_payment": int(df["total_payment_value"].isna().sum()),
        "orders_missing_distance": int(df["distance_km"].isna().sum()),
        "geo_exact_duplicates_removed": int(len(geo) - len(geo_valid)),
        "geo_outliers_removed": geo_outliers_removed,
        "date_min": df["order_purchase_timestamp"].min().strftime("%Y-%m-%d"),
        "date_max": df["order_purchase_timestamp"].max().strftime("%Y-%m-%d"),
    }

    return df, quality_stats


def load_cloud_bundle(bundle_dir: Path = APP_DIR / "data") -> Tuple[pd.DataFrame, dict]:
    """Load the compact pre-aggregated Parquet bundle when raw CSVs are unavailable."""
    import json

    df = pd.read_parquet(bundle_dir / "orders_cohort.parquet")
    # Convert categorical columns back to string/object for identical behavior to CSV load
    for col in df.select_dtypes(include=["category"]).columns:
        df[col] = df[col].astype(str)
    qstats = json.loads((bundle_dir / "quality_stats.json").read_text(encoding="utf-8"))
    return df, qstats


def get_cached_data() -> Tuple[pd.DataFrame, dict]:
    """Streamlit-cached wrapper: prefers raw CSVs locally, falls back to Parquet bundle in cloud."""
    import streamlit as st

    @st.cache_data(show_spinner="Loading & preparing the Olist delivery cohort...")
    def _load() -> Tuple[pd.DataFrame, dict]:
        if (DATA_DIR / "olist_orders_dataset.csv").exists():
            return build_order_level_dataset(DATA_DIR)
        bundle_path = APP_DIR / "data" / "orders_cohort.parquet"
        if bundle_path.exists():
            return load_cloud_bundle(APP_DIR / "data")
        raise FileNotFoundError(
            "Neither the 9 raw Olist CSV files nor dashboard_app/data/orders_cohort.parquet were found."
        )

    return _load()
