from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]


def build_rfm_table(transactions: pd.DataFrame, snapshot_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Build a customer-level RFM table.

    Recency: days since latest purchase. Lower is better.
    Frequency: number of unique invoices. Higher is better.
    Monetary: total customer revenue. Higher is better.
    """
    df = transactions.copy()
    if "TotalPrice" not in df.columns:
        df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda dates: (snapshot_date - dates.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)
    return rfm


def add_rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Add 1-5 RFM scores and a compact RFM label."""
    scored = rfm.copy()

    # Rank-based qcut is stable when duplicate values exist.
    scored["R_Score"] = pd.qcut(scored["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    scored["F_Score"] = pd.qcut(scored["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    scored["M_Score"] = pd.qcut(scored["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    scored["RFM_Score"] = scored[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    scored["RFM_Label"] = (
        scored["R_Score"].astype(str) + scored["F_Score"].astype(str) + scored["M_Score"].astype(str)
    )
    return scored


def prepare_rfm_features(rfm: pd.DataFrame) -> pd.DataFrame:
    """Log-transform skewed RFM values before clustering."""
    features = rfm[RFM_COLUMNS].copy()
    # Recency can be zero in some datasets; log1p handles that safely.
    for column in RFM_COLUMNS:
        features[column] = np.log1p(features[column].clip(lower=0))
    return features
