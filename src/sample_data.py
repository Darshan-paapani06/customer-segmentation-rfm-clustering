from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def create_sample_transactions(path: str | Path | None = None, seed: int = 42) -> pd.DataFrame:
    """Create a small realistic retail transaction dataset for demos and tests."""
    rng = np.random.default_rng(seed)
    customer_profiles = {
        "10001": {"orders": 12, "avg_basket": 145, "last_gap": 8, "country": "United Kingdom"},
        "10002": {"orders": 8, "avg_basket": 90, "last_gap": 18, "country": "United Kingdom"},
        "10003": {"orders": 3, "avg_basket": 45, "last_gap": 92, "country": "France"},
        "10004": {"orders": 2, "avg_basket": 250, "last_gap": 210, "country": "Germany"},
        "10005": {"orders": 10, "avg_basket": 75, "last_gap": 36, "country": "United Kingdom"},
        "10006": {"orders": 4, "avg_basket": 130, "last_gap": 130, "country": "Spain"},
        "10007": {"orders": 16, "avg_basket": 180, "last_gap": 4, "country": "United Kingdom"},
        "10008": {"orders": 1, "avg_basket": 55, "last_gap": 250, "country": "Italy"},
        "10009": {"orders": 7, "avg_basket": 62, "last_gap": 56, "country": "United Kingdom"},
        "10010": {"orders": 5, "avg_basket": 310, "last_gap": 22, "country": "Netherlands"},
        "10011": {"orders": 13, "avg_basket": 125, "last_gap": 12, "country": "United Kingdom"},
        "10012": {"orders": 2, "avg_basket": 35, "last_gap": 180, "country": "Portugal"},
    }

    rows = []
    end_date = pd.Timestamp("2024-12-31")
    invoice_counter = 500000
    stock_codes = ["SKU-RED-MUG", "SKU-GIFT-BOX", "SKU-CANDLE", "SKU-NOTEBOOK", "SKU-TEA-SET"]

    for customer_id, profile in customer_profiles.items():
        order_gaps = np.sort(rng.integers(profile["last_gap"], 360, size=profile["orders"]))[::-1]
        for gap in order_gaps:
            invoice_date = end_date - pd.Timedelta(days=int(gap))
            invoice_counter += 1
            line_items = rng.integers(1, 4)
            for _ in range(line_items):
                quantity = int(max(1, rng.normal(3, 1.2)))
                unit_price = float(max(1.5, rng.normal(profile["avg_basket"] / 8, 8)))
                rows.append(
                    {
                        "InvoiceNo": str(invoice_counter),
                        "StockCode": rng.choice(stock_codes),
                        "Description": "Sample retail item",
                        "Quantity": quantity,
                        "InvoiceDate": invoice_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "UnitPrice": round(unit_price, 2),
                        "CustomerID": customer_id,
                        "Country": profile["country"],
                    }
                )

    df = pd.DataFrame(rows)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def create_sample_rfm(path: str | Path | None = None) -> pd.DataFrame:
    transactions = create_sample_transactions()
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"])
    transactions["TotalPrice"] = transactions["Quantity"] * transactions["UnitPrice"]
    snapshot_date = transactions["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = transactions.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rfm.to_csv(path, index=False)
    return rfm
