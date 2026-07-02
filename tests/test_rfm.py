import pandas as pd

from src.data_loader import clean_transactions
from src.rfm import add_rfm_scores, build_rfm_table
from src.sample_data import create_sample_transactions


def test_clean_transactions_adds_total_price():
    raw = create_sample_transactions()
    clean = clean_transactions(raw)
    assert "TotalPrice" in clean.columns
    assert (clean["Quantity"] > 0).all()
    assert (clean["UnitPrice"] > 0).all()


def test_build_rfm_table_has_one_row_per_customer():
    raw = clean_transactions(create_sample_transactions())
    rfm = build_rfm_table(raw)
    assert rfm["CustomerID"].is_unique
    assert {"Recency", "Frequency", "Monetary"}.issubset(rfm.columns)
    assert (rfm["Monetary"] > 0).all()


def test_add_rfm_scores_range():
    raw = clean_transactions(create_sample_transactions())
    rfm = build_rfm_table(raw)
    scored = add_rfm_scores(rfm)
    assert scored["RFM_Score"].between(3, 15).all()
    assert scored["RFM_Label"].astype(str).str.len().eq(3).all()
