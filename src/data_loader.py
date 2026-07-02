from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.config import RAW_DATA_DIR, RAW_EXCEL_NAME, UCI_ONLINE_RETAIL_URL
from src.sample_data import create_sample_transactions


def download_uci_online_retail(output_dir: Path = RAW_DATA_DIR, url: str = UCI_ONLINE_RETAIL_URL) -> Path:
    """Download and extract the UCI Online Retail Excel file.

    The dataset is not committed to GitHub because the raw file is large.
    This function downloads it into data/raw when internet is available.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_path = output_dir / RAW_EXCEL_NAME
    if excel_path.exists():
        return excel_path

    zip_path = output_dir / "online_retail.zip"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(output_dir)

    if not excel_path.exists():
        candidates = list(output_dir.glob("*.xlsx"))
        if not candidates:
            raise FileNotFoundError("Downloaded archive did not contain an Excel file.")
        candidates[0].rename(excel_path)

    return excel_path


def load_retail_data(
    file_path: Optional[str | Path] = None,
    use_sample: bool = False,
    download_if_missing: bool = False,
) -> pd.DataFrame:
    """Load retail transactions from CSV/XLSX or generate sample data."""
    if use_sample:
        return create_sample_transactions()

    if file_path is None:
        file_path = RAW_DATA_DIR / RAW_EXCEL_NAME
        if not Path(file_path).exists() and download_if_missing:
            file_path = download_uci_online_retail()

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {file_path}. Use --download or --sample, or place the file manually."
        )

    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)

    raise ValueError("Supported file formats: .csv, .xlsx, .xls")


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean retail transactions for RFM analysis."""
    required_columns = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean_df = df.copy()
    clean_df["InvoiceNo"] = clean_df["InvoiceNo"].astype(str)
    clean_df = clean_df[~clean_df["InvoiceNo"].str.startswith("C", na=False)]
    clean_df = clean_df.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"])
    clean_df["InvoiceDate"] = pd.to_datetime(clean_df["InvoiceDate"], errors="coerce")
    clean_df = clean_df.dropna(subset=["InvoiceDate"])
    clean_df["Quantity"] = pd.to_numeric(clean_df["Quantity"], errors="coerce")
    clean_df["UnitPrice"] = pd.to_numeric(clean_df["UnitPrice"], errors="coerce")
    clean_df = clean_df[(clean_df["Quantity"] > 0) & (clean_df["UnitPrice"] > 0)]
    clean_df["CustomerID"] = clean_df["CustomerID"].astype(float).astype(int).astype(str)
    clean_df["TotalPrice"] = clean_df["Quantity"] * clean_df["UnitPrice"]
    return clean_df.reset_index(drop=True)
