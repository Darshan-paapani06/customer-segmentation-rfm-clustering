from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.clustering import evaluate_k_range, fit_hierarchical_segments, fit_kmeans_segments, save_artifacts
from src.config import DEFAULT_N_CLUSTERS, PROCESSED_DATA_DIR, REPORTS_DIR
from src.data_loader import clean_transactions, load_retail_data
from src.rfm import add_rfm_scores, build_rfm_table


def run_pipeline(
    file_path: str | Path | None = None,
    use_sample: bool = False,
    download: bool = False,
    n_clusters: int = DEFAULT_N_CLUSTERS,
) -> dict:
    raw_df = load_retail_data(file_path=file_path, use_sample=use_sample, download_if_missing=download)
    transactions = clean_transactions(raw_df)
    rfm = build_rfm_table(transactions)
    rfm_scored = add_rfm_scores(rfm)

    features_for_k = rfm_scored[["CustomerID", "Recency", "Frequency", "Monetary"]].copy()
    k_report = evaluate_k_range(features_for_k.drop(columns=["CustomerID"]), range(2, min(9, len(features_for_k))))

    segmented, artifacts = fit_kmeans_segments(rfm_scored, n_clusters=n_clusters)
    hierarchical = fit_hierarchical_segments(rfm_scored, n_clusters=n_clusters)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    transactions.to_csv(PROCESSED_DATA_DIR / "clean_transactions.csv", index=False)
    rfm_scored.to_csv(PROCESSED_DATA_DIR / "rfm_table.csv", index=False)
    segmented.to_csv(PROCESSED_DATA_DIR / "customer_segments.csv", index=False)
    hierarchical.to_csv(PROCESSED_DATA_DIR / "hierarchical_segments.csv", index=False)
    k_report.to_csv(REPORTS_DIR / "k_selection_report.csv", index=False)
    artifacts.cluster_summary.to_csv(REPORTS_DIR / "cluster_summary.csv", index=False)
    save_artifacts(artifacts)

    metrics = {
        "customers": int(segmented["CustomerID"].nunique()),
        "transactions": int(len(transactions)),
        "clusters": int(n_clusters),
        "silhouette_score": artifacts.silhouette,
        "total_revenue": float(round(transactions["TotalPrice"].sum(), 2)),
        "top_persona_by_revenue": str(artifacts.cluster_summary.iloc[0]["Persona"]),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RFM customer segmentation pipeline.")
    parser.add_argument("--file", type=str, default=None, help="Path to CSV/XLSX retail transaction file.")
    parser.add_argument("--sample", action="store_true", help="Use generated sample transaction data.")
    parser.add_argument("--download", action="store_true", help="Download UCI Online Retail dataset if missing.")
    parser.add_argument("--clusters", type=int, default=DEFAULT_N_CLUSTERS, help="Number of K-Means clusters.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_pipeline(file_path=args.file, use_sample=args.sample, download=args.download, n_clusters=args.clusters)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
