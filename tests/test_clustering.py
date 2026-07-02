from src.clustering import evaluate_k_range, fit_hierarchical_segments, fit_kmeans_segments
from src.data_loader import clean_transactions
from src.rfm import add_rfm_scores, build_rfm_table
from src.sample_data import create_sample_transactions


def _rfm():
    transactions = clean_transactions(create_sample_transactions())
    return add_rfm_scores(build_rfm_table(transactions))


def test_kmeans_returns_personas():
    segmented, artifacts = fit_kmeans_segments(_rfm(), n_clusters=4)
    assert "Cluster" in segmented.columns
    assert "Persona" in segmented.columns
    assert "Recommended_Action" in segmented.columns
    assert segmented["Cluster"].nunique() == 4
    assert artifacts.cluster_summary.shape[0] == 4


def test_evaluate_k_range_not_empty():
    rfm = _rfm()[["Recency", "Frequency", "Monetary"]]
    report = evaluate_k_range(rfm, range(2, 5))
    assert not report.empty
    assert {"k", "inertia", "silhouette"}.issubset(report.columns)


def test_hierarchical_returns_expected_columns():
    segmented = fit_hierarchical_segments(_rfm(), n_clusters=3)
    assert "Persona" in segmented.columns
    assert segmented["Cluster"].nunique() == 3
