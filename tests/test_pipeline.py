from pathlib import Path

from src.train_model import run_pipeline


def test_training_pipeline_sample_runs(tmp_path, monkeypatch):
    metrics = run_pipeline(use_sample=True, n_clusters=4)
    assert metrics["customers"] >= 10
    assert metrics["clusters"] == 4
    assert metrics["total_revenue"] > 0
