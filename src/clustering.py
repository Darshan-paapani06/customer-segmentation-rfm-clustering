from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_N_CLUSTERS, DEFAULT_RANDOM_STATE, MODELS_DIR, RFM_FEATURES
from src.rfm import prepare_rfm_features


@dataclass
class ClusterArtifacts:
    pipeline: Pipeline
    n_clusters: int
    silhouette: float | None
    cluster_summary: pd.DataFrame


def build_kmeans_pipeline(n_clusters: int = DEFAULT_N_CLUSTERS, random_state: int = DEFAULT_RANDOM_STATE) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clusterer",
                KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300, algorithm="lloyd"),
            ),
        ]
    )


def evaluate_k_range(features: pd.DataFrame, k_values: Iterable[int] = range(2, 9)) -> pd.DataFrame:
    """Evaluate multiple K values using inertia and silhouette score."""
    rows: list[dict] = []
    n_samples = len(features)
    for k in k_values:
        if k >= n_samples:
            continue
        pipeline = build_kmeans_pipeline(n_clusters=k)
        labels = pipeline.fit_predict(features)
        transformed = pipeline.named_steps["scaler"].transform(features)
        rows.append(
            {
                "k": k,
                "inertia": float(pipeline.named_steps["clusterer"].inertia_),
                "silhouette": float(silhouette_score(transformed, labels)),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans_segments(rfm: pd.DataFrame, n_clusters: int = DEFAULT_N_CLUSTERS) -> tuple[pd.DataFrame, ClusterArtifacts]:
    features = prepare_rfm_features(rfm)
    pipeline = build_kmeans_pipeline(n_clusters=n_clusters)
    labels = pipeline.fit_predict(features)
    segmented = rfm.copy()
    segmented["Cluster"] = labels

    transformed = pipeline.named_steps["scaler"].transform(features)
    silhouette = float(silhouette_score(transformed, labels)) if n_clusters < len(features) else None
    segmented = assign_personas(segmented)
    summary = summarize_clusters(segmented)
    return segmented, ClusterArtifacts(pipeline, n_clusters, silhouette, summary)


def fit_hierarchical_segments(rfm: pd.DataFrame, n_clusters: int = DEFAULT_N_CLUSTERS) -> pd.DataFrame:
    """Optional hierarchical clustering baseline for comparison."""
    features = prepare_rfm_features(rfm)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(scaled)
    segmented = rfm.copy()
    segmented["Cluster"] = labels
    return assign_personas(segmented)


def summarize_clusters(segmented: pd.DataFrame) -> pd.DataFrame:
    summary = (
        segmented.groupby(["Cluster", "Persona"])
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Revenue=("Monetary", "sum"),
        )
        .reset_index()
        .sort_values("Revenue", ascending=False)
    )
    numeric_cols = ["Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Revenue"]
    summary[numeric_cols] = summary[numeric_cols].round(2)
    return summary


def assign_personas(segmented: pd.DataFrame) -> pd.DataFrame:
    """Convert clusters into business-readable customer personas."""
    df = segmented.copy()
    cluster_stats = df.groupby("Cluster").agg(
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
    )

    recency_median = cluster_stats["Recency"].median()
    frequency_median = cluster_stats["Frequency"].median()
    monetary_median = cluster_stats["Monetary"].median()

    persona_map: dict[int, str] = {}
    action_map: dict[int, str] = {}

    for cluster_id, row in cluster_stats.iterrows():
        recent = row["Recency"] <= recency_median
        frequent = row["Frequency"] >= frequency_median
        valuable = row["Monetary"] >= monetary_median

        if recent and frequent and valuable:
            persona = "Champions"
            action = "Reward loyalty, offer early access, and request referrals."
        elif not recent and frequent and valuable:
            persona = "At-Risk High Value"
            action = "Trigger win-back campaigns with personalized offers."
        elif recent and not frequent and valuable:
            persona = "Big Spenders"
            action = "Promote premium bundles and concierge support."
        elif recent and frequent and not valuable:
            persona = "Loyal Low Basket"
            action = "Increase basket size through cross-sell recommendations."
        elif recent:
            persona = "New / Potential Loyalists"
            action = "Nurture with onboarding journeys and second-purchase incentives."
        else:
            persona = "Dormant / Hibernating"
            action = "Use low-cost reactivation or suppress from expensive campaigns."

        persona_map[int(cluster_id)] = persona
        action_map[int(cluster_id)] = action

    df["Persona"] = df["Cluster"].map(persona_map)
    df["Recommended_Action"] = df["Cluster"].map(action_map)
    return df


def save_artifacts(artifacts: ClusterArtifacts, model_path=MODELS_DIR / "rfm_kmeans_pipeline.joblib") -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.pipeline, model_path)
