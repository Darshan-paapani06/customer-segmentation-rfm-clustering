from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def cluster_scatter_3d(segmented: pd.DataFrame):
    return px.scatter_3d(
        segmented,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Persona",
        hover_data=["CustomerID", "Cluster", "Recommended_Action"],
        title="Customer Segments in RFM Space",
    )


def revenue_by_persona(segmented: pd.DataFrame):
    revenue = segmented.groupby("Persona", as_index=False)["Monetary"].sum().sort_values("Monetary", ascending=False)
    return px.bar(revenue, x="Persona", y="Monetary", title="Revenue Contribution by Persona")


def customer_count_by_persona(segmented: pd.DataFrame):
    counts = segmented.groupby("Persona", as_index=False)["CustomerID"].count().rename(columns={"CustomerID": "Customers"})
    return px.pie(counts, names="Persona", values="Customers", title="Customer Distribution by Persona")


def k_selection_line(k_report: pd.DataFrame):
    fig = go.Figure()
    if not k_report.empty:
        fig.add_trace(go.Scatter(x=k_report["k"], y=k_report["silhouette"], mode="lines+markers", name="Silhouette"))
        fig.update_layout(title="K Selection using Silhouette Score", xaxis_title="Number of clusters", yaxis_title="Silhouette Score")
    return fig
