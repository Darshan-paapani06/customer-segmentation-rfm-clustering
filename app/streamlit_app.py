from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.clustering import evaluate_k_range, fit_kmeans_segments
from src.data_loader import clean_transactions
from src.rfm import add_rfm_scores, build_rfm_table
from src.sample_data import create_sample_transactions
from src.visualization import cluster_scatter_3d, customer_count_by_persona, k_selection_line, revenue_by_persona

st.set_page_config(page_title="Customer Segmentation Dashboard", page_icon="🛒", layout="wide")

st.title("🛒 Customer Segmentation using RFM + K-Means")
st.caption("A business-ready dashboard for customer personas, retention strategy, and targeted marketing decisions.")

with st.sidebar:
    st.header("Data Source")
    uploaded_file = st.file_uploader("Upload retail transactions CSV/XLSX", type=["csv", "xlsx", "xls"])
    use_sample = st.toggle("Use built-in sample data", value=True)
    n_clusters = st.slider("Number of customer segments", min_value=2, max_value=8, value=4)

    st.markdown("""
    **Required columns**  
    `InvoiceNo`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`
    """)


def load_dashboard_data() -> pd.DataFrame:
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        return pd.read_excel(uploaded_file)
    if use_sample:
        return create_sample_transactions()
    st.info("Upload a dataset or enable sample data to continue.")
    st.stop()

try:
    raw_df = load_dashboard_data()
    transactions = clean_transactions(raw_df)
    rfm = add_rfm_scores(build_rfm_table(transactions))
    segmented, artifacts = fit_kmeans_segments(rfm, n_clusters=n_clusters)
    k_report = evaluate_k_range(rfm[["Recency", "Frequency", "Monetary"]], range(2, min(9, len(rfm))))
except Exception as exc:
    st.error(f"Could not process the dataset: {exc}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{segmented['CustomerID'].nunique():,}")
col2.metric("Transactions", f"{len(transactions):,}")
col3.metric("Revenue", f"₹{transactions['TotalPrice'].sum():,.0f}")
col4.metric("Silhouette", "N/A" if artifacts.silhouette is None else f"{artifacts.silhouette:.3f}")

st.subheader("Executive Segment Summary")
st.dataframe(artifacts.cluster_summary, use_container_width=True)

st.subheader("Customer Personas")
for _, row in artifacts.cluster_summary.iterrows():
    with st.expander(f"Cluster {row['Cluster']} · {row['Persona']} · {int(row['Customers'])} customers"):
        st.write(f"**Average Recency:** {row['Avg_Recency']:.1f} days")
        st.write(f"**Average Frequency:** {row['Avg_Frequency']:.1f} orders")
        st.write(f"**Average Monetary Value:** ₹{row['Avg_Monetary']:,.2f}")
        action = segmented.loc[segmented["Cluster"] == row["Cluster"], "Recommended_Action"].iloc[0]
        st.success(action)

tab1, tab2, tab3, tab4 = st.tabs(["3D Segment Map", "Revenue", "Distribution", "K Selection"])
with tab1:
    st.plotly_chart(cluster_scatter_3d(segmented), use_container_width=True)
with tab2:
    st.plotly_chart(revenue_by_persona(segmented), use_container_width=True)
with tab3:
    st.plotly_chart(customer_count_by_persona(segmented), use_container_width=True)
with tab4:
    st.plotly_chart(k_selection_line(k_report), use_container_width=True)
    st.dataframe(k_report, use_container_width=True)

st.subheader("Segmented Customer Table")
st.dataframe(segmented, use_container_width=True)

csv = segmented.to_csv(index=False).encode("utf-8")
st.download_button("Download segmented customers CSV", data=csv, file_name="customer_segments.csv", mime="text/csv")

st.info(
    "Business interpretation: use Champions for loyalty/referral programs, At-Risk High Value customers for win-back campaigns, "
    "and New/Potential Loyalists for onboarding and second-purchase journeys."
)
