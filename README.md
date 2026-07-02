# Customer Segmentation using RFM Analysis and K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A business-focused customer segmentation system that applies **RFM analysis** and **K-Means clustering** to retail transaction data. The project converts raw purchase history into actionable customer personas such as **Champions**, **At-Risk High Value**, **Big Spenders**, and **Dormant Customers**, then presents the results through an interactive Streamlit dashboard.

This repository is designed as a professional AIML portfolio project: it includes clean source code, modular ML pipeline, cluster evaluation, visual dashboard, tests, architecture diagrams, and recruiter-ready documentation.

---
<img width="1360" height="634" alt="Screenshot 2026-07-02 231827" src="https://github.com/user-attachments/assets/3064b59d-8559-4533-909a-db1868239164" />
<img width="1365" height="628" alt="Screenshot 2026-07-02 231840" src="https://github.com/user-attachments/assets/b9aa2877-51be-43aa-bada-43f70234bf54" />
<img width="1365" height="632" alt="Screenshot 2026-07-02 231855" src="https://github.com/user-attachments/assets/fd411c21-f1e4-4c70-bdbb-757471515a79" />

## Executive Summary

Retail and e-commerce businesses often have thousands of customers, but not all customers behave the same way. Some buy frequently, some spend heavily, some recently purchased, and some have silently stopped buying. Treating all customers with the same marketing campaign wastes budget and reduces conversion.

This project solves that problem by segmenting customers using three business-critical signals:

| RFM Metric | Meaning | Business Interpretation |
|---|---|---|
| **Recency** | How recently the customer purchased | Lower recency means the customer is more active |
| **Frequency** | How often the customer purchased | Higher frequency means stronger engagement |
| **Monetary** | How much revenue the customer generated | Higher monetary value means higher customer value |

The final dashboard helps business teams identify which customers should receive loyalty rewards, win-back campaigns, cross-sell offers, or low-cost reactivation messages.

---

## Problem Statement

Marketing teams need to answer questions like:

- Which customers are the most valuable?
- Which high-value customers are at risk of leaving?
- Which recent buyers can become loyal customers?
- Which customers should not receive expensive campaigns?
- How can customer groups be created using actual purchasing behavior instead of manual assumptions?

This project uses unsupervised machine learning to create data-driven customer personas from transaction history.

---

## Business Use Case

The system can support:

- Customer retention strategy
- Targeted marketing campaigns
- Loyalty program planning
- Win-back campaign prioritization
- Customer lifetime value exploration
- CRM segmentation workflows
- Executive business reporting

Example business action:

> Customers in the **At-Risk High Value** group purchased frequently and spent significantly in the past, but have not purchased recently. These customers should be prioritized for personalized win-back campaigns before they become inactive permanently.

---

## Key Features

| Feature | Description |
|---|---|
| Data cleaning pipeline | Removes cancelled orders, missing customer IDs, invalid quantity, and invalid price rows |
| RFM feature engineering | Builds customer-level recency, frequency, and monetary metrics |
| RFM scoring | Adds 1-5 business-friendly RFM scores |
| K-Means clustering | Groups customers based on behavioral similarity |
| Hierarchical clustering baseline | Provides an additional clustering comparison option |
| K selection report | Uses inertia and silhouette score for cluster evaluation |
| Persona mapping engine | Converts numeric clusters into business-readable customer personas |
| Streamlit dashboard | Displays KPIs, segment summary, persona actions, and charts |
| CSV export | Allows business users to download segmented customer data |
| Unit tests | Validates RFM, clustering, and full pipeline behavior |

---

## Tech Stack

| Layer | Tools |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Clustering | K-Means, Agglomerative Clustering |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Testing | Pytest |
| Packaging | Docker |
| CI/CD | GitHub Actions |

---

## Dataset

### Primary Dataset

This project supports the **UCI Online Retail dataset**, a transactional dataset containing purchases from a UK-based online retail business.

Dataset page:

```text
https://archive.ics.uci.edu/dataset/352/online+retail
```

Direct download URL used by the code:

```text
https://archive.ics.uci.edu/static/public/352/online+retail.zip
```

The raw dataset is not included in this repository because it is large. You can download it automatically using:

```bash
python -m src.train_model --download --clusters 4
```

### Built-In Demo Dataset

For fast local testing, the repository includes a small synthetic sample dataset:

```text
data/sample_transactions.csv
data/sample_rfm.csv
```

Use it with:

```bash
python -m src.train_model --sample --clusters 4
```

---

## System Architecture

### Image Architecture Diagram

![Architecture](assets/architecture.svg)

### Mermaid Architecture Diagram

```mermaid
flowchart LR
    A[Retail Transactions CSV/XLSX] --> B[Data Cleaning]
    B --> C[RFM Feature Engineering]
    C --> D[Log Transform + Scaling]
    D --> E[K-Means Clustering]
    D --> F[Hierarchical Baseline]
    E --> G[Persona Mapping]
    F --> G
    G --> H[Marketing Actions]
    G --> I[Streamlit Dashboard]
    E --> J[Cluster Artifacts]
    J --> K[Batch Segment Prediction]
```

---

## Machine Learning Workflow

```mermaid
flowchart TD
    S[Start] --> A[Load transaction history]
    A --> B[Remove cancelled orders, missing CustomerID, invalid price/quantity]
    B --> C[Calculate TotalPrice = Quantity × UnitPrice]
    C --> D[Create customer RFM table]
    D --> E[Transform skewed RFM values using log1p]
    E --> F[Standardize features]
    F --> G[Run K-Means clustering]
    G --> H[Evaluate K using inertia and silhouette]
    H --> I[Attach cluster labels]
    I --> J[Translate clusters into business personas]
    J --> K[Visualize and export marketing segments]
```

---

## Algorithm Explanation

### 1. RFM Analysis

RFM converts raw transaction data into customer behavior features.

| Metric | Formula | Better Direction |
|---|---|---|
| Recency | Analysis date - latest purchase date | Lower is better |
| Frequency | Count of unique invoices | Higher is better |
| Monetary | Sum of customer revenue | Higher is better |

Example:

| Customer | Recency | Frequency | Monetary | Interpretation |
|---|---:|---:|---:|---|
| C001 | 5 days | 12 orders | ₹48,000 | Recent, frequent, valuable |
| C002 | 210 days | 2 orders | ₹4,500 | Dormant customer |
| C003 | 30 days | 3 orders | ₹75,000 | High-value but less frequent |

### 2. Feature Transformation

Retail purchase data is usually skewed. A few customers may spend very high amounts compared with the majority. To reduce this skew, the project applies:

```text
log1p(value) = log(1 + value)
```

Then the features are standardized using `StandardScaler`, so K-Means does not allow large monetary values to dominate recency and frequency.

### 3. K-Means Clustering

K-Means groups customers by minimizing the distance between each customer and the center of its assigned cluster.

Conceptually:

1. Choose the number of clusters, K.
2. Initialize K cluster centers.
3. Assign each customer to the nearest center.
4. Recalculate each center using assigned customers.
5. Repeat until clusters stabilize.

### 4. Cluster Evaluation

The project uses:

| Metric | Purpose |
|---|---|
| Inertia | Measures within-cluster compactness |
| Silhouette Score | Measures how well-separated the clusters are |

A higher silhouette score generally indicates cleaner segmentation.

### 5. Persona Mapping

Raw cluster IDs such as `0`, `1`, `2`, and `3` are not useful for business teams. The project translates clusters into readable personas by comparing average recency, frequency, and monetary values.

| Persona | Pattern | Recommended Action |
|---|---|---|
| Champions | Recent, frequent, high value | Reward loyalty and request referrals |
| At-Risk High Value | Not recent, frequent, high value | Launch win-back campaigns |
| Big Spenders | Recent, high value, less frequent | Promote premium bundles |
| Loyal Low Basket | Recent, frequent, lower spend | Use cross-sell and upsell offers |
| New / Potential Loyalists | Recent, developing pattern | Nurture with onboarding journeys |
| Dormant / Hibernating | Not recent and low engagement | Use low-cost reactivation |

---

## Animated Algorithm Explanation

The animation below shows how customer records move through the pipeline: transaction history becomes an RFM table, the values are scaled, K-Means assigns clusters, and the final output becomes business personas.

![Animated Algorithm](assets/animated_algorithm.svg)

---

## Folder Structure

```text
customer-segmentation-rfm-clustering/
│
├── app/
│   └── streamlit_app.py
│
├── assets/
│   ├── architecture.svg
│   ├── animated_algorithm.svg
│   ├── architecture.mmd
│   └── algorithm_flow.mmd
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── sample_transactions.csv
│   └── sample_rfm.csv
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── 01_rfm_customer_segmentation.ipynb
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── rfm.py
│   ├── clustering.py
│   ├── predict.py
│   ├── sample_data.py
│   ├── train_model.py
│   └── visualization.py
│
├── tests/
│   ├── test_rfm.py
│   ├── test_clustering.py
│   └── test_pipeline.py
│
├── .github/workflows/tests.yml
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── README.md
├── .gitignore
└── LICENSE
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/customer-segmentation-rfm-clustering.git
cd customer-segmentation-rfm-clustering
```

### 2. Create virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

### Option 1: Run with sample data

```bash
python -m src.train_model --sample --clusters 4
```

### Option 2: Download UCI dataset and train

```bash
python -m src.train_model --download --clusters 4
```

### Option 3: Use your own file

```bash
python -m src.train_model --file data/raw/your_retail_data.csv --clusters 4
```

Your file should contain:

```text
InvoiceNo, Quantity, InvoiceDate, UnitPrice, CustomerID
```

Optional columns such as `StockCode`, `Description`, and `Country` are supported but not mandatory.

---

## Run the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

The dashboard can run immediately with built-in sample data. You can also upload your own CSV or Excel transaction file.

---

## Dashboard Capabilities

| Dashboard Section | Purpose |
|---|---|
| KPI Cards | Shows customers, transactions, revenue, silhouette score |
| Executive Segment Summary | Summarizes each cluster and persona |
| Persona Actions | Provides marketing recommendations for each segment |
| 3D RFM Map | Visualizes customer clusters across recency, frequency, and monetary value |
| Revenue Chart | Shows which personas contribute most revenue |
| Distribution Chart | Shows customer share by persona |
| K Selection | Displays silhouette score across different K values |
| Customer Table | Allows segment inspection and CSV export |

---

## Testing

Run all tests:

```bash
pytest
```

Expected result:

```text
7 passed
```

---

## Docker Usage

Build image:

```bash
docker build -t customer-segmentation-rfm .
```

Run container:

```bash
docker run -p 8501:8501 customer-segmentation-rfm
```

Open:

```text
http://localhost:8501
```

---

## Results and Business Interpretation

The final model identifies actionable customer personas rather than only returning numeric clusters.

Example output:

| Persona | Business Meaning | Action |
|---|---|---|
| Champions | Best customers with recent, frequent, high-value purchases | VIP rewards and referrals |
| At-Risk High Value | Previously valuable customers who have not purchased recently | Personalized win-back campaigns |
| Big Spenders | High revenue customers with selective purchase behavior | Premium bundles and concierge offers |
| Dormant / Hibernating | Low engagement customers | Low-cost reactivation or suppression |

This makes the project understandable to both technical recruiters and non-technical stakeholders.

---

## Deployment Plan

Recommended deployment options:

| Platform | Use Case |
|---|---|
| Streamlit Community Cloud | Fast public demo link |
| Hugging Face Spaces | Portfolio-friendly ML app hosting |
| Render | Docker-based deployment |
| AWS/GCP/Azure | Enterprise-style deployment |

For a portfolio, Streamlit Community Cloud is the fastest path.

---

## Resume Bullet

```text
Performed customer segmentation using RFM analysis and K-Means clustering, identifying actionable customer personas and building a Streamlit dashboard to guide targeted marketing strategy.
```

Alternative advanced version:

```text
Built an end-to-end customer segmentation analytics system using RFM feature engineering, K-Means clustering, silhouette-based model evaluation, and a Streamlit dashboard for marketing campaign prioritization.
```

---

## LinkedIn Post Caption

```text
I built a Customer Segmentation Dashboard using RFM Analysis and K-Means Clustering.

The project converts raw retail transaction data into actionable customer personas such as Champions, At-Risk High Value, Big Spenders, and Dormant Customers.

Key features:
- RFM feature engineering
- K-Means clustering
- Hierarchical clustering baseline
- Silhouette score evaluation
- Streamlit business dashboard
- Persona-based marketing recommendations
- CSV export for campaign planning

This project helped me understand how unsupervised learning can support real business decisions in customer analytics and targeted marketing.
```

---

## Future Enhancements

- Add CLV prediction for each segment
- Add cohort retention analysis
- Add product recommendation per segment
- Add campaign ROI simulator
- Add database integration with PostgreSQL
- Add scheduled segmentation refresh pipeline
- Add MLflow tracking for segmentation experiments
- Add FastAPI endpoint for CRM integration

---

## Recruiter Notes

This project demonstrates:

- Business problem framing
- Data cleaning and feature engineering
- Unsupervised machine learning
- Model evaluation for clustering
- Dashboard development
- Clear stakeholder communication
- Testing and production-style project structure

It is intentionally built to be readable by both technical and non-technical reviewers.

---

## Author

**Darshan Paapani**  
AIML Engineering Portfolio Project  
Focus Areas: Machine Learning, Customer Analytics, Data Science, Business Intelligence

