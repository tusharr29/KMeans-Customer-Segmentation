# Customer Segmentation Using K-Means Clustering

An end-to-end Machine Learning project that segments customers based on their annual income and spending behaviour using **K-Means Clustering**. The project includes exploratory data analysis, optimal cluster selection, model evaluation, interactive visualizations, and a Streamlit dashboard.

## Project Overview

Customer segmentation helps businesses understand different customer groups and develop targeted marketing strategies.

This project applies the K-Means clustering algorithm to identify customers with similar income and spending patterns.

The interactive dashboard allows users to:
- Explore the customer dataset.
- Upload their own customer CSV file.
- Select the number of clusters (K).
- Visualize customer segments and cluster centroids.
- Analyze individual cluster characteristics.
- Explore the Elbow Method.
- Download the dataset with assigned cluster labels.

## Dataset

**Dataset:** Mall Customer Segmentation

**Source:** [Kaggle – Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial)

The dataset contains 200 customer records and the following features:

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands |
| Spending Score (1-100) | Spending behaviour score |

**Features used for clustering:**
- Annual Income (k$)
- Spending Score (1-100)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Machine Learning Workflow

1. **Data Loading and Exploration** – Loaded the dataset and examined its structure, distributions, and relationships.
2. **Exploratory Data Analysis** – Analyzed customer income and spending patterns through visualizations.
3. **Feature Selection** – Selected annual income and spending score for segmentation.
4. **Feature Scaling** – Applied StandardScaler to normalize the input features.
5. **Optimal Cluster Selection** – Used the Elbow Method to identify a suitable number of clusters.
6. **Model Training** – Implemented K-Means clustering with K = 5.
7. **Model Evaluation** – Evaluated clustering quality using the Silhouette Score.
8. **Cluster Analysis** – Examined cluster centroids, customer distribution, and average feature values.
9. **Deployment** – Developed an interactive Streamlit dashboard.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Means Clustering |
| Number of Clusters | 5 |
| Initialization | K-Means++ |
| Scaling | StandardScaler |
| Random State | 42 |
| Silhouette Score | 0.5547 |

## Model Evaluation

**Silhouette Score: 0.5547**

The Silhouette Score measures how well customers fit within their assigned clusters compared with other clusters. A score of approximately 0.55 indicates reasonably distinct customer groupings.

## Customer Segments

The model identifies five customer segments:

| Cluster | Customer Segment | Business Interpretation |
|---|---|---|
| Cluster 0 | Average Customers | Moderate income and spending |
| Cluster 1 | Premium Customers | High income and high spending |
| Cluster 2 | High-Spending Customers | Lower income and high spending |
| Cluster 3 | Conservative Spenders | High income and low spending |
| Cluster 4 | Low-Spending Customers | Lower income and low spending |

These labels are descriptive interpretations of the clusters, based on their average income and spending characteristics.

## Visualizations

The project includes:

- Income vs Spending Distribution
- Elbow Method
- Customer Cluster Visualization
- Cluster Centroid Visualization
- Average Income and Spending by Cluster
- Customer Distribution Across Clusters

## Interactive Dashboard

The project is deployed using Streamlit.

**Live Application:** [Customer Segmentation Dashboard](https://kmeans-customer-segmentation-u.streamlit.app/)

Dashboard features:
- Interactive customer segmentation.
- Adjustable number of clusters.
- CSV dataset upload.
- Cluster visualization and analysis.
- Elbow Method visualization.
- Customer segment insights.
- Downloadable clustering results.

## Project Structure

```text
KMeans-Customer-Segmentation/
│
├── data/
│   └── Mall_Customers.csv
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── visualizations/
│   ├── 01_income_spending.png
│   ├── 02_elbow_method.png
│   ├── 03_customer_clusters.png
│   ├── 04_cluster_centroids.png
│   ├── 05_cluster_averages.png
│   └── 06_customer_distribution.png
│
├── app.py
├── README.md
└── requirements.txt
```

## Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/tusharr29/KMeans-Customer-Segmentation.git
```

**2. Navigate to the project directory**

```bash
cd KMeans-Customer-Segmentation
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment**

macOS / Linux:

```bash
source .venv/bin/activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

## Business Applications

Customer segmentation can help businesses:

- Identify high-value customers.
- Develop targeted marketing campaigns.
- Improve customer retention strategies.
- Personalize product recommendations.
- Identify opportunities to increase customer spending.
- Allocate marketing resources more effectively.

## Key Learnings

- Implemented an unsupervised machine learning algorithm.
- Applied feature scaling using StandardScaler.
- Used the Elbow Method for cluster selection.
- Evaluated clustering performance using the Silhouette Score.
- Interpreted customer segments using cluster analysis.
- Built and deployed an interactive machine learning application using Streamlit.

## Author

**Tushar Deshmukh**

- GitHub: [tusharr29](https://github.com/tusharr29)
- LinkedIn: [Tushar Deshmukh](https://www.linkedin.com/in/deshmukh-tushar/)

---

*Developed as part of a practical Machine Learning portfolio focused on unsupervised learning and real-world business applications.*
