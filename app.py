
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F7F9FC !important;
    color: #243B53 !important;
}

[data-testid="stAppViewContainer"] {
    background-color: #F7F9FC !important;
}

/* Remove dark top header */
[data-testid="stHeader"],
[data-testid="stToolbar"],
header[data-testid="stHeader"] {
    background-color: #F7F9FC !important;
    box-shadow: none !important;
}

/* Main content spacing */
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1, h2, h3 {
    color: #142D4E !important;
}

h1 {
    font-size: 2.5rem !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 1.7rem !important;
    font-weight: 750 !important;
}

h3 {
    font-weight: 700 !important;
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E3EAF2 !important;
}

/* Fix sidebar text visibility */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
    color: #243B53 !important;
}

/* Sidebar headings */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #142D4E !important;
}

/* Sidebar slider labels and values */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    color: #243B53 !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] * {
    color: #243B53;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #B8C7DA !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span {
    color: #425466 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E3EAF2 !important;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(20,45,78,0.05);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #183B63 !important;
    font-size: 1.9rem !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #245BDB !important;
    color: #FFFFFF !important;
    border: 1px solid #245BDB !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E3EAF2 !important;
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E4EAF2;
    border-radius: 12px;
}

/* Dividers */
hr {
    border: none;
    border-top: 1px solid #E5EAF1;
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Footer */
footer {
    visibility: hidden;
}

/* Improve sidebar heading */
[data-testid="stSidebar"] h1 {
    font-size: 1.8rem !important;
    white-space: nowrap !important;
    letter-spacing: -0.5px;
}

/* Improve upload button visibility */
[data-testid="stFileUploader"] button {
    background-color: #FFFFFF !important;
    color: #183B63 !important;
    border: 1px solid #CBD5E1 !important;
}

[data-testid="stFileUploader"] button * {
    color: #183B63 !important;
}

/* Improve uploader helper text */
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] {
    color: #52647A !important;
}

/* Prevent header text clipping */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.7;
    overflow: visible;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. CONSTANTS
# ==========================================================

INCOME_COL = "Annual Income (k$)"
SPENDING_COL = "Spending Score (1-100)"

CHART_COLORS = [
    "#245BDB",
    "#10A88A",
    "#F0A43A",
    "#8B65D6",
    "#E56B78",
    "#0891B2",
    "#64748B",
    "#A855F7",
    "#65A30D",
    "#D97706"
]


# ==========================================================
# 4. CHART STYLING FUNCTION
# ==========================================================

def style_axis(ax, title, xlabel, ylabel):

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        color="#183B63",
        pad=15
    )

    ax.set_xlabel(xlabel, color="#52647A", labelpad=8)
    ax.set_ylabel(ylabel, color="#52647A", labelpad=8)

    ax.set_facecolor("#FFFFFF")

    ax.grid(
        axis="y",
        color="#E9EEF5",
        linewidth=0.8,
        alpha=0.9
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#DCE4EF")
    ax.spines["bottom"].set_color("#DCE4EF")

    ax.tick_params(colors="#64748B")


# ==========================================================
# 5. BUSINESS SEGMENT DESCRIPTION
# ==========================================================

def segment_description(income, spending, income_mid, spending_mid):

    high_income = income >= income_mid
    high_spending = spending >= spending_mid

    if high_income and high_spending:

        return (
            "Premium Customers",
            "Focus on loyalty programmes, premium products, "
            "exclusive offers and personalised experiences."
        )

    elif high_income and not high_spending:

        return (
            "Conservative Spenders",
            "Use targeted promotions, personalised recommendations "
            "and product bundles to encourage purchases."
        )

    elif not high_income and high_spending:

        return (
            "High-Spending Customers",
            "Promote attractive bundles, affordable premium products "
            "and repeat-purchase campaigns."
        )

    else:

        return (
            "Value-Focused Customers",
            "Focus on value-based offers, introductory promotions "
            "and customer engagement."
        )



# ==========================================================
# 6. APPLICATION HEADER
# ==========================================================

st.markdown(
    """
    <div style="
        width: 100%;
        display: block;
        padding: 12px 0 18px 0;
        margin: 0;
        line-height: 2.2;
        overflow: visible;
    ">
        <span style="
            display: inline-block;
            color: #245BDB;
            font-size: 13px;
            font-weight: 800;
            letter-spacing: 1.5px;
            line-height: 2.2;
            padding: 2px 0;
        ">
            MACHINE LEARNING / UNSUPERVISED LEARNING
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

st.title("Customer Segmentation")

st.markdown(
    "Understand customer behaviour, discover valuable segments, "
    "and turn purchasing patterns into actionable business insights "
    "using K-Means clustering."
)

st.divider()



# ==========================================================
# 7. SIDEBAR
# ==========================================================

st.sidebar.title("Analytics Panel")

st.sidebar.caption(
    "Configure your customer segmentation model"
)

st.sidebar.divider()

st.sidebar.subheader("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)

st.sidebar.caption(
    "Required columns: Annual Income (k$) "
    "and Spending Score (1-100)"
)


# ==========================================================
# 8. LOAD DEFAULT DATASET
# ==========================================================

@st.cache_data
def load_default_data():

    possible_paths = [
        Path("data/Mall_Customers.csv"),
        Path("Mall_Customers.csv")
    ]

    for file_path in possible_paths:

        if file_path.exists():

            return pd.read_csv(file_path), str(file_path)

    return None, None


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        data_source = f"Uploaded file: {uploaded_file.name}"

    except Exception as error:

        st.error(f"Unable to read the CSV file: {error}")
        st.stop()

else:

    df, default_path = load_default_data()

    data_source = (
        f"Default dataset: {default_path}"
        if default_path
        else "Default dataset"
    )


if df is None:

    st.warning(
        "Mall_Customers.csv was not found. "
        "Please upload your dataset or place it inside the data folder."
    )

    st.stop()


# ==========================================================
# 9. DATA VALIDATION
# ==========================================================

required_columns = [
    INCOME_COL,
    SPENDING_COL
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )

    st.stop()


df = df.copy()

for col in required_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


original_rows = len(df)

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)

removed_rows = original_rows - len(df)


if len(df) < 3:

    st.error(
        "The dataset must contain at least three valid customer records."
    )

    st.stop()


feature_values = df[required_columns].to_numpy(dtype=float)

if not np.isfinite(feature_values).all():

    st.error("Invalid numerical values found in the dataset.")

    st.stop()


# ==========================================================
# 10. MODEL CONFIGURATION
# ==========================================================

st.sidebar.divider()

st.sidebar.subheader("Model Configuration")

max_k = min(10, len(df) - 1)

selected_k = st.sidebar.slider(
    "Number of clusters (K)",
    min_value=2,
    max_value=max_k,
    value=min(5, max_k),
    step=1
)

st.sidebar.caption("Algorithm: K-Means")
st.sidebar.caption("Scaling: StandardScaler")
st.sidebar.caption("Initialization: K-Means++")
st.sidebar.caption("Random State: 42")

st.sidebar.divider()

st.sidebar.caption(
    "Customer Segmentation Dashboard"
)


# ==========================================================
# 11. TRAIN K-MEANS MODEL
# ==========================================================

X = df[required_columns]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=selected_k,
    init="k-means++",
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)

silhouette = silhouette_score(
    X_scaled,
    df["Cluster"]
)


# ==========================================================
# 12. DATASET OVERVIEW
# ==========================================================

st.header("Dataset Overview")

st.caption(
    f"Currently analysing: {data_source}"
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Customers",
        f"{len(df):,}"
    )

with col2:

    st.metric(
        "Number of Clusters",
        selected_k
    )

with col3:

    st.metric(
        "Silhouette Score",
        f"{silhouette:.4f}"
    )

with col4:

    st.metric(
        "Features Used",
        "02"
    )


if removed_rows > 0:

    st.caption(
        f"{removed_rows} rows with missing or invalid values were excluded."
    )


with st.expander("Explore Dataset Preview"):

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# 13. CUSTOMER SEGMENTATION
# ==========================================================

st.divider()

st.header("Customer Segmentation")

st.caption(
    "Visual representation of customers grouped by income "
    "and spending behaviour."
)

fig, ax = plt.subplots(
    figsize=(11, 6),
    facecolor="#FFFFFF"
)

for cluster_id in range(selected_k):

    cluster_data = df[
        df["Cluster"] == cluster_id
    ]

    ax.scatter(
        cluster_data[INCOME_COL],
        cluster_data[SPENDING_COL],
        s=75,
        alpha=0.85,
        color=CHART_COLORS[cluster_id % len(CHART_COLORS)],
        edgecolors="#FFFFFF",
        linewidths=0.7,
        label=f"Cluster {cluster_id}"
    )


ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=260,
    color="#142D4E",
    edgecolors="#FFFFFF",
    linewidths=1.5,
    label="Centroids",
    zorder=5
)


style_axis(
    ax,
    "Customer Groups by Income and Spending",
    "Annual Income (k$)",
    "Spending Score (1-100)"
)

ax.legend(
    title="Customer Groups",
    frameon=False,
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

fig.tight_layout()

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)


# ==========================================================
# 14. ELBOW METHOD
# ==========================================================

st.divider()

st.header("Model Optimization")

st.caption(
    "The Elbow Method helps identify a suitable number of clusters "
    "by comparing within-cluster sum of squares (WCSS)."
)

elbow_values = range(
    1,
    min(11, len(df))
)

wcss = []

for k in elbow_values:

    elbow_model = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    elbow_model.fit(X_scaled)

    wcss.append(
        elbow_model.inertia_
    )


fig, ax = plt.subplots(
    figsize=(10, 5),
    facecolor="#FFFFFF"
)

ax.plot(
    list(elbow_values),
    wcss,
    marker="o",
    markersize=7,
    linewidth=2.5,
    color="#245BDB"
)

ax.axvline(
    selected_k,
    linestyle="--",
    linewidth=1.8,
    color="#E59A28",
    label=f"Selected K = {selected_k}"
)

style_axis(
    ax,
    "Elbow Method",
    "Number of Clusters (K)",
    "WCSS"
)

ax.set_xticks(list(elbow_values))

ax.legend(frameon=False)

fig.tight_layout()

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)


# ==========================================================
# 15. CLUSTER ANALYSIS
# ==========================================================

st.divider()

st.header("Cluster Insights")

st.caption(
    "Compare the average income, spending score and customer count "
    "for every cluster."
)

cluster_analysis = (
    df.groupby("Cluster")
    .agg(
        Customers=("Cluster", "size"),
        Average_Income=(INCOME_COL, "mean"),
        Average_Spending=(SPENDING_COL, "mean")
    )
    .round(2)
)

st.dataframe(
    cluster_analysis,
    use_container_width=True
)


# ==========================================================
# 16. CUSTOMER DISTRIBUTION
# ==========================================================

st.divider()

st.header("Customer Distribution")

left_col, right_col = st.columns(2)


with left_col:

    fig, ax = plt.subplots(
        figsize=(8, 5),
        facecolor="#FFFFFF"
    )

    counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
    )

    bars = ax.bar(
        counts.index.astype(str),
        counts.values,
        color=[
            CHART_COLORS[i % len(CHART_COLORS)]
            for i in counts.index
        ],
        width=0.62
    )

    ax.bar_label(
        bars,
        padding=4,
        color="#52647A"
    )

    style_axis(
        ax,
        "Customers per Cluster",
        "Cluster",
        "Number of Customers"
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


with right_col:

    fig, ax = plt.subplots(
        figsize=(8, 5),
        facecolor="#FFFFFF"
    )

    average_spending = cluster_analysis[
        "Average_Spending"
    ]

    bars = ax.bar(
        average_spending.index.astype(str),
        average_spending.values,
        color=[
            CHART_COLORS[i % len(CHART_COLORS)]
            for i in average_spending.index
        ],
        width=0.62
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.1f}"
            for value in average_spending.values
        ],
        padding=4,
        color="#52647A"
    )

    style_axis(
        ax,
        "Average Spending Score",
        "Cluster",
        "Average Spending Score"
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# ==========================================================
# 17. BUSINESS INSIGHTS
# ==========================================================

st.divider()

st.header("Strategic Business Insights")

st.caption(
    "Cluster descriptions are based on average income and spending "
    "relative to the median cluster averages."
)

income_midpoint = cluster_analysis[
    "Average_Income"
].median()

spending_midpoint = cluster_analysis[
    "Average_Spending"
].median()


for cluster_id, row in cluster_analysis.iterrows():

    income = float(row["Average_Income"])

    spending = float(row["Average_Spending"])

    customers = int(row["Customers"])

    share = customers / len(df) * 100

    segment_name, recommendation = segment_description(
        income,
        spending,
        income_midpoint,
        spending_midpoint
    )

    with st.expander(
        f"Cluster {cluster_id} | {segment_name}"
    ):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Customers",
            customers
        )

        col2.metric(
            "Average Income",
            f"{income:.2f} k$"
        )

        col3.metric(
            "Customer Share",
            f"{share:.1f}%"
        )

        st.markdown(
            "**Suggested Business Strategy**"
        )

        st.write(recommendation)


# ==========================================================
# 18. DOWNLOAD RESULTS
# ==========================================================

st.divider()

st.header("Export Segmentation Results")

st.caption(
    "Download the processed dataset with the assigned cluster labels."
)

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Customer Segmentation Results",
    data=csv_data,
    file_name="customer_segmentation_results.csv",
    mime="text/csv"
)


# ==========================================================
# 19. FOOTER
# ==========================================================

st.divider()

st.subheader("Customer Segmentation Dashboard")

st.caption(
    "Developed using Python · Pandas · NumPy · Scikit-learn · Streamlit"
)

st.caption(
    "Machine Learning | Unsupervised Learning | K-Means Clustering"
)
