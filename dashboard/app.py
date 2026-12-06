
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Retail Inventory Anomaly Detection",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Retail Inventory Anomaly Detection Dashboard")

st.write(
    "This dashboard presents Modules 1 to 6: "
    "dataset understanding, preprocessing, stock movement analysis, "
    "feature engineering, model development, and anomaly identification."
)

# -------------------------------------------------
# Load Module 6 Output
# -------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "outputs" / "anomaly_results.csv"

if not DATA_PATH.exists():
    st.error(f"File not found: {DATA_PATH}")
    st.info(
        "Please run Module 6 first and make sure "
        "outputs/anomaly_results.csv exists."
    )
    st.stop()

try:
    df = pd.read_csv(DATA_PATH)
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

if df.empty:
    st.error("The anomaly results file is empty.")
    st.stop()

st.success("Module 6 anomaly results loaded successfully!")
st.caption(f"Dataset file: {DATA_PATH}")

# Prepare date column
if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# -------------------------------------------------
# Sidebar Filters
# -------------------------------------------------
st.sidebar.header("🔍 Dashboard Filters")

filtered_df = df.copy()

# Region Filter
if "Region" in df.columns:

    region_options = sorted(
        df["Region"].dropna().astype(str).unique().tolist()
    )

    selected_regions = st.sidebar.multiselect(
        "Select Region",
        options=region_options,
        default=[]
    )

    # Empty selection means ALL regions
    if selected_regions:
        filtered_df = filtered_df[
            filtered_df["Region"].astype(str).isin(selected_regions)
        ]

else:
    st.sidebar.warning("Region column not found.")

# Category Filter
if "Category" in df.columns:

    category_options = sorted(
        df["Category"].dropna().astype(str).unique().tolist()
    )

    selected_categories = st.sidebar.multiselect(
        "Select Category",
        options=category_options,
        default=[]
    )

    # Empty selection means ALL categories
    if selected_categories:
        filtered_df = filtered_df[
            filtered_df["Category"].astype(str).isin(selected_categories)
        ]

else:
    st.sidebar.warning("Category column not found.")

# Reset information
st.sidebar.write("---")
st.sidebar.write(f"Total Dataset Records: {len(df):,}")
st.sidebar.write(f"Filtered Records: {len(filtered_df):,}")

# -------------------------------------------------
# Handle Empty Filter Results
# -------------------------------------------------
if filtered_df.empty:
    st.warning(
        "No records found for the selected Region and Category. "
        "Please select different filter options."
    )
    st.stop()

# -------------------------------------------------
# Module 1: Inventory Dataset Overview
# -------------------------------------------------
st.header("1. Inventory Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{len(filtered_df):,}")
col2.metric("Total Columns", f"{filtered_df.shape[1]:,}")
col3.metric(
    "Duplicate Records",
    f"{filtered_df.duplicated().sum():,}"
)

st.subheader("Dataset Preview")

st.dataframe(
    filtered_df.head(10),
    use_container_width=True
)

with st.expander("View Dataset Columns and Data Types"):

    information = pd.DataFrame({
        "Column": filtered_df.columns,
        "Data Type": filtered_df.dtypes.astype(str).values,
        "Missing Values": filtered_df.isna().sum().values
    })

    st.dataframe(information, use_container_width=True)

# -------------------------------------------------
# Module 2: Inventory Data Preprocessing
# -------------------------------------------------
st.header("2. Inventory Data Preprocessing")

missing_values = int(filtered_df.isna().sum().sum())
duplicate_values = int(filtered_df.duplicated().sum())

p1, p2, p3 = st.columns(3)

p1.metric("Missing Values", f"{missing_values:,}")
p2.metric("Duplicate Rows", f"{duplicate_values:,}")
p3.metric(
    "Complete Rows",
    f"{int((~filtered_df.isna().any(axis=1)).sum()):,}"
)

st.subheader("Missing Values by Column")

missing_table = filtered_df.isna().sum().reset_index()
missing_table.columns = ["Column", "Missing Values"]

missing_table = missing_table[
    missing_table["Missing Values"] > 0
]

if missing_table.empty:
    st.success("No missing values found.")
else:
    st.dataframe(missing_table, use_container_width=True)

st.caption(
    "This section displays the data quality status "
    "of the processed Module 6 output."
)

# -------------------------------------------------
# Module 3: Stock Movement Analysis
# -------------------------------------------------
st.header("3. Stock Movement Analysis")

m3_left, m3_right = st.columns(2)

with m3_left:

    if "Inventory Level" in filtered_df.columns:

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=filtered_df,
            x="Inventory Level",
            kde=True,
            ax=ax
        )

        ax.set_title("Inventory Level Distribution")
        ax.set_xlabel("Inventory Level")
        ax.set_ylabel("Frequency")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Inventory Level column not available.")

with m3_right:

    if "Units Sold" in filtered_df.columns:

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            data=filtered_df,
            x="Units Sold",
            kde=True,
            ax=ax
        )

        ax.set_title("Units Sold Distribution")
        ax.set_xlabel("Units Sold")
        ax.set_ylabel("Frequency")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Units Sold column not available.")

# Inventory vs Sales
if {"Units Sold", "Inventory Level"}.issubset(filtered_df.columns):

    fig, ax = plt.subplots(figsize=(9, 4))

    if "Anomaly_Status" in filtered_df.columns:

        sns.scatterplot(
            data=filtered_df,
            x="Units Sold",
            y="Inventory Level",
            hue="Anomaly_Status",
            alpha=0.6,
            ax=ax
        )

    else:

        sns.scatterplot(
            data=filtered_df,
            x="Units Sold",
            y="Inventory Level",
            alpha=0.6,
            ax=ax
        )

    ax.set_title("Inventory Level vs Units Sold")

    st.pyplot(fig)
    plt.close(fig)

# Units Sold vs Units Ordered
if {"Units Sold", "Units Ordered"}.issubset(filtered_df.columns):

    sales_order_data = pd.DataFrame({
        "Type": ["Units Sold", "Units Ordered"],
        "Quantity": [
            pd.to_numeric(
                filtered_df["Units Sold"], errors="coerce"
            ).sum(),
            pd.to_numeric(
                filtered_df["Units Ordered"], errors="coerce"
            ).sum()
        ]
    })

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.barplot(
        data=sales_order_data,
        x="Type",
        y="Quantity",
        ax=ax
    )

    ax.set_title("Units Sold vs Units Ordered")

    st.pyplot(fig)
    plt.close(fig)

# -------------------------------------------------
# Module 4: Inventory Feature Engineering
# -------------------------------------------------
st.header("4. Inventory Feature Engineering")

engineered_features = [
    "Stock Movement",
    "Demand Difference",
    "Inventory Ratio",
    "Year",
    "Month",
    "Day",
    "Day of Week",
    "Sales Difference",
    "Discount Impact"
]

available_features = [
    col for col in engineered_features
    if col in filtered_df.columns
]

if available_features:

    st.subheader("Engineered Features")

    st.write(available_features)

    st.dataframe(
        filtered_df[available_features].head(10),
        use_container_width=True
    )

else:

    st.info(
        "Engineered feature columns are not available "
        "in this output file."
    )

# Average Inventory by Category
if {"Category", "Inventory Level"}.issubset(filtered_df.columns):

    category_inventory = (
        filtered_df.groupby("Category", as_index=False)
        ["Inventory Level"]
        .mean()
        .sort_values("Inventory Level", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(
        data=category_inventory,
        x="Category",
        y="Inventory Level",
        ax=ax
    )

    ax.set_title("Average Inventory Level by Category")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

# -------------------------------------------------
# Module 5: Anomaly Detection Model Development
# -------------------------------------------------
st.header("5. Anomaly Detection Model Development")

st.write(
    "Module 5 uses Isolation Forest and DBSCAN "
    "to identify unusual inventory records."
)

model_counts = []

if "Isolation_Forest_Anomaly" in filtered_df.columns:

    isolation_count = (
        pd.to_numeric(
            filtered_df["Isolation_Forest_Anomaly"],
            errors="coerce"
        ) == -1
    ).sum()

    model_counts.append({
        "Model": "Isolation Forest",
        "Anomalies": int(isolation_count)
    })

if "DBSCAN_Anomaly" in filtered_df.columns:

    dbscan_count = (
        pd.to_numeric(
            filtered_df["DBSCAN_Anomaly"],
            errors="coerce"
        ) == -1
    ).sum()

    model_counts.append({
        "Model": "DBSCAN",
        "Anomalies": int(dbscan_count)
    })

if model_counts:

    comparison = pd.DataFrame(model_counts)

    st.dataframe(
        comparison,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        data=comparison,
        x="Model",
        y="Anomalies",
        ax=ax
    )

    ax.set_title("Isolation Forest vs DBSCAN")
    ax.set_ylabel("Anomaly Records")

    st.pyplot(fig)
    plt.close(fig)

else:

    st.warning(
        "Model result columns are missing. "
        "Please check Module 5 and Module 6."
    )

# -------------------------------------------------
# Module 6: Inventory Irregularity Identification
# -------------------------------------------------
st.header("6. Inventory Irregularity Identification")

if "Anomaly_Status" not in filtered_df.columns:

    st.error(
        "Anomaly_Status column is missing. "
        "Please run Module 6 again."
    )

    st.stop()

total_records = len(filtered_df)

anomaly_count = int(
    (filtered_df["Anomaly_Status"] == "Anomaly").sum()
)

normal_count = int(
    (filtered_df["Anomaly_Status"] == "Normal").sum()
)

anomaly_percentage = (
    anomaly_count / total_records * 100
    if total_records else 0
)

a1, a2, a3, a4 = st.columns(4)

a1.metric("Total Records", f"{total_records:,}")
a2.metric("Anomaly Records", f"{anomaly_count:,}")
a3.metric("Normal Records", f"{normal_count:,}")
a4.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

# Anomaly Chart
fig, ax = plt.subplots(figsize=(7, 4))

sns.countplot(
    data=filtered_df,
    x="Anomaly_Status",
    order=["Normal", "Anomaly"],
    ax=ax
)

ax.set_title("Normal vs Anomaly Records")
ax.set_xlabel("Anomaly Status")
ax.set_ylabel("Number of Records")

st.pyplot(fig)
plt.close(fig)

# Identified Anomalies
st.subheader("Identified Inventory Anomalies")

anomaly_data = filtered_df[
    filtered_df["Anomaly_Status"] == "Anomaly"
]

st.write(f"Anomaly records found: {len(anomaly_data):,}")

st.dataframe(
    anomaly_data.head(100),
    use_container_width=True
)

# -------------------------------------------------
# Download Results
# -------------------------------------------------
st.subheader("Download Results")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Anomaly Results CSV",
    data=csv_data,
    file_name="anomaly_results.csv",
    mime="text/csv"
)

# -------------------------------------------------
# Final Status
# -------------------------------------------------
st.success(
    "Retail Inventory Anomaly Detection Dashboard "
    "Loaded Successfully!"
)

st.caption(
    "Anomaly records are model-flagged records for review; "
    "they are not automatically confirmed inventory errors."
)
