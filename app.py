
import streamlit as st
import pandas as pd

from knn_classifier import run_knn_classifier

st.set_page_config(
    page_title="KNN Classification Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📱 iPhone Sales - KNN Classification Dashboard")

# =========================================
# LOAD DATASET
# =========================================

st.header("Step 1️⃣ - Load Dataset")

df = pd.read_csv("iphone_sales_dataset.csv")

st.success("Dataset Loaded Successfully")

st.dataframe(df, use_container_width=True)

# =========================================
# CLEAN DATASET
# =========================================

st.header("Step 2️⃣ - Clean Dataset")

clean_df = df.copy()

numeric_columns = clean_df.select_dtypes(include='number').columns

for col in numeric_columns:
    clean_df[col] = clean_df[col].fillna(clean_df[col].mean())

clean_df = clean_df.drop_duplicates()

st.success("Dataset Cleaned Successfully")

st.dataframe(clean_df, use_container_width=True)

numeric_df = clean_df.select_dtypes(include='number')

# =========================================
# RUN KNN
# =========================================

run_knn_classifier(numeric_df)
