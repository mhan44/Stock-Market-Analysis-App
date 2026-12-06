"""
Phase 5: Application frontend: interactive predictions and visualizations developed using Streamlit
"""

import streamlit as st

#1. Page config
st.set_page_config(page_title="Stock Market Analysis", layout="wide")
st.title("Stock Market Analysis & Predictions")
st.caption("DATA 603 - Historical stock market analysis and predictions using Python, Apache Spark, and MLlib")

#3. Sidebar: Stock selection
st.sidebar.header("Stock Selection")

symbol = st.sidebar.text_input(
    "Enter stock symbol",
    value="AAPL",
    placeholder="e.g. AAPL, MSFT, NVDA"
).strip().upper()

if not symbol:
    st.warning("Please enter a stock symbol.")
    st.stop()

#4. Dashboard navigation
overview_tab, chart_tab, ranking_tab, methodology_tab = st.tabs([
    "Overview",
    "Historical Prices",
    "Stock Rankings",
    "Model & Assumptions"
])

#5. Overview
with overview_tab:
    st.header(f"{symbol} — Stock Analysis")
    st.subheader("Five-Trading-Session Forecast")

    st.info(
        "Prediction results will appear here once "
        "the saved model outputs are connected."
    )

#6. Historical prices
with chart_tab:
    st.header(f"{symbol} — Historical Stock Prices")
    
    st.info("Historical price chart will appear here.")

#7. Rankings
with ranking_tab:
    st.header("Stock Performance Rankings")

    st.subheader("Top 5 Best Performing Stocks")
    st.subheader("Top 5 Worst Performing Stocks")

# 8. Model information
with methodology_tab:
    st.header("Model Methodology")

    st.write("**Classifier:** Gradient-Boosted Tree (GBTClassifier)")
    st.write("**Regressor:** Gradient-Boosted Tree (GBTRegressor)")
    st.write("**Prediction horizon:** Five trading sessions")
    st.write("**Training period:** 2016–2022")
    st.write("**Validation period:** 2023–2024")

    st.warning(
        "Predictions are experimental and should not be "
        "interpreted as reliable investment advice."
    )