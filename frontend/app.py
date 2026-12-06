"""
Phase 5: Application frontend: interactive predictions and visualizations developed using Streamlit
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

#1. Page config
st.set_page_config(page_title="Stock Market Analysis", layout="wide")
st.title("Stock Market Analysis & Predictions")
st.caption("DATA 603 - Historical stock market analysis and predictions using Python, Apache Spark, and MLlib")

#2. Load historical data and model predictions
DATA_DIR = Path(__file__).resolve().parent / "data"
HISTORY_PATH = DATA_DIR / "stock_history.csv"
PREDICTIONS_PATH = DATA_DIR / "predictions.csv"

@st.cache_data
def load_history(path, modified_time):
    return pd.read_csv(path, parse_dates=["trade_date"])

@st.cache_data
def load_predictions(path, modified_time):
    return pd.read_csv(path, parse_dates=["prediction_date"])

if not HISTORY_PATH.exists():
    st.error("Historical dataset not found. Run export_history.py first.")
    st.stop()

history = load_history(str(HISTORY_PATH), HISTORY_PATH.stat().st_mtime)

if PREDICTIONS_PATH.exists():
    predictions = load_predictions(str(PREDICTIONS_PATH), PREDICTIONS_PATH.stat().st_mtime)
else:
    predictions = pd.DataFrame()

available_symbols = sorted(history["symbol"].dropna().unique())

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

if symbol not in available_symbols:
    st.warning(f"Stock symbol '{symbol}' was not found in the dataset.")
    st.stop()

#Retrieve selected stock's historical records
stock_data = history[history["symbol"] == symbol].sort_values("trade_date").copy()
latest = stock_data.iloc[-1]
latest_close = latest["close"]
latest_date = latest["trade_date"]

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

    stock_prediction = predictions[predictions["symbol"] == symbol] if not predictions.empty else pd.DataFrame()

    if stock_prediction.empty:
        st.info("No prediction available for this stock. Run inference.py to generate predictions.")

    else:
        result = stock_prediction.iloc[0]

        direction = "Increase" if result["predicted_direction"] == 1.0 else "Flat / Decrease"
        return_5d = result["predicted_return_5d_percent"]
        future_close = result["predicted_close_5d"]
        prediction_date = result["prediction_date"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted Direction", direction)

        with col2:
            st.metric("Predicted 5-Day Return", f"{return_5d:+.2f}%")

        with col3:
            st.metric("Predicted Closing Price", f"${future_close:,.2f}")

        st.caption(
            f"Prediction based on historical data through {prediction_date:%Y-%m-%d}. "
            "The forecast is for five subsequent trading sessions, not a real-time prediction."
        )

        if prediction_date.date() != latest_date.date():
            st.warning("The prediction date and historical chart's latest date do not match. Regenerate the exported datasets.")

        st.info("Buy/Sell/Keep recommendations will be implemented in Step 4.")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Latest Closing Price", f"${latest_close:,.2f}")

    with col2:
        st.metric("Last Trading Date", latest_date.strftime("%Y-%m-%d"))

    with col3:
        st.metric("Available Historical Records", f"{len(stock_data):,}")

#6. Historical prices
with chart_tab:
    st.header(f"{symbol} — Historical Stock Prices")

    period = st.select_slider(
        "Historical Period",
        options=["1M", "3M", "6M", "1Y"],
        value="1Y"
    )

    days = {
        "1M": 31,
        "3M": 92,
        "6M": 183,
        "1Y": 365
    }

    cutoff = latest_date - pd.Timedelta(days=days[period])
    chart_data = stock_data[stock_data["trade_date"] >= cutoff]

    fig = px.line(
        chart_data,
        x="trade_date",
        y="close",
        title=f"{symbol} Closing Price — {period}",
        labels={
            "trade_date": "Trading Date",
            "close": "Closing Price (USD)"
        }
    )

    fig.update_layout(hovermode="x unified")

    st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Historical closing prices through {latest_date:%Y-%m-%d}. Data is not real-time.")

    with st.expander("View Historical Records"):
        st.dataframe(
            stock_data.sort_values("trade_date", ascending=False).head(20),
            hide_index=True
        )

#7. Rankings
with ranking_tab:
    st.header("Stock Performance Rankings")

    st.subheader("Top 5 Best Performing Stocks")
    st.subheader("Top 5 Worst Performing Stocks")

#8. Model information
with methodology_tab:
    st.header("Model Methodology")

    st.write("**Classifier:** Gradient-Boosted Tree (GBTClassifier)")
    st.write("**Regressor:** Gradient-Boosted Tree (GBTRegressor)")
    st.write("**Prediction horizon:** Five trading sessions (days)")
    st.write("**Training period:** 2016–2022")
    st.write("**Validation period:** 2023–2024")

    st.warning(
        "Predictions are experimental and should not be "
        "interpreted as reliable investment advice."
    )