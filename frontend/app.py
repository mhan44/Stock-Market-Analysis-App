"""
Phase 5: Application frontend: interactive predictions and visualizations developed using Streamlit
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import json 

#1. Page config
st.set_page_config(page_title="Stock Market Analysis", layout="wide")
st.title("Stock Market Analysis & Predictions")
st.caption("DATA 603 - Historical stock market analysis and predictions using Python, Apache Spark, and MLlib")

#2. Load historical data and model predictions
DATA_DIR = Path(__file__).resolve().parent / "data"
HISTORY_PATH = DATA_DIR / "stock_history.csv"
PREDICTIONS_PATH = DATA_DIR / "predictions.csv"
ANNUAL_PATH = DATA_DIR / "annual_returns.csv" #Load annual stock returns
METRICS_PATH = DATA_DIR / "model_metrics.json" #Load model evaluation metrics

@st.cache_data
def load_metrics(path, modified_time):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

if METRICS_PATH.exists():
    model_metrics = load_metrics(
        str(METRICS_PATH),
        METRICS_PATH.stat().st_mtime
    )
else:
    model_metrics = None

@st.cache_data
def load_annual_returns(path, modified_time):
    return pd.read_csv(path, parse_dates=["trade_date"])

if ANNUAL_PATH.exists():
    annual_returns = load_annual_returns(str(ANNUAL_PATH), ANNUAL_PATH.stat().st_mtime)
else:
    annual_returns = pd.DataFrame()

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

owns_stock = st.sidebar.checkbox(
    "I currently own this stock",
    value=True
)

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
    st.subheader("Five-Trading-Day Forecast")

    stock_prediction = predictions[predictions["symbol"] == symbol] if not predictions.empty else pd.DataFrame()

    if stock_prediction.empty:
        st.info("No prediction available for this stock. Run inference.py to generate predictions.")

    else:
        result = stock_prediction.iloc[0]

        predicted_direction = result["predicted_direction"]
        return_5d = result["predicted_return_5d_percent"]
        future_close = result["predicted_close_5d"]
        prediction_date = result["prediction_date"]

        direction = "Increase" if predicted_direction == 1.0 else "Flat / Decrease"

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted Direction", direction)

        with col2:
            st.metric("Predicted 5-Day Return", f"{return_5d:+.2f}%")

        with col3:
            st.metric("Predicted Closing Price", f"${future_close:,.2f}")

        st.caption(
            f"Prediction based on historical data through {prediction_date:%Y-%m-%d}. "
            "The forecast is for five subsequent trading days."
        )

        if prediction_date.date() != latest_date.date():
            st.warning("The prediction date and historical chart's latest date do not match. Regenerate the exported datasets.")

        #Recommendation logic: Combine classifier and regressor predictions
        if pd.isna(predicted_direction) or pd.isna(return_5d):
            recommendation = "Unavailable"
            explanation = "Insufficient model prediction data."

        elif predicted_direction == 1.0 and return_5d > 0:
            if return_5d >= 2:
                recommendation = "Increase" if owns_stock else "Buy"
                explanation = "Both models predict an increase, with an expected return of at least 2%."

            else:
                recommendation = "Keep" if owns_stock else "Wait"
                explanation = "Both models predict an increase, but the expected return is relatively small."

        elif predicted_direction == 0.0 and return_5d <= 0:
            if return_5d <= -5:
                recommendation = "Sell" if owns_stock else "Avoid"
                explanation = "Both models indicate a decrease, with an expected loss of at least 5%."

            elif return_5d <= -2:
                recommendation = "Reduce" if owns_stock else "Avoid"
                explanation = "Both models indicate a decrease, with an expected loss between 2% and 5%."

            else:
                recommendation = "Keep" if owns_stock else "Wait"
                explanation = "Both models indicate a relatively small decrease or no change."

        else:
            recommendation = "Keep" if owns_stock else "Wait"
            explanation = "The classifier and regressor disagree, so the recommendation is conservative."

        #Display final recommendation
        st.divider()
        st.subheader("Model Recommendation")

        st.metric("Recommended Action", recommendation)
        st.write(f"**Reason:** {explanation}")

        st.warning(
            "This recommendation is generated using experimental ML models and simple rules for educational use only."
        )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Latest Closing Price", f"${latest_close:,.2f}")

    with col2:
        st.metric("Last Trading Date", latest_date.strftime("%Y-%m-%d"))

    with col3:
        st.metric("Available Historical Records", f"{len(stock_data):,}")

        #Historical one-year return
    st.divider()
    st.subheader("Annual Stock Performance")

    annual_stock = annual_returns[annual_returns["symbol"] == symbol] if not annual_returns.empty else pd.DataFrame()

    if annual_stock.empty:
        st.info("Historical one-year return unavailable for this stock.")

    else:
        historical_return = annual_stock.iloc[0]["annual_return_percent"]

        st.metric(
            "Historical 1-Year Price Return",
            f"{historical_return:+.2f}%"
        )

        #Illustrative annualized forecast from predicted five-day return
        st.subheader("Illustrative Annualized Model Forecast")

        if not stock_prediction.empty:
            if pd.notna(return_5d) and return_5d > -100:
                annualized_return = 100.0 * ((1.0 + return_5d / 100.0) ** (252.0 / 5.0) - 1.0)

                st.metric(
                    "Annualized Return Estimate",
                    f"{annualized_return:+,.2f}%"
                )

                st.caption(
                    "Assumes the predicted five-day return repeats and compounds "
                    "throughout 252 trading days (hypothetical)."
                )

            else:
                st.info("Annualized forecast unavailable for this stock.")

        else:
            st.info("Annualized forecast unavailable without model predictions.")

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

    #Historical stock prices
    fig = px.line(
        chart_data,
        x="trade_date",
        y="close",
        title=f"{symbol} Historical Prices and Five-Day Forecast",
        labels={
            "trade_date": "Trading Date",
            "close": "Closing Price (USD)"
        }
    )

    fig.update_traces(name="Historical Close", showlegend=True)

    #Add predicted closing price to historical chart
    stock_prediction = predictions[predictions["symbol"] == symbol] if not predictions.empty else pd.DataFrame()

    if not stock_prediction.empty:
        result = stock_prediction.iloc[0]

        prediction_date = result["prediction_date"]
        predicted_close = result["predicted_close_5d"]
        predicted_return = result["predicted_return_5d_percent"]

        #Plot only if predictions correspond to the latest historical record
        if (
            pd.notna(predicted_close)
            and pd.Timestamp(prediction_date).normalize() == pd.Timestamp(latest_date).normalize()
        ):
            #Approximate fifth future trading day (weekdays only)
            future_date = latest_date + pd.offsets.BDay(5)

            #Dashed line connecting latest closing price to predicted price
            fig.add_scatter(
                x=[latest_date, future_date],
                y=[latest_close, predicted_close],
                mode="lines+markers",
                name="Five-Day Forecast",
                line=dict(color="orange", width=3, dash="dash"),
                marker=dict(size=9, color="orange"),
                hovertemplate="Date: %{x}<br>Price: $%{y:.2f}<extra>Forecast</extra>"
            )

            #Mark where historical observations end
            fig.add_vline(
                x=latest_date.timestamp() * 1000,
                line_dash="dot",
                line_color="gray"
            )

            st.caption(
                f"Predicted five-day return: {predicted_return:+.2f}% | "
                f"Predicted closing price: ${predicted_close:,.2f}"
            )

        else:
            st.warning("Prediction data is outdated or unavailable. Regenerate predictions.csv.")

    fig.update_layout(
        hovermode="x unified",
        xaxis_title="Trading Date",
        yaxis_title="Closing Price (USD)",
        legend_title="Data Type"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Historical prices through {latest_date:%Y-%m-%d}. "
        "Endpoint is ~5 trading days ahead, holidays not accounted for. Prediction is not real-time."
    )

    with st.expander("View Historical Records"):
        st.dataframe(
            stock_data.sort_values("trade_date", ascending=False).head(20),
            hide_index=True
        )

#7. Rankings
with ranking_tab:
    st.header("Stock Performance Rankings")
    st.caption("Ranked by historical price return over approximately 252 trading days.")

    if annual_returns.empty:
        st.info("Annual performance data unavailable. Run annual_returns.py first.")

    else:
        #Top 5 highest historical annual returns
        best_5 = annual_returns.nlargest(5, "annual_return_percent").copy()

        #Top 5 lowest historical annual returns
        worst_5 = annual_returns.nsmallest(5, "annual_return_percent").copy()

        #Format results for display
        for dataset in [best_5, worst_5]:
            dataset["annual_return_percent"] = dataset["annual_return_percent"].map(
                lambda value: f"{value:+.2f}%"
            )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Top 5 Best Performing Stocks")

            st.dataframe(
                best_5[["symbol", "annual_return_percent"]].rename(
                    columns={
                        "symbol": "Stock",
                        "annual_return_percent": "1-Year Return"
                    }
                ),
                hide_index=True
            )

        with col2:
            st.subheader("Top 5 Worst Performing Stocks")

            st.dataframe(
                worst_5[["symbol", "annual_return_percent"]].rename(
                    columns={
                        "symbol": "Stock",
                        "annual_return_percent": "1-Year Return"
                    }
                ),
                hide_index=True
            )

    st.caption(
        "Ranked by historical price returns, not predicted returns (excluded stocks without enough history)."
    )

#8. Model information
with methodology_tab:
    st.header("Model Methodology")

    st.write("**Classifier:** Gradient-Boosted Tree (GBTClassifier)")
    st.write("**Regressor:** Gradient-Boosted Tree (GBTRegressor)")
    st.write("**Prediction horizon:** Five trading sessions (days)")
    st.write("**Training period:** 2016–2022")
    st.write("**Validation period:** 2023–2024")
    st.write("**Testing period:** 2025–2026")

    if model_metrics is not None:
        #Final test performance
        st.divider()
        st.subheader("Model Evaluation — Final Test Set")

        classification = model_metrics.get("classification", {})
        regression = model_metrics.get("regression", {})

        if classification:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Classification AUC", f"{classification['auc']:.4f}")

            with col2:
                st.metric("Classification Accuracy", f"{classification['accuracy']:.2%}")

            with col3:
                st.metric("Baseline Accuracy", f"{classification['baseline_accuracy']:.2%}")

        #Regression performance compared against baseline
        if regression:
            comparison = pd.DataFrame({
                "Model": ["GBTRegressor", "Zero-Return Baseline"],
                "RMSE": [regression["rmse"], regression["baseline_rmse"]],
                "MAE": [regression["mae"], regression["baseline_mae"]]
            })

            fig_regression = px.bar(
                comparison.melt(id_vars="Model", var_name="Metric", value_name="Error"),
                x="Metric",
                y="Error",
                color="Model",
                barmode="group",
                title="Regression Model vs. Baseline",
                labels={"Error": "Error (percentage points)"}
            )

            st.plotly_chart(fig_regression, use_container_width=True)
            st.caption("Lower regression error is better. All results shown are from the final test set.")

        #Confusion matrix
        st.divider()
        st.subheader("Classification Confusion Matrix")

        cm = model_metrics.get("confusion_matrix")

        if cm is not None and all(key in cm for key in ["tn", "fp", "fn", "tp"]):
            cm_values = [
                [cm["tn"], cm["fp"]],
                [cm["fn"], cm["tp"]]
            ]

            fig_cm = px.imshow(
                cm_values,
                x=["Predicted Decrease", "Predicted Increase"],
                y=["Actual Decrease", "Actual Increase"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="GBTClassifier Confusion Matrix"
            )

            fig_cm.update_layout(xaxis_title="Predicted Class", yaxis_title="Actual Class")
            st.plotly_chart(fig_cm, use_container_width=True)

        else:
            st.info("Confusion matrix not found in model_metrics.json.")

        #ROC curve
        st.divider()
        st.subheader("Receiver Operating Characteristic (ROC)")

        roc_data = pd.DataFrame(model_metrics.get("roc_curve", []))

        if not roc_data.empty and {"fpr", "tpr"}.issubset(roc_data.columns):
            auc = classification.get("auc")
            title = f"GBTClassifier ROC Curve (AUC = {auc:.4f})" if auc is not None else "GBTClassifier ROC Curve"

            fig_roc = px.line(
                roc_data,
                x="fpr",
                y="tpr",
                title=title,
                labels={"fpr": "False Positive Rate", "tpr": "True Positive Rate"}
            )

            fig_roc.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(dash="dash", color="gray")
            )

            fig_roc.update_layout(xaxis_range=[0, 1], yaxis_range=[0, 1])
            st.plotly_chart(fig_roc, use_container_width=True)
            st.caption("The ROC curve uses binned probability scores; the diagonal represents random ranking.")

        else:
            st.info("ROC curve not found in model_metrics.json.")

        #Feature importance
        st.divider()
        st.subheader("Model Feature Importance")

        importance = model_metrics.get("feature_importance", {})

        if "classifier" in importance and "regressor" in importance:
            col1, col2 = st.columns(2)

            with col1:
                cls_importance = pd.DataFrame(importance["classifier"]).sort_values("importance")
                fig_cls = px.bar(
                    cls_importance,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="GBTClassifier Feature Importance",
                    labels={"importance": "Importance Score", "feature": "Feature"}
                )
                st.plotly_chart(fig_cls, use_container_width=True)

            with col2:
                reg_importance = pd.DataFrame(importance["regressor"]).sort_values("importance")
                fig_reg = px.bar(
                    reg_importance,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="GBTRegressor Feature Importance",
                    labels={"importance": "Importance Score", "feature": "Feature"}
                )
                st.plotly_chart(fig_reg, use_container_width=True)

            st.caption("Feature importance measures relative contributions to tree splits, not causal effects.")

        else:
            st.info("Feature importance data not found in model_metrics.json.")

    else:
        st.info("Model metrics unavailable. Run model/final_test.py to generate model_metrics.json.")

    st.warning(
        "Predictions are experimental and produced for educational purposes only."
    )