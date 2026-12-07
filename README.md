# Stock Market Analysis and Predictions
This project uses historical stock-market data from the SIP feed sourced from the Alpaca Trading API, Apache HDFS, PySpark, and Spark MLlib to predict stock price movement (direction and percentage yield) over the next five trading days. An interactive frontend application developed using Streamlit features a dashboard that displays price charts, model forecasts, stock recommendations, historical one-year returns, rankings, and model evaluation results.

## 1. Requirements
- Python 3.13
- Streamlit, pandas, and Plotly
- (For regeneration): Spark/PySpark, Java, HDFS

## 2. Running the streamlit application
- Clone the repository
- From the root directory, run:
py -3.13 -m streamlit run frontend/app.py
- Open **http://localhost:8501** in your webbrowser and enter a stock symbol, e.g. 'AAPL' in the sidebar to view predictions and analytics

## 3. Regenerating data
- Requires Unbuntu and Windows WSL if running on a Windows machine
- Follow "HDFS_Setup.txt" in the backend directory for a general guideline of how to setup HDFS on your Windows machine
- Afterwards, you can edit export_history.py, backend/inference.py, model/annual_yield.py, and model/final_test.py to update csv/json files that influence results in the frontend dashboard

## 4. Model retraining
- With the feature data (personal message for access) loaded into HDFS, you can retrain the GBDT classifier and regressor by running model/GBDTModel.py
- The trained classifier and regressor are saved to model/final/
  
## 5. General details
- **Models:** Gradient-Boosted Tree classifier and regressor.
- **Prediction horizon:** Five trading sessions (days).
- **Data splits:** Training (2016–2022), validation (2023–2024), and testing (2025–2026).
- **Annual performance:** Historical one-year price return and annualized yield forecast which is a hypothetical extrapolation of the five-day prediction.
- **Recommendations:** Rule-based Buy/Increase/Keep/Reduce/Sell outputs from model predictions.
- **Limitations:** Predictions use historical snapshots and have limited demonstrated model accuracy. Predictions are for educational purposes only. Returns do not include dividends or trading costs.
