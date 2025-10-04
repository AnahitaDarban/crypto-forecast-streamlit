import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(page_title="Crypto Forecast Dashboard", layout="wide")
st.title("📈 Crypto Pair Forecasting Dashboard (BTC/ETH)")

# --- Load Preprocessed Data and Trained Model ---
@st.cache_data
def load_data():
    return pd.read_csv("btc_eth_merged.csv")

@st.cache_resource
def load_model():
    return xgb.XGBRegressor().load_model("xgb_btc_eth_model")

# --- Load Resources ---
df = load_data()
model = xgb.XGBRegressor()
model.load_model("xgb_btc_eth_model")

# --- Feature Selection ---
feature_cols = ['eth_open', 'eth_high', 'eth_low', 'eth_close', 'eth_volume']
target_col = 'btc_eth_ratio'

X = df[feature_cols]
y_true = df[target_col]
y_pred = model.predict(X)

# --- Calculate Metrics ---
mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)
r2 = r2_score(y_true, y_pred)

# --- Layout ---
st.markdown("### 🔍 Model Evaluation Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("MAE (Mean Absolute Error)", f"{mae:.4f}")
col2.metric("RMSE (Root Mean Squared Error)", f"{rmse:.4f}")
col3.metric("R² Score", f"{r2:.4f}")

# --- Line Plot: Actual vs Predicted ---
st.markdown("### 📉 BTC/ETH Ratio - Actual vs Predicted")
results_df = pd.DataFrame({
    'Index': np.arange(len(y_true)),
    'Actual': y_true,
    'Predicted': y_pred
})
fig = px.line(results_df, x='Index', y=['Actual', 'Predicted'],
              labels={'value': 'BTC/ETH Ratio', 'variable': 'Legend'},
              title="Actual vs Predicted BTC/ETH Ratio Over Time")
fig.update_layout(legend=dict(x=0.85, y=0.95))
st.plotly_chart(fig, use_container_width=True)

# --- Residual Plot ---
st.markdown("### 📊 Residual Analysis")
residuals = y_true - y_pred
fig2 = px.histogram(residuals, nbins=50, title="Residual Distribution",
                    labels={'value': 'Residuals'}, marginal="rug")
st.plotly_chart(fig2, use_container_width=True)

# --- Summary Section ---
st.markdown("### 📝 Summary")
st.info("""
- The dashboard uses a pre-trained XGBoost model to predict the BTC/ETH price ratio.
- Visualizations show model performance through actual vs predicted and residual plots.
- Data is loaded directly and no file upload is required by the user.
""")
