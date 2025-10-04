# BTC/ETH Prediction Dashboard (XGBoost + Streamlit)

Predict the BTC/ETH price ratio with a lightweight ML pipeline and an interactive Streamlit app. This repository includes a training/evaluation notebook, a runnable dashboard, and simple utilities for loading data and visualizing forecasts.

> **Disclaimer**: This project is for learning and demonstration purposes only. This is not financial advice.

---

## Features
- **XGBoost** regression model for BTC/ETH ratio forecasting
- **Streamlit** dashboard for interactive charts, inputs, and predictions
- Walk-through **Jupyter notebook** for training, EDA, and evaluation
- Metrics (MAE/RMSE/MAPE) + residual and error plots
- Clean project layout and reproducible environment

---

## Project Structure
```
.
├─ Dashboard.py                 # Main Streamlit app
├─ DashboardXGBoost.py          # (Optional) alt dashboard / experiments
├─ notebooks/
│  └─ Crypto_Prediction_XGBoost_Model.ipynb  # Training & EDA notebook
├─ requirements.txt             # Python dependencies
├─ .gitignore                   # Git ignores (venv, checkpoints, etc.)
└─ README.md
```
> If you keep local datasets or models, place them under `data/` and `models/` and **do not** commit large files (>100 MB) to Git.

---

## Quick Start

### 1) Clone and set up
```bash
git clone https://github.com/AnahitaDarban/crypto-forecast-streamlit.git
cd crypto-forecast-streamlit

# (recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Run the Streamlit app
```bash
# Default entry point
streamlit run Dashboard.py

# (or) if you prefer the alternative dashboard
# streamlit run DashboardXGBoost.py
```
Then open the URL shown in your terminal (usually http://localhost:8501).

---

## Data Source

This project uses the **BTC & ETH 1‑Minute Price History** dataset by **Patrick Gendotti** on Kaggle:  
https://www.kaggle.com/datasets/patrickgendotti/btc-and-eth-1min-price-history

### Download with Kaggle CLI
1. Install the CLI:
```bash
pip install kaggle
```
2. Place your `kaggle.json` API token under:
- **Windows**: `%USERPROFILE%\.kaggle\kaggle.json`
- **macOS/Linux**: `~/.kaggle/kaggle.json`  
(Ensure file permissions are `600` on macOS/Linux: `chmod 600 ~/.kaggle/kaggle.json`)

3. Download the dataset into the `data/` folder:
```bash
mkdir -p data
kaggle datasets download -d patrickgendotti/btc-and-eth-1min-price-history -p data
cd data && unzip -o btc-and-eth-1min-price-history.zip && cd ..
```

> **Tip:** Keep large/raw data out of Git. Add `data/` to `.gitignore` (already included) and, if needed, commit only a tiny sample under `data/sample/` for demos.

### Preparing a daily BTC/ETH ratio CSV
If your dashboard expects daily data, you can aggregate the 1‑minute price series to daily close and build the ratio:

```python
# scripts/prepare_daily_ratio.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# Option A: two separate CSVs (e.g., BTC_1min.csv and ETH_1min.csv)
btc_path = next(DATA_DIR.glob("*BTC*.csv"), None)
eth_path = next(DATA_DIR.glob("*ETH*.csv"), None)

if btc_path and eth_path:
    def load_close(path):
        df = pd.read_csv(path)
        # Try common time column names
        ts_col = next((c for c in ["time", "timestamp", "date", "datetime"] if c in df.columns), None)
        close_col = next((c for c in ["close", "Close", "price"] if c in df.columns), None)
        if ts_col is None or close_col is None:
            raise ValueError(f"Could not find time/close columns in {path.name}")
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.set_index(ts_col).sort_index()
        return df[close_col].astype(float)

    btc_close = load_close(btc_path).resample("1D").last().rename("btc_close")
    eth_close = load_close(eth_path).resample("1D").last().rename("eth_close")
    daily = pd.concat([btc_close, eth_close], axis=1).dropna()
else:
    # Option B: single CSV with a 'symbol' column
    any_csv = next(DATA_DIR.glob("*.csv"))
    df = pd.read_csv(any_csv)
    ts_col = next((c for c in ["time", "timestamp", "date", "datetime"] if c in df.columns), None)
    close_col = next((c for c in ["close", "Close", "price"] if c in df.columns), None)
    sym_col = next((c for c in ["symbol", "Symbol", "ticker"] if c in df.columns), None)
    if ts_col is None or close_col is None or sym_col is None:
        raise ValueError("Expected columns not found (time/close/symbol).")
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df[[ts_col, sym_col, close_col]].dropna()
    piv = (df.pivot_table(index=ts_col, columns=sym_col, values=close_col)
             .resample("1D").last())
    # Try common tickers
    btc_col = next((c for c in piv.columns if str(c).upper().startswith("BTC")), None)
    eth_col = next((c for c in piv.columns if str(c).upper().startswith("ETH")), None)
    daily = piv[[btc_col, eth_col]].rename(columns={btc_col: "btc_close", eth_col: "eth_close"}).dropna()

daily["ratio"] = daily["btc_close"] / daily["eth_close"]
daily.index.name = "date"
daily.to_csv(DATA_DIR / "btc_eth_daily_ratio.csv")
print("Wrote:", DATA_DIR / "btc_eth_daily_ratio.csv")
```

Run it (after downloading data):
```bash
python scripts/prepare_daily_ratio.py
```

This will create `data/btc_eth_daily_ratio.csv` that the app/notebook can read.

---

## Model Overview
- **Algorithm**: XGBoost Regressor  
- **Target**: BTC/ETH ratio (can be next-day or next-step depending on your configuration)  
- **Typical Features** (example):
  - Lagged values of ratio (t-1, t-2, …)
  - Rolling statistics (mean, std, min/max)
  - Percentage returns and volatility windows
  - Calendar/time features (day of week, month)  
- **Evaluation**: MAE, RMSE, MAPE; residual diagnostics and plots

> Adjust feature engineering windows and lags in the notebook to trade off bias/variance.

---

## Reproduce the Training
Open the notebook and run cells top-to-bottom:
```
notebooks/Crypto_Prediction_XGBoost_Model.ipynb
```
You can export the trained model (e.g., via `joblib`) and load it in the dashboard for faster inference.

---

## Configuration
If you need paths or API keys, use environment variables or a `.env` file (not committed). For example:
```
# .env.example
DATA_PATH=data/btc_eth_daily_ratio.csv
MODEL_PATH=models/xgb_btc_eth.joblib
```
Then read them in your scripts with your preferred method (`os.getenv`, `python-dotenv`, etc.).

---

## Roadmap
- Hyperparameter tuning (Optuna/RandomizedSearch)
- Alternative models (LightGBM, CatBoost, Linear/ElasticNet, LSTM)
- Walk-forward / time-series cross-validation utilities
- Model persistence + versioning
- Dockerfile and GitHub Actions CI for tests/linting

---

## Contributing
Issues and PRs are welcome! Please open a discussion with a clear description and a minimal reproducible example when possible.

---

## License & Attribution
Please review the Kaggle dataset’s license/terms on the dataset page. Cite the dataset as:  
**“BTC & ETH 1‑Minute Price History” by Patrick Gendotti (Kaggle).**

---

## Contact
**Anahita Darban**  
GitHub: @AnahitaDarban  
Feel free to open an issue for questions or ideas.
