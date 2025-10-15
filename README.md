# Credit Card Fraud Detection System

A complete ML system to detect fraudulent credit card transactions using supervised and anomaly detection models, with a Flask + Tailwind UI and rich plots for reporting.

## Features

- Supervised models: Logistic Regression, Random Forest, XGBoost (best selected by PR AUC + F1).
- Anomaly models: Isolation Forest, One-Class SVM (using only `Amount` and `Time`).
- EDA & evaluation plots: class balance, amount distribution, time histogram, ROC, PR, confusion matrix, feature importances.
- Flask web UI:
  - CSV upload for batch predictions (supervised best model).
  - Quick scoring form requiring only `Amount` and `Time` (anomaly).
  - Dashboard to view saved plots and metrics.
  - Sample CSV download for testing.

## Project Structure

- `src/train.py` — training pipeline (loads dataset, trains models, saves artifacts & plots)
- `src/utils.py` — preprocessing, plotting utils, paths
- `app/app.py` — Flask app
- `app/templates/` — Tailwind-based templates
- `app/static/plots/` — generated plots
- `models/` — saved artifacts and metrics

## Requirements

Install dependencies (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

## Dataset

This project expects the Kaggle European cardholders dataset at:

```
C:\Users\Karthik Reddy\Documents\Study\Projects\EDP\datasets\creditcard.csv
```

If your path differs, update `DATA_PATH` in `src/train.py` accordingly.

## Train Models

Run the training script:

```bash
python src/train.py
```

This will:

- Split train/test with stratification
- Train supervised (LogReg, RF, XGBoost) and anomaly (IF, OCSVM)
- Choose the best supervised model by PR AUC + F1
- Save artifacts to `models/artifacts.joblib` and `models/metrics.json`
- Generate plots to `app/static/plots/`
- Create `models/samples.csv`

## Run the Web App

After training, start the Flask app:

```bash
python app/app.py
```

Open http://127.0.0.1:5000

Pages:

- Home: model status and quick links
- Predict: CSV upload (supervised) and quick anomaly scoring (Amount/Time)
- Dashboard: plots and metrics
- Sample CSV: download a small dataset snippet

## CSV Format for Predictions

- Columns similar to the dataset: `V1..V28`, `Amount`, `Time` (order flexible). `Class` is ignored if present.
- Output is a CSV with `fraud_prob` (0..1) and `fraud_pred` (0/1) appended.

## Notes on Accuracy

- Supervised models use scaling (Amount/Time) + SMOTE for LogReg/RF training.
- XGBoost uses `scale_pos_weight` to address imbalance.
- Threshold is optimized for F1 on the held-out test set; adjust in `models/metrics.json` if needed.

## Future Enhancements

- Add LSTM/GRU sequence models across customer sessions
- Deploy as a microservice (Docker, CI/CD)
- Integrate device fingerprint/geolocation features
- Online learning with feedback loop
