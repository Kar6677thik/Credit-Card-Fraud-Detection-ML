import os
import io
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_file, flash

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
ARTIFACTS_PATH = os.path.join(MODELS_DIR, 'artifacts.joblib')
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')
PLOTS_DIR = os.path.join(BASE_DIR, 'app', 'static', 'plots')
SAMPLES_PATH = os.path.join(MODELS_DIR, 'samples.csv')

app = Flask(__name__)
app.secret_key = 'change-me'


class ModelRegistry:
    def __init__(self):
        self.loaded = False
        self.best_name = None
        self.best_thresh = 0.5
        self.best_pipeline = None
        self.all_pipelines = {}
        self.anomaly = {}
        self.metrics = {}

    def load(self):
        if not (os.path.exists(ARTIFACTS_PATH) and os.path.exists(METRICS_PATH)):
            return False
        bundle = joblib.load(ARTIFACTS_PATH)
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            self.metrics = json.load(f)
        self.best_pipeline = bundle['best_pipeline']
        self.all_pipelines = bundle['all_pipelines']
        self.anomaly = bundle.get('anomaly', {})
        self.best_name = self.metrics['best_supervised']['name']
        self.best_thresh = float(self.metrics['best_supervised']['threshold'])
        self.loaded = True
        return True


REG = ModelRegistry()


def _ensure_loaded():
    if not REG.loaded:
        REG.load()


def predict_supervised(df: pd.DataFrame):
    _ensure_loaded()
    if not REG.loaded:
        return None, 'Models not trained yet.'

    # Try to align columns to expected by pipeline
    # The pipeline has a ColumnTransformer that will passthrough unknown columns
    # For safety, fill missing expected columns with 0
    expected_cols = set()
    # Try to infer from training metrics feature order
    feature_order = REG.metrics.get('feature_order', [])
    expected_cols.update(feature_order)
    for c in expected_cols:
        if c not in df.columns:
            df[c] = 0
    # Keep only expected + any others (pipeline passthrough should handle)

    proba = None
    if hasattr(REG.best_pipeline.named_steps.get('clf', None), 'predict_proba'):
        proba = REG.best_pipeline.predict_proba(df)[:, 1]
    else:
        # Fallback to decision_function
        proba = REG.best_pipeline.decision_function(df)
        # Normalize to 0..1
        proba = (proba - proba.min()) / (proba.max() - proba.min() + 1e-9)

    preds = (proba >= REG.best_thresh).astype(int)
    return pd.DataFrame({'fraud_prob': proba, 'fraud_pred': preds}), None


def predict_anomaly(amount: float, time_val: float = 0.0):
    _ensure_loaded()
    if not REG.loaded:
        return None, 'Models not trained yet.'
    if not REG.anomaly:
        return None, 'Anomaly models not available.'

    # Use IsolationForest by default if present
    name = 'isolation_forest' if 'isolation_forest' in REG.anomaly else next(iter(REG.anomaly.keys()))
    model_pack = REG.anomaly[name]
    features = model_pack['features']

    # Build input row
    row = {}
    if 'Amount' in features:
        row['Amount'] = amount
    if 'Time' in features:
        row['Time'] = time_val
    X = pd.DataFrame([row])
    # Scale and score
    Xs = model_pack['scaler'].transform(X[features])
    if name == 'isolation_forest':
        score = -model_pack['model'].decision_function(Xs)[0]
    else:
        score = -model_pack['model'].decision_function(Xs)[0]
    # Normalize score using a simple logistic squashing
    risk = 1 / (1 + np.exp(-5 * (score - model_pack['threshold'])))
    pred = int(risk >= 0.5)
    return {'model': name, 'risk': float(risk), 'pred': pred}, None


@app.route('/')
def index():
    _ensure_loaded()
    return render_template('index.html', loaded=REG.loaded, best_name=REG.best_name, metrics=REG.metrics)


@app.route('/dashboard')
def dashboard():
    _ensure_loaded()
    # List plots
    plots = []
    if os.path.exists(PLOTS_DIR):
        for f in sorted(os.listdir(PLOTS_DIR)):
            if f.lower().endswith('.png'):
                plots.append(f'plots/{f}')
    return render_template('dashboard.html', plots=plots, metrics=REG.metrics, loaded=REG.loaded)


@app.route('/sample')
def sample():
    if os.path.exists(SAMPLES_PATH):
        return send_file(SAMPLES_PATH, as_attachment=True, download_name='samples.csv')
    return 'No samples available. Train first.', 404


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    _ensure_loaded()
    error = None
    results = None
    if request.method == 'POST':
        try:
            if 'csvfile' in request.files and request.files['csvfile'] and request.files['csvfile'].filename:
                f = request.files['csvfile']
                df = pd.read_csv(f)
                # Drop Class if present
                if 'Class' in df.columns:
                    df = df.drop(columns=['Class'])
                results, error = predict_supervised(df)
                if error is None:
                    buf = io.StringIO()
                    out = df.copy()
                    out['fraud_prob'] = results['fraud_prob']
                    out['fraud_pred'] = results['fraud_pred']
                    out.to_csv(buf, index=False)
                    buf.seek(0)
                    return send_file(io.BytesIO(buf.getvalue().encode('utf-8')), as_attachment=True, download_name='predictions.csv')
            else:
                amount = float(request.form.get('amount', '0'))
                time_val = float(request.form.get('time', '0'))
                res, error = predict_anomaly(amount, time_val)
                results = res
        except Exception as e:
            error = str(e)
    return render_template('predict.html', error=error, results=results, loaded=REG.loaded, best_name=REG.best_name)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
