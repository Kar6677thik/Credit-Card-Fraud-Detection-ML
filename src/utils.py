import os
import json
import math
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, auc
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app', 'static', 'plots')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
ARTIFACTS_PATH = os.path.join(MODELS_DIR, 'artifacts.joblib')
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')
SAMPLES_PATH = os.path.join(MODELS_DIR, 'samples.csv')

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def save_json(path: str, data: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def make_preprocessor(df: pd.DataFrame):
    # Use StandardScaler for 'Amount' and 'Time' if present; leave V1..VX as passthrough
    num_cols = []
    passthrough = []
    if 'Amount' in df.columns:
        num_cols.append('Amount')
    if 'Time' in df.columns:
        num_cols.append('Time')
    # All other columns except target
    others = [c for c in df.columns if c not in (num_cols + ['Class'])]
    passthrough = others
    pre = ColumnTransformer(
        transformers=[
            ('scale', StandardScaler(), num_cols),
            ('pass', 'passthrough', passthrough),
        ]
    )
    feature_order = num_cols + passthrough
    return pre, feature_order


def plot_class_balance(y: pd.Series, title_suffix: str = ''):
    plt.figure(figsize=(4,3))
    ax = sns.countplot(x=y)
    ax.bar_label(ax.containers[0])
    plt.title(f'Class Balance{title_suffix}')
    plt.xlabel('Class (0=Legit, 1=Fraud)')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'class_balance{title_suffix}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_amount_distribution(df: pd.DataFrame, title_suffix: str = ''):
    if 'Amount' not in df.columns or 'Class' not in df.columns:
        return None
    plt.figure(figsize=(5,3))
    for cls, color in [(0, 'tab:blue'), (1, 'tab:red')]:
        vals = df.loc[df['Class']==cls, 'Amount']
        sns.kdeplot(np.log1p(vals), label=f'Class {cls}', fill=True, alpha=0.3, color=color)
    plt.title(f'Log(Amount+1) Distribution by Class{title_suffix}')
    plt.legend()
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'amount_dist{title_suffix}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_time_hist(df: pd.DataFrame, title_suffix: str = ''):
    if 'Time' not in df.columns:
        return None
    plt.figure(figsize=(5,3))
    sns.histplot(df['Time'], bins=50, color='tab:green')
    plt.title(f'Time Feature Histogram{title_suffix}')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'time_hist{title_suffix}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_roc_pr(y_true, y_score, name: str):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    pr_auc = auc(rec, prec)

    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr, label=f'ROC AUC={roc_auc:.4f}')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title(f'ROC Curve - {name}')
    plt.legend()
    plt.tight_layout()
    roc_path = os.path.join(PLOTS_DIR, f'roc_{name}.png')
    plt.savefig(roc_path, dpi=150)
    plt.close()

    plt.figure(figsize=(5,4))
    plt.plot(rec, prec, label=f'PR AUC={pr_auc:.4f}', color='tab:purple')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'PR Curve - {name}')
    plt.legend()
    plt.tight_layout()
    pr_path = os.path.join(PLOTS_DIR, f'pr_{name}.png')
    plt.savefig(pr_path, dpi=150)
    plt.close()

    return roc_path, pr_path, roc_auc, pr_auc


def plot_confusion(cm, name: str):
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {name}')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'cm_{name}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_feature_importance(model, feature_names, name: str):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        return None
    idx = np.argsort(importances)[::-1][:20]
    plt.figure(figsize=(6,4))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx])
    plt.title(f'Top Feature Importances - {name}')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'fi_{name}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    return path
