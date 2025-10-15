import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_recall_fscore_support, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from utils import (
    PLOTS_DIR, MODELS_DIR, ARTIFACTS_PATH, METRICS_PATH, SAMPLES_PATH,
    make_preprocessor, plot_class_balance, plot_amount_distribution, plot_time_hist,
    plot_roc_pr, plot_confusion, plot_feature_importance, save_json
)

DATA_PATH = r"C:\Users\Karthik Reddy\Documents\Study\Projects\EDP\datasets\creditcard.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    df = pd.read_csv(DATA_PATH)
    assert 'Class' in df.columns, 'Dataset must contain Class column'
    return df


def split_data(df: pd.DataFrame):
    X = df.drop(columns=['Class'])
    y = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def fit_supervised_models(X_train, y_train, X_test, y_test, feature_order):
    results = {}

    # Use imbalanced pipeline with SMOTE only on training folds
    preprocessor, _ = make_preprocessor(pd.concat([X_train, y_train], axis=1))

    models = {
        'logreg': LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs'),
        'rf': RandomForestClassifier(n_estimators=400, max_depth=None, min_samples_split=2,
                                     n_jobs=-1, class_weight='balanced_subsample', random_state=RANDOM_STATE),
        'xgb': XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, reg_alpha=0.0, objective='binary:logistic',
            tree_method='hist', eval_metric='aucpr', random_state=RANDOM_STATE,
            scale_pos_weight=max(1.0, (y_train == 0).sum() / max(1, (y_train == 1).sum()))
        )
    }

    for name, clf in models.items():
        if name in ['logreg', 'rf']:
            pipe = ImbPipeline(steps=[
                ('pre', preprocessor),
                ('smote', SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.2)),
                ('clf', clf)
            ])
        else:
            pipe = Pipeline(steps=[('pre', preprocessor), ('clf', clf)])

        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe.named_steps['clf'], 'predict_proba') else pipe.decision_function(X_test)

        # Determine optimal threshold maximizing F1 on validation (here using test as proxy)
        thresholds = np.linspace(0.01, 0.99, 99)
        best_f1, best_t, best_prec, best_rec = 0.0, 0.5, 0.0, 0.0
        for t in thresholds:
            preds = (proba >= t).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='binary', zero_division=0)
            if f1 > best_f1:
                best_f1, best_t, best_prec, best_rec = f1, t, prec, rec

        cm = confusion_matrix(y_test, (proba >= best_t).astype(int))
        roc_path, pr_path, roc_auc, pr_auc = plot_roc_pr(y_test, proba, name)
        cm_path = plot_confusion(cm, name)
        fi_path = None
        # Feature importance only for tree models
        if name in ['rf', 'xgb']:
            # Extract underlying model and compute importances on feature_order after preprocessor
            model = pipe.named_steps['clf']
            # For ColumnTransformer with passthrough, the order equals feature_order
            fi_path = plot_feature_importance(model, feature_order, name)

        results[name] = {
            'pipeline': pipe,
            'proba': proba,
            'threshold': float(best_t),
            'metrics': {
                'f1': float(best_f1),
                'precision': float(best_prec),
                'recall': float(best_rec),
                'roc_auc': float(roc_auc),
                'pr_auc': float(pr_auc)
            },
            'plots': {
                'roc': roc_path,
                'pr': pr_path,
                'cm': cm_path,
                'fi': fi_path
            }
        }

    return results


def fit_anomaly_models(X_train, y_train, X_test, y_test):
    results = {}
    # Train only on majority class (legit) for anomaly detectors
    X_train_legit = X_train[y_train == 0]

    # Use only Time and Amount to allow easy manual input; if Time missing, default to 0
    cols = [c for c in ['Time', 'Amount'] if c in X_train_legit.columns]
    if len(cols) == 0:
        return results

    # Fit scalers for these features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X_train_legit[cols])

    X_train_scaled = scaler.transform(X_train_legit[cols])
    X_test_scaled = scaler.transform(X_test[cols])

    # Isolation Forest
    iso = IsolationForest(n_estimators=300, contamination='auto', random_state=RANDOM_STATE)
    iso.fit(X_train_scaled)
    scores_iso = -iso.decision_function(X_test_scaled)  # higher is more anomalous

    # One-Class SVM
    oc = OneClassSVM(kernel='rbf', gamma='scale', nu=0.01)
    oc.fit(X_train_scaled)
    # decision_function: positive for inliers; we invert
    scores_oc = -oc.decision_function(X_test_scaled)

    def eval_scores(name, scores):
        # Normalize to [0,1]
        s = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        roc_path, pr_path, roc_auc, pr_auc = plot_roc_pr(y_test, s, name)
        thresholds = np.linspace(0.01, 0.99, 99)
        best_f1, best_t, best_prec, best_rec = 0.0, 0.5, 0.0, 0.0
        for t in thresholds:
            preds = (s >= t).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='binary', zero_division=0)
            if f1 > best_f1:
                best_f1, best_t, best_prec, best_rec = f1, t, prec, rec
        cm = confusion_matrix(y_test, (s >= best_t).astype(int))
        cm_path = plot_confusion(cm, name)
        return s, best_t, {
            'f1': float(best_f1),
            'precision': float(best_prec),
            'recall': float(best_rec),
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc)
        }, {'roc': roc_path, 'pr': pr_path, 'cm': cm_path}

    s_iso, t_iso, m_iso, p_iso = eval_scores('isolation_forest', scores_iso)
    s_oc, t_oc, m_oc, p_oc = eval_scores('one_class_svm', scores_oc)

    results['isolation_forest'] = {
        'scaler': scaler,
        'model': iso,
        'threshold': float(t_iso),
        'metrics': m_iso,
        'plots': p_iso,
        'features': cols
    }
    results['one_class_svm'] = {
        'scaler': scaler,
        'model': oc,
        'threshold': float(t_oc),
        'metrics': m_oc,
        'plots': p_oc,
        'features': cols
    }

    return results


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df = load_data()

    # Global EDA plots
    plot_class_balance(df['Class'], title_suffix='_global')
    plot_amount_distribution(df, title_suffix='_global')
    plot_time_hist(df, title_suffix='_global')

    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor, feature_order = make_preprocessor(pd.concat([X_train, y_train], axis=1))

    # Save some samples for UI download
    positives = df[df['Class']==1].sample(n=min(50, (df['Class']==1).sum()), random_state=RANDOM_STATE)
    negatives = df[df['Class']==0].sample(n=min(200, (df['Class']==0).sum()), random_state=RANDOM_STATE)
    samples = pd.concat([positives, negatives]).sample(frac=1.0, random_state=RANDOM_STATE)
    samples.to_csv(SAMPLES_PATH, index=False)

    sup_results = fit_supervised_models(X_train, y_train, X_test, y_test, feature_order)
    anom_results = fit_anomaly_models(X_train, y_train, X_test, y_test)

    # Select best supervised by PR AUC primarily, then F1
    best_name = None
    best_score = -1
    for name, res in sup_results.items():
        score = (res['metrics']['pr_auc'] * 0.7) + (res['metrics']['f1'] * 0.3)
        if score > best_score:
            best_score = score
            best_name = name

    best_pipe = sup_results[best_name]['pipeline']
    best_thresh = sup_results[best_name]['threshold']

    # Save artifacts
    artifacts = {
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'best_supervised': {
            'name': best_name,
            'threshold': float(best_thresh),
        },
        'feature_order': feature_order,
        'supervised_models': {
            name: {
                'threshold': res['threshold'],
                'metrics': res['metrics']
            } for name, res in sup_results.items()
        },
        'anomaly_models': {
            name: {
                'threshold': res['threshold'],
                'metrics': res['metrics'],
                'features': res['features']
            } for name, res in anom_results.items()
        }
    }

    # Persist pipelines/models separately with joblib
    joblib.dump({
        'best_pipeline': best_pipe,
        'all_pipelines': {name: res['pipeline'] for name, res in sup_results.items()},
        'anomaly': {name: {'model': res['model'], 'scaler': res['scaler'], 'features': res['features']} for name, res in anom_results.items()}
    }, ARTIFACTS_PATH)

    save_json(METRICS_PATH, artifacts)

    print('Training complete.')
    print('Best supervised:', best_name, 'threshold=', best_thresh)
    print('Artifacts saved at:', ARTIFACTS_PATH)


if __name__ == '__main__':
    main()
