"""
ATXAI-LLM: Reproducible code for Questions 1-3
Q1: preprocessing reference values
Q2: Study 1 split, baseline models, adaptive weights, threshold and protocol
Q3: SHAP model, sample count and summary figures

This script follows the original uploaded notebook's protocol:
- UCI IDs: Adult=2, German Credit=144, Bank Marketing=222
- Stratified 60/20/20 train/validation/test split, random_state=42
- Numeric median imputation; categorical most-frequent imputation
- StandardScaler(with_mean=False); OneHotEncoder(handle_unknown="ignore")
- Models and hyperparameters as in original notebook
- Adaptive ensemble weights = normalized non-negative validation ROC-AUC
- Classification threshold = 0.5
- SHAP TreeExplainer on Random Forest; up to 150 test rows per dataset

Run in Google Colab or a Python environment with internet access.
All metrics and SHAP values are computed at runtime; none are fabricated.
"""

import os
import sys
import json
import time
import warnings
import platform
from pathlib import Path
from importlib import metadata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, log_loss
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

warnings.filterwarnings("ignore")

SEED = 42
THRESHOLD = 0.5
SHAP_MAX_SAMPLES = 150
OUT = Path("ATXAI_Q1_Q3_Results")
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)

UCI_DATASETS = {
    "Adult": {"id": 2, "target_candidates": ["income", "class"]},
    "GermanCredit": {"id": 144, "target_candidates": ["class", "credit_risk"]},
    "BankMarketing": {"id": 222, "target_candidates": ["y", "deposit", "class"]},
}

def package_version(package_name):
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "not installed"

def load_uci_binary(name, dataset_id, target_candidates):
    ds = fetch_ucirepo(id=dataset_id)
    X = ds.data.features.copy()
    ydf = ds.data.targets.copy()
    if name == "BankMarketing":  # known only after the call, so it leaks the outcome
        X = X.drop(columns="duration")

    X.columns = [str(c).strip() for c in X.columns]
    ydf.columns = [str(c).strip() for c in ydf.columns]

    target_col = next(
        (c for c in ydf.columns
         if c.lower() in [x.lower() for x in target_candidates]),
        ydf.columns[-1]
    )

    # Normalize Adult income labels (e.g. ">50K." and ">50K")
    y_raw = ydf[target_col].astype(str).str.strip()
    y_raw = y_raw.str.replace(r"\s+", "", regex=True)
    y_raw = y_raw.str.replace(r"\.+$", "", regex=True)
    y_raw = y_raw.replace({"?": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})

    valid = y_raw.notna()
    X = X.loc[valid].reset_index(drop=True)
    y_raw = y_raw.loc[valid].reset_index(drop=True)

    X = X.replace(["?", " ?"], np.nan)
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = (
                X[col].astype(str).str.strip()
                .replace({"?": np.nan, "nan": np.nan, "": np.nan})
            )

    le = LabelEncoder()
    y = pd.Series(le.fit_transform(y_raw), name="target").astype(int)
    if len(le.classes_) != 2:
        raise ValueError(
            f"{name}: expected 2 target classes after normalization; "
            f"found {list(le.classes_)}"
        )

    meta = {
        "dataset": name,
        "uci_id": dataset_id,
        "target_column": target_col,
        "class_0": str(le.classes_[0]),
        "class_1": str(le.classes_[1]),
        "rows": int(len(X)),
        "features": int(X.shape[1]),
    }
    return X, y, meta

def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ], remainder="drop")

def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def get_model_definitions():
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=SEED
        ),
        "SVM_RBF": SVC(
            C=1.0, kernel="rbf", probability=True,
            class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=350, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=SEED, n_jobs=-1
        )
    except Exception as exc:
        print("XGBoost not available; continuing without it:", repr(exc))
    return models

def safe_auc(y_true, prob):
    try:
        return float(roc_auc_score(y_true, prob))
    except Exception:
        return float("nan")

def metric_row(y_true, prob, threshold=THRESHOLD):
    pred = (np.asarray(prob) >= threshold).astype(int)
    clipped = np.clip(np.asarray(prob), 1e-7, 1 - 1e-7)
    return {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ROC_AUC": safe_auc(y_true, prob),
        "PR_AUC": float(average_precision_score(y_true, prob)),
        "Brier": float(brier_score_loss(y_true, prob)),
        "LogLoss": float(log_loss(y_true, clipped, labels=[0, 1])),
    }

def main():
    print("Python:", platform.python_version())
    print("Loading UCI datasets...")
    datasets = {}
    metadata_rows = []
    for name, cfg in UCI_DATASETS.items():
        X, y, meta = load_uci_binary(name, cfg["id"], cfg["target_candidates"])
        datasets[name] = (X, y)
        metadata_rows.append(meta)
        print(f"{name}: rows={len(X)}, features={X.shape[1]}, classes={sorted(y.unique())}")

    dataset_metadata = pd.DataFrame(metadata_rows)
    dataset_metadata.to_csv(OUT / "dataset_metadata.csv", index=False)

    # Q1: explicitly save preprocessing/reference-value protocol
    q1_protocol = {
        "numeric_missing_values": "median",
        "categorical_missing_values": "most_frequent (mode)",
        "numeric_scaling": "StandardScaler(with_mean=False)",
        "categorical_encoding": "OneHotEncoder(handle_unknown='ignore')",
        "fit_scope": "Preprocessing fitted within each model pipeline on training partition only",
    }
    with open(OUT / "Q1_preprocessing_protocol.json", "w") as f:
        json.dump(q1_protocol, f, indent=2)

    # Original stratified 60/20/20 split
    splits = {name: split_data(X, y) for name, (X, y) in datasets.items()}
    split_rows = []
    for name, sp in splits.items():
        split_rows.append({
            "Dataset": name,
            "Train_n": len(sp[0]),
            "Validation_n": len(sp[1]),
            "Test_n": len(sp[2]),
            "Train_pct": len(sp[0]) / sum(map(len, [sp[0], sp[1], sp[2]])),
            "Validation_pct": len(sp[1]) / sum(map(len, [sp[0], sp[1], sp[2]])),
            "Test_pct": len(sp[2]) / sum(map(len, [sp[0], sp[1], sp[2]])),
        })
    pd.DataFrame(split_rows).to_csv(OUT / "Q2_split_counts.csv", index=False)

    models = get_model_definitions()
    trained, probabilities, validation_probabilities = {}, {}, {}
    baseline_rows, weight_rows, proposed_rows = [], [], []

    for dataset_name, sp in splits.items():
        X_train, X_val, X_test, y_train, y_val, y_test = sp
        trained[dataset_name] = {}
        probabilities[dataset_name] = {}
        validation_probabilities[dataset_name] = {}

        for model_name, estimator in models.items():
            pipe = Pipeline([
                ("preprocessor", make_preprocessor(X_train)),
                ("classifier", clone(estimator)),
            ])
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            test_prob = pipe.predict_proba(X_test)[:, 1]

            trained[dataset_name][model_name] = pipe
            validation_probabilities[dataset_name][model_name] = val_prob
            probabilities[dataset_name][model_name] = test_prob

            row = {"Dataset": dataset_name, "Model": model_name}
            row.update(metric_row(y_test, test_prob))
            baseline_rows.append(row)

        # Exact original adaptive weighting: normalized non-negative validation ROC-AUC.
        val_scores = {
            m: max(0.0, safe_auc(y_val, p))
            for m, p in validation_probabilities[dataset_name].items()
        }
        score_sum = sum(val_scores.values())
        if score_sum <= 0:
            weights = {m: 1 / len(val_scores) for m in val_scores}
        else:
            weights = {m: score / score_sum for m, score in val_scores.items()}

        ensemble_prob = sum(
            weights[m] * probabilities[dataset_name][m] for m in weights
        )
        proposed_rows.append({
            "Dataset": dataset_name,
            "Model": "Proposed_ATXAI_Adaptive_Ensemble",
            **metric_row(y_test, ensemble_prob),
        })
        for model_name in weights:
            weight_rows.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Validation_ROC_AUC": val_scores[model_name],
                "Ensemble_Weight": weights[model_name],
            })

    baseline_df = pd.DataFrame(baseline_rows)
    proposed_df = pd.DataFrame(proposed_rows)
    all_df = pd.concat([baseline_df, proposed_df], ignore_index=True)
    weights_df = pd.DataFrame(weight_rows)

    baseline_df.to_csv(OUT / "Q2_baseline_test_metrics.csv", index=False)
    proposed_df.to_csv(OUT / "Q2_proposed_ensemble_test_metrics.csv", index=False)
    all_df.to_csv(OUT / "Q2_all_model_test_metrics.csv", index=False)
    weights_df.to_csv(OUT / "Q2_validation_ensemble_weights.csv", index=False)

    # Save exact model hyperparameters / protocol for paper traceability.
    q2_protocol = {
        "random_seed": SEED,
        "split": "Stratified 60% train / 20% validation / 20% test",
        "split_implementation": [
            "train_test_split(test_size=0.40, stratify=y, random_state=42)",
            "train_test_split(remaining, test_size=0.50, stratify=y_remaining, random_state=42)",
        ],
        "ensemble_weight_rule": "w_i = max(0, validation_ROC_AUC_i) / sum_j(max(0, validation_ROC_AUC_j)); if denominator <= 0, use uniform weights",
        "classification_threshold": THRESHOLD,
        "hyperparameters": {
            "LogisticRegression": {"max_iter": 1500, "class_weight": "balanced", "random_state": SEED},
            "SVM_RBF": {"C": 1.0, "kernel": "rbf", "probability": True, "class_weight": "balanced", "random_state": SEED},
            "RandomForest": {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": -1, "random_state": SEED},
            "ExtraTrees": {"n_estimators": 350, "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": -1, "random_state": SEED},
            "XGBoost": {"n_estimators": 350, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9, "eval_metric": "logloss", "random_state": SEED, "n_jobs": -1, "included_if_import_succeeds": True},
        },
        "note": "The validation ROC-AUC values and derived weights are saved per dataset in Q2_validation_ensemble_weights.csv.",
    }
    with open(OUT / "Q2_study1_protocol.json", "w") as f:
        json.dump(q2_protocol, f, indent=2)

    # Q3: SHAP on Random Forest; up to 150 randomly selected TEST rows per dataset.
    import shap
    shap_rows = []
    for dataset_name, sp in splits.items():
        X_test = sp[2]
        pipe = trained[dataset_name].get("RandomForest")
        prep = pipe.named_steps["preprocessor"]
        tree = pipe.named_steps["classifier"]
        sample = X_test.sample(min(SHAP_MAX_SAMPLES, len(X_test)), random_state=SEED)
        X_trans = prep.transform(sample)

        # SHAP TreeExplainer accepts dense numeric matrices reliably across versions.
        try:
            from scipy import sparse
            if sparse.issparse(X_trans):
                X_trans = X_trans.toarray()
        except Exception:
            pass
        X_trans = np.asarray(X_trans, dtype=np.float64)

        try:
            feature_names = prep.get_feature_names_out()
        except Exception:
            feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]

        explainer = shap.TreeExplainer(tree)
        shap_values = explainer.shap_values(X_trans)
        if isinstance(shap_values, list):
            shap_plot = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        elif getattr(shap_values, "ndim", 0) == 3:
            shap_plot = shap_values[:, :, 1]
        else:
            shap_plot = shap_values

        plt.figure()
        shap.summary_plot(
            shap_plot, X_trans, feature_names=feature_names,
            show=False, max_display=15
        )
        plt.title(f"SHAP summary - Random Forest - {dataset_name}")
        plt.tight_layout()
        fig_path = FIG / f"shap_summary_{dataset_name}.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()

        shap_rows.append({
            "Dataset": dataset_name,
            "Explainer": "shap.TreeExplainer",
            "Model": "RandomForestClassifier",
            "Test_samples_explained": int(len(sample)),
            "Max_samples": SHAP_MAX_SAMPLES,
            "Random_seed": SEED,
            "Figure": str(fig_path),
            "SHAP_version": getattr(shap, "__version__", "unknown"),
        })

    pd.DataFrame(shap_rows).to_csv(OUT / "Q3_SHAP_run_details.csv", index=False)

    versions = {
        "Python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scikit-learn": package_version("scikit-learn"),
        "xgboost": package_version("xgboost"),
        "shap": package_version("shap"),
        "matplotlib": package_version("matplotlib"),
        "ucimlrepo": package_version("ucimlrepo"),
    }
    with open(OUT / "runtime_library_versions.json", "w") as f:
        json.dump(versions, f, indent=2)

    print("\nCOMPLETED: Q1-Q3 protocol and experiment outputs saved to:")
    print(OUT.resolve())
    print("\nVersions:", json.dumps(versions, indent=2))
    print("\nImportant: inspect the CSV files; use only measured outputs in the paper.")

if __name__ == "__main__":
    main()
