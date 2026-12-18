"""Data loading, preprocessing and base learners for the supplementary ATXAI experiments."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

D = Path(__file__).resolve().parent / "data"
ACOL = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation",
        "relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","y"]

NEW = ("BankFull", "CreditDefault", "Diabetes", "StudentDropout")
# whole numbers that are codes for categories, not quantities
CODED = {"x2","x3","x4","marital status","application mode","course","previous qualification","nacionality","nationality",
         "mother's qualification","father's qualification","mother's occupation","father's occupation"}

def load(name):
    if name == "Adult":
        d = pd.read_csv(D/"adult.csv", header=None, names=ACOL, skipinitialspace=True)
        y = (d.pop("y") == ">50K").astype(int)
        d = d.replace("?", "missing")
    elif name == "GermanCredit":
        d = pd.read_csv(D/"german.csv", header=None)
        d.columns = [f"Attribute{i}" for i in range(1, 21)] + ["y"]
        y = (d.pop("y") == 2).astype(int)
    elif name in NEW:  # files written by the Colab notebook
        d = pd.read_csv(D/f"{name}.csv"); y = d.pop("target").astype(int)
        if name == "Diabetes":  # 40,000 rows, stratified, to limit cost
            k = np.sort(np.concatenate([np.random.default_rng(0).permutation(np.flatnonzero(y == v))[:round(40000*np.mean(y == v))] for v in (0, 1)]))
            d, y = d.iloc[k].reset_index(drop=True), y.iloc[k].reset_index(drop=True)
        for c in d.columns:
            if c.strip().lower() in CODED: d[c] = d[c].astype(str)
            elif not pd.api.types.is_numeric_dtype(d[c]): d[c] = d[c].fillna("missing").astype(str)
    else:  # BankAdditional, BankNoDuration
        d = pd.read_csv(D/"bank_additional.csv", sep=";")
        y = (d.pop("y") == "yes").astype(int)
        if name == "BankNoDuration":
            d = d.drop(columns="duration")
    return d, y.to_numpy()

def prep(X):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10, dtype=np.float32), cat)])

def learners(seed):
    return {
      "LR":  LogisticRegression(max_iter=2000, class_weight="balanced"),
      "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=1000),
      "RF":  RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=2, random_state=seed),
      "ET":  ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=seed),
      "XGB": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
                           tree_method="hist", n_jobs=2, random_state=seed, eval_metric="logloss"),
    }
