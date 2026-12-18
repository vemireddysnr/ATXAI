"""Sensitivity of log-loss weighting to T, and of AUC-power weighting to its exponent, on the Study 2 splits."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.linear_model import LogisticRegression
from common import *
from splits import SVM_MAX
TS = (.01, .02, .05, .1, .2, .5); KS = (1, 2, 4, 8, 16, 32); R = []; O = Path(__file__).resolve().parent/"results"
for name, n in [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]]:
    X, y = load(name)
    for seed in range(n):
        tv, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed); tr, va = train_test_split(tv, test_size=.25, stratify=y[tv], random_state=seed)
        P = prep(X); Z = P.fit_transform(X.iloc[tr]), P.transform(X.iloc[va]), P.transform(X.iloc[te]); V, T = [], []
        for m, c in learners(seed).items():
            if m == "SVM":
                s = np.arange(len(tr)); s = train_test_split(s, train_size=SVM_MAX, stratify=y[tr], random_state=seed)[0] if len(s) > SVM_MAX else s
                a, b = train_test_split(s, test_size=.25, stratify=y[tr][s], random_state=seed); c.fit(Z[0][a], y[tr][a]); q = LogisticRegression(C=1e6).fit(c.decision_function(Z[0][b])[:, None], y[tr][b]); f = lambda A: q.predict_proba(c.decision_function(A)[:, None])[:, 1]
            else: c.fit(Z[0], y[tr]); f = lambda A: c.predict_proba(A)[:, 1]
            V.append(f(Z[1])); T.append(f(Z[2]))
        V, T = np.array(V), np.array(T); auc = np.array([roc_auc_score(y[va], v) for v in V]); ll = np.array([log_loss(y[va], v) for v in V])
        for rule, grid in (("logloss", TS), ("power", KS)):
            for g in grid:
                w = np.exp(-(ll-ll.min())/g) if rule == "logloss" else np.maximum(auc-.5, 0)**g; w = w/w.sum(); p = w @ T
                R.append(dict(Dataset=name, Seed=seed, Rule=rule, Param=g, ROC_AUC=roc_auc_score(y[te], p), PR_AUC=average_precision_score(y[te], p), LogLoss=log_loss(y[te], np.clip(p, 1e-6, 1-1e-6)), MaxWeight=w.max()))
        print(name, seed, flush=True); pd.DataFrame(R).to_csv(O/"sensitivity.csv", index=False)
