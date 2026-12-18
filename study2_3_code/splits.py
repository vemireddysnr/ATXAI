"""Repeated stratified 60/20/20 splits: base learners, weighting schemes, stacking, recalibration, group thresholds."""
import sys, time, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, f1_score, accuracy_score
from common import *
SVM_MAX = 6000
# column that holds sex, and its coding (only used for the group diagnostics)
SEX = {"Adult": ("sex", {"Female": "Female", "Male": "Male"}), "CreditDefault": ("X2", {"2": "Female", "1": "Male"}),
       "Diabetes": ("Sex", {"0": "Female", "1": "Male"}), "StudentDropout": ("Gender", {"0": "Female", "1": "Male"})}
def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def platt(pv, yv, pt):
    m = LogisticRegression(C=1e6).fit(logit(pv)[:, None], yv); return m.predict_proba(logit(pt)[:, None])[:, 1]
def ece(y, p, b=10):
    k = np.minimum((p*b).astype(int), b-1)
    return sum(abs(p[k==i].mean()-y[k==i].mean())*(k==i).mean() for i in range(b) if (k==i).any())
def best_thr(y, p):
    g = np.unique(np.quantile(p, np.linspace(.02, .99, 150))); return g[np.argmax([f1_score(y, p>=t) for t in g])]
def run(name, seed):
    X, y = load(name); idx = np.arange(len(y))
    tv, te = train_test_split(idx, test_size=.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tv, test_size=.25, stratify=y[tv], random_state=seed)
    P = prep(X); A = {k: P.fit_transform(X.iloc[tr]) if k=="tr" else P.transform(X.iloc[i]) for k, i in [("tr",tr),("va",va),("te",te)]}
    rng = np.random.default_rng(seed); V, T, sec = {}, {}, {}
    for m, c in learners(seed).items():
        t0 = time.time()
        if m == "SVM":
            s = np.arange(len(tr))
            if len(s) > SVM_MAX: s, _ = train_test_split(s, train_size=SVM_MAX, stratify=y[tr], random_state=seed)
            # Platt scaling on 25% of the SVM's own training rows, so the validation set stays untouched
            a, b = train_test_split(s, test_size=.25, stratify=y[tr][s], random_state=seed)
            c.fit(A["tr"][a], y[tr][a])
            q = LogisticRegression(C=1e6).fit(c.decision_function(A["tr"][b])[:, None], y[tr][b])
            f = lambda Z: q.predict_proba(c.decision_function(Z)[:, None])[:, 1]
        else:
            c.fit(A["tr"], y[tr]); f = lambda Z: c.predict_proba(Z)[:, 1]
        V[m], T[m] = f(A["va"]), f(A["te"]); sec[m] = time.time()-t0
    M = list(V); yv, yt = y[va], y[te]
    auc = np.array([roc_auc_score(yv, V[m]) for m in M])
    ll = np.array([log_loss(yv, V[m]) for m in M])
    W = {"Uniform": np.ones(5)/5, "Adaptive-AUC": auc/auc.sum(),
         "Adaptive-Excess": np.maximum(auc-.5,0)**8/np.sum(np.maximum(auc-.5,0)**8)}
    e = np.exp(-(ll-ll.min())/.05); W["Adaptive-LL"] = e/e.sum()
    b = int(auc.argmax()); pv, pt = dict(V), dict(T)
    for k, w in W.items():
        pv[k] = sum(a*V[m] for a, m in zip(w, M)); pt[k] = sum(a*T[m] for a, m in zip(w, M))
    k4 = [m for m in M if m != "SVM"]; pv["Uniform-noSVM"] = np.mean([V[m] for m in k4],0); pt["Uniform-noSVM"] = np.mean([T[m] for m in k4],0)
    pv["Select-best"], pt["Select-best"] = V[M[b]], T[M[b]]
    S = LogisticRegression(C=1.0).fit(np.c_[tuple(logit(V[m]) for m in M)], yv)
    pt["Stacking"] = S.predict_proba(np.c_[tuple(logit(T[m]) for m in M)])[:, 1]
    rows = []
    def add(k, p, thr, cal):
        rows.append(dict(Dataset=name, Seed=seed, Method=k, Recal=cal, ROC_AUC=roc_auc_score(yt,p), PR_AUC=average_precision_score(yt,p),
            Brier=brier_score_loss(yt,p), LogLoss=log_loss(yt,np.clip(p,1e-6,1-1e-6)), ECE=ece(yt,p), F1_05=f1_score(yt,p>=.5), F1_tuned=f1_score(yt,p>=thr) if thr is not None else np.nan, Acc=accuracy_score(yt,p>=.5)))
    for k, p in pt.items():
        add(k, p, best_thr(yv, pv[k]) if k in pv else None, 0)
        if k in pv: add(k, platt(pv[k], yv, p), None, 1)
    fair = []
    if name in SEX:
        col, code = SEX[name]; sx = X[col].astype(str).map(code).to_numpy(); gv, gt = sx[va], sx[te]; p0, q0 = pv["Adaptive-AUC"], pt["Adaptive-AUC"]
        thr = {"single": {g: .5 for g in ("Female","Male")}}
        tpr = np.mean(p0[yv==1] >= .5)
        thr["equal-opportunity"] = {g: np.quantile(p0[(yv==1)&(gv==g)], 1-tpr) for g in ("Female","Male")}
        sel = np.mean(p0 >= .5); thr["parity"] = {g: np.quantile(p0[gv==g], 1-sel) for g in ("Female","Male")}
        for k, t in thr.items():
            h = q0 >= np.where(gt=="Female", t["Female"], t["Male"])
            r = dict(Dataset=name, Seed=seed, Policy=k, Acc=np.mean(h==yt), F1=f1_score(yt,h))
            for g in ("Female","Male"):
                z = gt==g; r.update({f"Sel_{g}": h[z].mean(), f"TPR_{g}": h[z&(yt==1)].mean(), f"FPR_{g}": h[z&(yt==0)].mean(), f"thr_{g}": t[g]})
            fair.append(r)
    wt = [dict(Dataset=name, Seed=seed, Scheme=k, **dict(zip(M, w))) for k, w in W.items()]
    return rows, fair, wt, dict(Dataset=name, Seed=seed, Selected=M[b], **sec)
if __name__ == "__main__":
    import os
    from pathlib import Path
    O = Path(__file__).resolve().parent/"results"; O.mkdir(exist_ok=True); R, F, Wt, S = [], [], [], []
    for name, n in [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]]:
        for s in range(n):
            t = time.time(); a, b, c, d = run(name, s); R += a; F += b; Wt += c; S.append(d)
            print(name, s, round(time.time()-t, 1), flush=True)
            tag = "_".join(x.split(":")[0] for x in sys.argv[1:])
            for k, v in [("splits",R),("fair",F),("weights",Wt),("info",S)]:
                if v: pd.DataFrame(v).to_csv(O/f"{k}_{tag}.csv", index=False)
