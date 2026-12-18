"""Extra checks with the Study 1 pipeline (scikit-learn 1.6.1): corrected robustness test, and agreement between
explanations of the random forest and of the ensemble.  python study1_extra.py GermanCredit Adult BankNoDuration"""
import sys, types, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; S1 = next(p for p in (H.parent/"study1_code", H.parent/"orig"/"ATXAI_Q1_Q3_Code") if p.exists()); sys.path.insert(0, str(S1))
if "ucimlrepo" not in sys.modules: m = types.ModuleType("ucimlrepo"); m.fetch_ucirepo = None; sys.modules["ucimlrepo"] = m
import atxai_q1_q3_reproducibility as A
from common import load
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
O = H/"results"; LEV = (.1, .2, .3); NOI = (.05, .1, .2); REP = 5
def data(n):
    X, y = load(n); X = X.astype({c: object for c in X.columns if X[c].dtype.kind not in "if"})
    if n == "Adult": X = X.replace("missing", np.nan)
    return X, pd.Series(y)
R, G = [], []
for n in sys.argv[1:]:
    X, y = data(n); Xt, Xv, Xs, yt, yv, ys = A.split_data(X, y); T = {k: Pipeline([("preprocessor", A.make_preprocessor(Xt)), ("classifier", clone(e))]).fit(Xt, yt) for k, e in A.get_model_definitions().items()}
    s = {k: A.safe_auc(yv, p.predict_proba(Xv)[:, 1]) for k, p in T.items()}; w = {k: v/sum(s.values()) for k, v in s.items()}; print(n, "weights", {k: round(v, 4) for k, v in w.items()}, flush=True)
    def pred(Z): q = {k: T[k].predict_proba(Z)[:, 1].astype(float) for k in T}; q["Ensemble"] = sum(w[k]*q[k] for k in w); return q
    rng = np.random.default_rng(42); Z0 = Xs if len(Xs) <= 3000 else Xs.sample(3000, random_state=42); z = ys.loc[Z0.index].to_numpy(); num = Xt.select_dtypes("number").columns; sd = Xt[num].std(); P0 = pred(Z0)
    for kind, levels in (("Missing", LEV), ("Noise", NOI)):
        for l in levels:
            for r in range(REP):
                Z = Z0.copy()
                if kind == "Missing": Z = Z.mask(rng.random(Z.shape) < l)
                else: Z[num] = Z[num].astype(float) + rng.normal(size=(len(Z), len(num)))*sd.to_numpy()*l
                for c in num: Z[c] = Z[c].astype(float)
                for k, p in pred(Z).items(): R.append(dict(Dataset=n, Kind=kind, Level=l, Rep=r, Model=k, N=len(Z), ROC_clean=A.safe_auc(z, P0[k]), ROC=A.safe_auc(z, p), Acc_clean=np.mean((P0[k] >= .5) == z), Acc=np.mean((p >= .5) == z), Flip=np.mean((p >= .5) != (P0[k] >= .5)), MAE=np.abs(p-P0[k]).mean()))
        print(n, kind, flush=True)
    ref = {c: float(Xt[c].median()) if c in num else Xt[c].mode()[0] for c in X}; S = Xs.sample(200, random_state=42); p0 = pred(S); D = {k: {} for k in ("RandomForest", "XGBoost", "Ensemble")}
    for c in X:
        q = pred(S.assign(**{c: ref[c]}))
        for k in D: D[k][c] = p0[k]-q[k]
    D = {k: pd.DataFrame(v, index=S.index) for k, v in D.items()}
    for k in ("RandomForest", "XGBoost"):
        for i in S.index:
            a, b = D[k].loc[i], D["Ensemble"].loc[i]; ta, tb = a.abs().sort_values(ascending=False).index, b.abs().sort_values(ascending=False).index; t3 = [c for c in tb[:3] if abs(b[c]) > 1e-6]
            G.append(dict(Dataset=n, Model=k, top1=ta[0] == tb[0], overlap3=len(set(ta[:3]) & set(tb[:3]))/3, sign3=np.mean([np.sign(a[c]) == np.sign(b[c]) for c in t3]) if t3 else np.nan, rho=spearmanr(a, b)[0], same_class=(p0[k][S.index.get_loc(i)] >= .5) == (p0["Ensemble"][S.index.get_loc(i)] >= .5)))
    pd.DataFrame(R).to_csv(O/"robustness.csv", index=False); pd.DataFrame(G).to_csv(O/"explanation_agreement.csv", index=False); print(n, "done", flush=True)
