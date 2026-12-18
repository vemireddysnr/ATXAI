"""Cross-fitted doubly robust (AIPW) estimates with overlap diagnostics, influence-function standard errors and E-values."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from common import *
def evalue(rr):
    rr = max(rr, 1/rr); return rr + np.sqrt(rr*(rr-1))
def aipw(Z, T, Y, kind, seeds=5, K=5, trim=.05):
    out = []
    for s in range(seeds):
        e = np.zeros(len(Y)); m0 = e.copy(); m1 = e.copy()
        mk = (lambda: make_pipeline(prep(Z), LogisticRegression(max_iter=3000))) if kind == "logistic" else \
             (lambda: make_pipeline(prep(Z), HistGradientBoostingClassifier(max_iter=120, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=20, random_state=s)))
        for a, b in StratifiedKFold(K, shuffle=True, random_state=s).split(Z, 2*T+Y):
            e[b] = mk().fit(Z.iloc[a], T[a]).predict_proba(Z.iloc[b])[:, 1]
            for t, m in ((0, m0), (1, m1)):
                i = a[T[a]==t]; m[b] = mk().fit(Z.iloc[i], Y[i]).predict_proba(Z.iloc[b])[:, 1]
        k = (e > trim) & (e < 1-trim)
        p1 = (m1 + T*(Y-m1)/e)[k]; p0 = (m0 + (1-T)*(Y-m0)/(1-e))[k]; d = p1-p0
        w = np.where(T==1, 1/e, 1/(1-e))[k]
        def smd(w_):
            A = prep(Z).fit_transform(Z[k]); t = T[k]==1
            a1 = np.average(A[t],0,w_[t]); a0 = np.average(A[~t],0,w_[~t]); sd = np.sqrt((A[t].var(0)+A[~t].var(0))/2)
            return np.nanmax(abs((a1-a0)[sd>1e-8]/sd[sd>1e-8]))
        out.append([d.mean(), d.std(ddof=1)/np.sqrt(k.sum()), k.mean(), p1.mean(), p0.mean(), smd(np.ones(k.sum())), smd(w), Y[k][T[k]==1].mean()-Y[k][T[k]==0].mean()])
    o = np.array(out); th = np.median(o[:,0]); se = np.sqrt(np.median(o[:,1]**2+(o[:,0]-th)**2)); m = np.median(o, 0)
    rr = m[3]/m[4]; lim = th-1.96*se if th>0 else th+1.96*se
    return dict(est=th, se=se, lo=th-1.96*se, hi=th+1.96*se, kept=m[2], smd_before=m[5], smd_after=m[6], naive_trim=m[7], risk1=m[3], risk0=m[4], RR=rr, Evalue=evalue(rr),
                Evalue_CI=evalue((m[4]+lim)/m[4]) if np.sign(lim)==np.sign(th) and m[4]+lim>0 else 1.0)
def main():
    Q = []
    X, y = load("BankAdditional")
    Q.append(("Bank: cellular vs telephone contact", X[["age","job","marital","education","default","housing","loan","month","day_of_week","pdays","previous","poutcome","emp.var.rate","cons.price.idx","cons.conf.idx","euribor3m","nr.employed"]], (X.contact=="cellular").to_numpy().astype(int), y))
    X, y = load("GermanCredit")
    Q.append(("German: loan longer than 24 months", X[[f"Attribute{i}" for i in (1,3,4,5,6,7,9,10,12,13,14,15,16,17,18,19,20)]], (X.Attribute2>24).to_numpy().astype(int), y))
    X, y = load("Adult")
    k = (X.age>=25).to_numpy()
    Q.append(("Adult: bachelor's degree or higher, age 25+", X.loc[k, ["age","race","sex","native-country"]].reset_index(drop=True), (X["education-num"]>=13).to_numpy()[k].astype(int), y[k]))
    R = []
    for n, Z, T, Y in Q:
        for kind in ("logistic", "boosting"):
            r = dict(Question=n, Nuisance=kind, N=len(Y), Treated=T.mean(), Naive=Y[T==1].mean()-Y[T==0].mean(), **aipw(Z, T, Y, kind)); R.append(r)
            print({a: (round(b,4) if not isinstance(b,str) else b) for a, b in r.items()}, flush=True)
    O = Path(__file__).resolve().parent/"results"; O.mkdir(exist_ok=True); pd.DataFrame(R).to_csv(O/"causal.csv", index=False)
if __name__ == "__main__":
    main()
