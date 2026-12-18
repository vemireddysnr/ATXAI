"""Checks of the analysis code against known answers. Run: python tests.py"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from common import load, prep
from splits import ece, platt, run
from causal import aipw, evalue
from contract import check, narrate, faults, CAV
from summarize import nb_test
def ok(name, cond, info=""): print(("PASS " if cond else "FAIL ") + name, info); assert cond, name
rng = np.random.default_rng(1)
# data
for n, rows, pos in (("Adult", 48842, 11687), ("GermanCredit", 1000, 300), ("BankAdditional", 41188, 4640)):
    X, y = load(n); ok(f"{n}: rows and positives", (len(X), int(y.sum())) == (rows, pos), (len(X), int(y.sum())))
ok("BankNoDuration has no duration column", "duration" not in load("BankNoDuration")[0])
# preprocessing must not learn from validation or test rows
X, y = load("GermanCredit"); P = prep(X).fit(X.iloc[:600]); ok("scaler uses training rows only", np.allclose(P.named_transformers_["num"].mean_, X.iloc[:600].select_dtypes("number").mean()))
# metrics
p = np.array([.1]*10+[.9]*10); ok("ECE of perfect bins is 0", abs(ece(np.array([1]+[0]*9+[1]*9+[0]), p)) < 1e-12); ok("ECE of a constant 0.1 bias", abs(ece(np.array([1]*2+[0]*8+[1]*9+[0]), p)-.05) < 1e-12)
z = rng.normal(size=20000); t = rng.random(20000) < 1/(1+np.exp(-z)); q = 1/(1+np.exp(-3*z-1)); ok("Platt scaling repairs a known distortion", ece(t, platt(q, t, q)) < .02 < ece(t, q), (round(ece(t, q), 3), round(ece(t, platt(q, t, q)), 3)))
d = rng.normal(.2, 1, 12); m, l, h, pv = nb_test(d, 0); r = stats.ttest_1samp(d, 0); ok("corrected t-test equals the ordinary one when the correction is 0", abs(pv-r.pvalue) < 1e-12)
ok("correction widens the interval by the published factor", abs((nb_test(d)[2]-m)/(h-m) - np.sqrt((1/12+1/3)/(1/12))) < 1e-9)
ok("E-value of RR 3.9 is 7.26 (VanderWeele and Ding example)", abs(evalue(3.9)-7.26) < .005); ok("E-value is symmetric", abs(evalue(.5)-evalue(2)) < 1e-12)
# one split: ensemble and fairness rows recomputed another way
rows, fair, wt, info = run("GermanCredit", 3); R = pd.DataFrame(rows); R = R[R.Recal == 0].set_index("Method"); W = pd.DataFrame(wt).set_index("Scheme")[["LR","SVM","RF","ET","XGB"]]
ok("weights are non-negative and sum to 1", (W.values >= 0).all() and np.allclose(W.sum(axis=1), 1)); ok("ensemble Brier score is at most the average of its members", R.Brier["Uniform"] <= R.Brier[["LR","SVM","RF","ET","XGB"]].mean())
ok("selected learner's row is repeated exactly", np.isclose(R.ROC_AUC["Select-best"], R.ROC_AUC[info["Selected"]]))
# causal estimator on simulated data with a known effect and strong confounding
est = []
for s in range(6):
    g = np.random.default_rng(s); n = 4000; a, b = g.normal(size=n), g.normal(size=n); c = g.choice(list("xyz"), n); e = 1/(1+np.exp(-(.8*a-.5*b+(c == "x")*.6))); T = (g.random(n) < e).astype(int)
    f = lambda tt: 1/(1+np.exp(-(-1+.9*a+.6*b-.4*(c == "y")+.7*tt))); Y = (g.random(n) < f(T)).astype(int); true = (f(1)-f(0)).mean(); Z = pd.DataFrame(dict(a=a, b=b, c=c))
    r = aipw(Z, T, Y, "logistic", seeds=2); est.append((r["est"]-true, Y[T == 1].mean()-Y[T == 0].mean()-true, r["lo"] <= true <= r["hi"]))
E = np.array(est, float); ok("doubly robust estimate recovers a known effect; raw difference does not", abs(E[:, 0].mean()) < .012 and abs(E[:, 1].mean()) > .05, f"mean error {E[:,0].mean():+.4f}, raw error {E[:,1].mean():+.4f}, intervals covering {int(E[:,2].sum())}/6")
# checker
ev = [("age", -.1234), ("job", .05), ("loan", -.0101)]; t0 = narrate(.42, ev); ok("checker accepts the template", all(check(.42, ev, t0).values()))
F = faults(.42, ev, rng, 0); ok("checker flags every structural fault", all(not all(check(.42, ev, v).values()) for k, v in F.items() if not k.startswith("Causal")))
print("all tests passed")
