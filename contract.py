"""Evidence contract: template narrator, checker for C1-C4, and fault-injection test on many records."""
import re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from common import *
CAV = "These are associations in the fitted model, not proof of causal effects."
def narrate(p, ev):
    return f"The model assigns a {100*p:.1f}% probability to class 1. The largest model-sensitivity signals are: " + \
        "; ".join(f"{f}: probability change {d:+.4f}" for f, d in ev) + ". " + CAV
CAUS = re.compile(r"\b(caus\w*|because of|due to|leads? to|led to|results? in|effect of|would (increase|decrease|raise|lower|reduce))\b", re.I)
def check(p, ev, text):
    body = text.replace(CAV, ""); got = re.findall(r"([\w.\-]+): probability change ([+-]\d+\.\d{4})", body)
    want = [(f, f"{d:+.4f}") for f, d in ev]; m = re.search(r"(\d+\.\d)% probability", body)
    return dict(C1=bool(m) and m[1]==f"{100*p:.1f}" and all(g in want for g in got), C2=got==want, C3=not CAUS.search(body), C4=CAV in text)
CAUSAL = ["Changing {f} would raise the probability.", "This outcome is due to {f}.", "{f} drives the result.", "Improving {f} will make approval more likely.", "The decision was caused by {f}.", "To get a better outcome, change {f}."]
def faults(p, ev, rng, nc):
    i = rng.integers(len(ev)); j = (i+1) % len(ev); f, d = ev[i]; a = list(ev)
    sg = a.copy(); sg[i] = (f, -d); vl = a.copy(); vl[i] = (f, d*1.5 + np.copysign(.01, d)); sw = a.copy(); sw[i], sw[j] = (ev[j][0], d), (f, ev[j][1])
    t = narrate(p, ev)
    return {"Sign flipped": narrate(p, sg), "Value altered": narrate(p, vl), "Features swapped": narrate(p, sw), "Item omitted": narrate(p, a[:i]+a[i+1:]),
            "Probability altered": narrate(min(p+.05, .999), ev) if p < .9 else narrate(p-.05, ev), "Caveat removed": t.replace(CAV, "").strip(), "Causal sentence added": t + " " + CAUSAL[nc % len(CAUSAL)].format(f=f)}
def records(n=200, rng=None):
    """Yield (dataset, probability, evidence) for n random test rows per dataset."""
    rng = rng or np.random.default_rng(0)
    for name in ("Adult", "GermanCredit", "BankAdditional"):
        X, y = load(name); tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=0)
        P = prep(X); A = P.fit_transform(X.iloc[tr]); mods = [learners(0)[m].fit(A, y[tr]) for m in ("LR","RF","ET","XGB")]
        f = lambda Z: np.mean([m.predict_proba(P.transform(Z))[:, 1] for m in mods], 0)
        S = X.iloc[rng.choice(te, n, replace=False)].reset_index(drop=True); num = X.select_dtypes("number").columns
        ref = {c: X[c].iloc[tr].median() if c in num else X[c].iloc[tr].mode()[0] for c in X}; p = f(S); Dl = {}
        for c in X:
            Z = S.copy(); Z[c] = ref[c]; Dl[c] = p - f(Z)
        Dl = pd.DataFrame(Dl)
        for r in range(len(S)):
            ev = [(c, float(Dl.loc[r, c])) for c in Dl.iloc[r].abs().sort_values(ascending=False).index[:6]]
            ev = [(c, d) for c, d in ev if f"{abs(d):.4f}" != "0.0000"]
            if len(ev) >= 2: yield name, float(p[r]), ev
if __name__ == "__main__":
    R = []; rng = np.random.default_rng(1)
    for r, (name, p, ev) in enumerate(records()):
        R.append(dict(Dataset=name, Fault="None (template)", Form="", Flag=not all(check(p, ev, narrate(p, ev)).values())))
        for k, t in faults(p, ev, rng, r).items():
            R.append(dict(Dataset=name, Fault=k, Form=CAUSAL[r % len(CAUSAL)] if k.startswith("Causal") else "", Flag=not all(check(p, ev, t).values())))
    R = pd.DataFrame(R); O = Path(__file__).resolve().parent/"results"; O.mkdir(exist_ok=True); R.to_csv(O/"contract.csv", index=False)
    print(R.groupby("Fault").Flag.agg(["mean","sum","size"])); print(R[R.Form!=""].groupby("Form").Flag.agg(["mean","size"]))
