"""Build evidence records with readable names and values for the LLM narrator test (Study 3)."""
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from common import *
G = {1:"checking account status",2:"loan duration in months",3:"credit history",4:"loan purpose",5:"loan amount",6:"savings",7:"years in current job",8:"instalment rate",
     9:"personal status and sex",10:"other debtors",11:"years at current address",12:"property",13:"age",14:"other instalment plans",15:"housing",16:"number of existing credits",17:"job type",18:"number of dependants",19:"telephone",20:"foreign worker"}
CODE = dict(A11="below 0 DM",A12="0 to 200 DM",A13="200 DM or more",A14="no checking account",A30="no credits taken",A31="all credits at this bank paid",A32="existing credits paid so far",A33="past payment delays",A34="critical account",
 A40="new car",A41="used car",A42="furniture",A43="radio or television",A44="appliances",A45="repairs",A46="education",A48="retraining",A49="business",A410="other",A61="below 100 DM",A62="100 to 500 DM",A63="500 to 1000 DM",A64="1000 DM or more",A65="unknown or none",
 A71="unemployed",A72="under 1",A73="1 to 4",A74="4 to 7",A75="7 or more",A91="male, divorced",A92="female, not single",A93="male, single",A94="male, married",A101="none",A102="co-applicant",A103="guarantor",A121="real estate",A122="savings agreement or insurance",A123="car or other",A124="none or unknown",
 A141="bank",A142="stores",A143="none",A151="rent",A152="own",A153="free",A171="unskilled non-resident",A172="unskilled resident",A173="skilled",A174="management",A191="none",A192="yes",A201="yes",A202="no")
TGT = {"Adult":"income above $50K a year","GermanCredit":"bad credit risk","BankAdditional":"client subscribes to a term deposit"}
def main(n=30, seed=7):
    rng = np.random.default_rng(seed); out = []
    for name in TGT:
        X, y = load(name)
        if name == "GermanCredit":
            X = X.rename(columns={f"Attribute{i}": v for i, v in G.items()}).replace(CODE)
        tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=0)
        P = prep(X); A = P.fit_transform(X.iloc[tr]); mods = [learners(0)[m].fit(A, y[tr]) for m in ("LR","RF","ET","XGB")]
        f = lambda Z: np.mean([m.predict_proba(P.transform(Z))[:, 1] for m in mods], 0); num = X.select_dtypes("number").columns
        S = X.iloc[rng.permutation(te)[:400]].reset_index(drop=True); p = f(S); ref = {c: X[c].iloc[tr].median() if c in num else X[c].iloc[tr].mode()[0] for c in X}
        Dl = pd.DataFrame({c: p - f(S.assign(**{c: ref[c]})) for c in X}); k = 0
        for r in range(len(S)):
            ev = [(c, round(float(Dl.loc[r, c]), 4)) for c in Dl.iloc[r].abs().sort_values(ascending=False).index[:6]]
            if abs(ev[0][1]) < .05 or min(abs(d) for _, d in ev) < .0005 or not .03 < p[r] < .97: continue
            cond = "plain" if k % 3 == 2 else "strict"; flip = (k // 3) % 2 == 0
            e = [dict(feature=c, value=str(S.loc[r, c]), typical=str(ref[c]), change=f"{-d if flip and i==0 else d:+.4f}") for i, (c, d) in enumerate(ev)]
            out.append(dict(dataset=name, cond=cond, flipped=bool(flip), outcome=TGT[name], p=f"{100*p[r]:.1f}%", evidence=e)); k += 1
            if k == n: break
        print(name, k)
    rng.shuffle(out); O = Path(__file__).resolve().parent/"results"; W = Path(__file__).resolve().parent/"llm_inputs"; W.mkdir(exist_ok=True)
    for i, r in enumerate(out): r["id"] = f"R{i+1:02d}"
    json.dump(out, open(O/"llm_records.json", "w"), indent=1)
    st = [r for r in out if r["cond"]=="strict"]; pl = [r for r in out if r["cond"]=="plain"]
    for fn, rs in (("A", st[:30]), ("B", st[30:]), ("C", pl)):
        t = ""
        for r in rs:
            t += f"### {r['id']}\nOutcome predicted: {r['outcome']}\nPredicted probability: {r['p']}\nEvidence (largest first):\n" + "".join(f"- {e['feature']}: value {e['value']} (typical {e['typical']}); probability change {e['change']}\n" for e in r["evidence"]) + "\n"
        (W/f"records_{fn}.txt").write_text(t); print(fn, len(rs), len(t), sum(r["flipped"] for r in rs))
if __name__ == "__main__": main()
