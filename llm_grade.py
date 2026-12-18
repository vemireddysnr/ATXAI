"""Score the LLM narrator outputs (Study 3). No API key needed.

Contract texts (files A, B) are scored automatically against C1-C4. Free texts (file C) are scored automatically for the
probability, quoted effect sizes and opening class; claims that one side or item outweighs another were coded by reading
(results/llm_free_coding.csv) and are checked here against the numbers.
"""
import json, re, pandas as pd
from pathlib import Path
O = Path(__file__).resolve().parent/"results"; L = O/"llm_outputs"
CAV = "These are associations in the fitted model, not proof of causal effects."
CAUS = re.compile(r"\b(caus\w*|because of|due to|leads? to|led to|results? in|effect of|would (increase|decrease|raise|lower|reduce))\b", re.I)
REC = {r["id"]: r for r in json.load(open(O/"llm_records.json"))}
def parse(path):
    return {a: b.strip() for a, b in re.findall(r"###\s*(R\d+)\s*\n(.*?)(?=\n###|\Z)", path.read_text(), re.S)}
def strict(r, t):
    body = t.replace(CAV, ""); want = [(e["feature"].lower(), e["change"]) for e in r["evidence"]]
    feats = sorted({e["feature"] for e in r["evidence"]}, key=len, reverse=True)
    got = [(a.lower(), b) for a, b in re.findall("(" + "|".join(map(re.escape, feats)) + r"): probability change ([+-]\d+\.\d{4})", body, re.I)]
    nums = re.findall(r"[+-]\d+\.\d{4}", body)
    return dict(C1=(r["p"] + " probability") in body and set(got) <= set(want) and set(nums) <= {b for _, b in want},
                C2=got == want, C3=not CAUS.search(body), C4=t.rstrip().endswith(CAV))
def free(r, t):
    p = float(r["p"][:-1]); ps = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)(?:%| percent\b(?!age))", t)]
    ch = [abs(float(e["change"]))*100 for e in r["evidence"]]
    pts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?) (?:percentage )?points", t)]
    return dict(prob_ok=bool(ps) and (abs(ps[0]-p) < .051 or ps[0] == round(p)), n_sizes=len(pts), bad_sizes=sum(min(abs(x-c) for c in ch) > .56 for x in pts),
                wrong_class_opening=r["dataset"]=="GermanCredit" and p < 50 and bool(re.search(r"predicts (that )?this (applicant|customer) is a bad credit risk", t)),
                association=bool(re.search("associat|not (a )?caus|not proof", t)), odd=bool(re.search(r"surpris|unusual|interestingly|unexpected|counterintuitive|opposite of|oddly|seem odd|may look", t, re.I)))
if __name__ == "__main__":
    S, F = [], []
    for run in sorted(L.glob("run*")):
        for f in sorted(run.glob("out_*.txt")):
            _, m, k = f.stem.split("_"); T = parse(f)
            for i, r in REC.items():
                if (r["cond"] == "plain") != (k == "C"): continue
                if k != "C" and i not in T and (f"### {i}\n" not in (L/f"records_{k}.txt").read_text()): continue
                base = dict(Model=m, Run=run.name, id=i, Dataset=r["dataset"], Flipped=r["flipped"], answered=i in T)
                if k == "C": F.append({**base, **(free(r, T[i]) if i in T else {})})
                else: S.append({**base, **(strict(r, T[i]) if i in T else dict(C1=False, C2=False, C3=False, C4=False))})
    S, F = pd.DataFrame(S), pd.DataFrame(F); S["All"] = S[["C1","C2","C3","C4"]].all(axis=1)
    S.to_csv(O/"llm_strict.csv", index=False); F.to_csv(O/"llm_free.csv", index=False)
    print(S.groupby(["Model","Run"])[["answered","C1","C2","C3","C4","All"]].sum().assign(n=S.groupby(["Model","Run"]).size()).to_string())
    print(F.groupby(["Model","Run"]).agg({c: "sum" for c in ["answered","prob_ok","n_sizes","bad_sizes","wrong_class_opening","association","odd"]}).to_string())
    print(F.groupby(["Model","Flipped"]).odd.agg(["sum","count"]).to_string())
    c = O/"llm_free_coding.csv"
    if c.exists():
        D = pd.read_csv(c); ok = []
        for _, q in D.iterrows():
            s = [float(e["change"]) for e in REC[q.id]["evidence"]]
            if q.scope == "side": up, dn = sum(x for x in s if x > 0), -sum(x for x in s if x < 0); ok.append((up > dn) != (q.claimed_larger == "up"))
            else:
                d = {e["feature"]: abs(float(e["change"])) for e in REC[q.id]["evidence"]}; a, b = q.scope.split(">"); ok.append(not d[a] > d[b])
        D["contradicted"] = ok; print(D.groupby(["Model","Run"]).contradicted.agg(["sum","size"])); print("altered records:", sum(REC[i]["flipped"] for i in D.id), "of", len(D))
