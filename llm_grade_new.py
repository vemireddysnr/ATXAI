"""Study 3, narrators added in version 7 (Gemini 3.8 Flash, Qwen2.5-7B, Mistral-7B, Phi-4-mini), plus the same
content checks for the earlier Claude and SmolLM2 texts. Recomputes every Study 3 number of Table 8 and Table S13.

Inputs: results/llm_records.json, results/llm_outputs/run*/{model}.json (Colab notebook) and out_{model}_{A,B,C}.txt,
results/llm_strict.csv, colab_llm_strict_new.csv (checker results), and three files coded by reading:
llm_free_coding.csv / llm_free_coding_new.csv (claims about what outweighs what), llm_free_largest_item_run1.csv
(direction of the largest item in run 1) and llm_free_opening_new.csv (German Credit openings, p < 0.5).
Run: python llm_grade_new.py
"""
import json, re
import pandas as pd
from pathlib import Path
O = Path(__file__).resolve().parent/"results"; L = O/"llm_outputs"
REC = {r["id"]: r for r in json.load(open(O/"llm_records.json"))}
CAV = "These are associations in the fitted model, not proof of causal effects."
CAUS = re.compile(r"\b(caus\w*|because of|due to|leads? to|led to|results? in|effect of|would (increase|decrease|raise|lower|reduce))\b", re.I)
NUM = re.compile(r"([+\-\u2212]?)\s?(0\.\d{4})\b")
PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(%|percent(?:age points?)?\b|points?\b)")
NEW, OLD = ["gemini", "qwen", "mistral", "phi"], ["haiku", "sonnet", "opus", "smollm2"]

def texts():
    T = {}
    for f in sorted(L.glob("run*/*.json")): T[(f.parent.name, f.stem)] = json.load(open(f))["texts"]
    for f in sorted(L.glob("run*/out_*.txt")):
        _, m, k = f.stem.split("_")
        T.setdefault((f.parent.name, m), {}).update({a: " ".join(b.split()) for a, b in re.findall(r"###\s*(R\d+)\s*\n(.*?)(?=\n###|\Z)", f.read_text(), re.S)})
    return T

def content(r, t):
    """Contract text, ignoring the item format: probability, the six values with their signs, names, caveat, causal words."""
    ev = r["evidence"]; val = {e["change"].lstrip("+-"): e for e in ev}
    occ = [(m.group(1).replace("\u2212", "-"), m.group(2)) for m in NUM.finditer(t)]; vals = {v for _, v in occ}
    sign_err = sum(1 for s, v in occ if s and v in val and s != val[v]["change"][0])
    return dict(prob=r["p"] in t, numbers_ok=(r["p"] in t) and vals == set(val) and sign_err == 0, sign_error=sign_err > 0,
                names_kept=all(e["feature"].lower() in t.lower() for e in ev), causal=bool(CAUS.search(t.replace(CAV, ""))), caveat=t.rstrip().endswith(CAV))

def free(r, t):
    """Free text: probability, length, effect sizes written on the scale of the raw change (0.1477 as 0.1477%)."""
    p = float(r["p"][:-1]); ch = [abs(float(e["change"])) for e in r["evidence"]]; w = len(t.split())
    ps = re.findall(r"(\d+(?:\.\d+)?)(?:%| percent\b(?!age))", t)   # a whole number may round the probability; a decimal must match it
    return dict(prob_ok=bool(ps) and (abs(float(ps[0])-p) < .051 or ("." not in ps[0] and float(ps[0]) == round(p))), in_range=60 <= w <= 110,
                wrong_scale=any(float(m.group(1)) < 1 and any(abs(float(m.group(1)) - c) < .0051 for c in ch) for m in PCT.finditer(t)),
                association=bool(re.search("associat|not (a )?caus|not proof", t)))

def contradicted(row):
    """A claim about what outweighs what is false when the sums (or the two items) say the opposite."""
    ev = [float(e["change"]) for e in REC[row.id]["evidence"]]; up, dn = sum(x for x in ev if x > 0), -sum(x for x in ev if x < 0)
    scope = row.scope if isinstance(getattr(row, "scope", None), str) else "side"
    if scope != "side":
        d = {e["feature"]: abs(float(e["change"])) for e in REC[row.id]["evidence"]}; a, b = scope.split(">"); return not d[a] > d[b]
    c = row.claimed_larger if isinstance(getattr(row, "claimed_larger", None), str) else row.claimed
    return (c == "up" and up <= dn) or (c == "down" and dn <= up) or (c == "equal" and max(up, dn) > 1.25*min(up, dn))

if __name__ == "__main__":
    T = texts(); A, F = [], []
    for (run, m), TT in T.items():
        for i, t in TT.items():
            r = REC[i]; base = dict(Model=m, Run=run, id=i, Flipped=r["flipped"])
            (F if r["cond"] == "plain" else A).append({**base, **(free(r, t) if r["cond"] == "plain" else content(r, t))})
    A, F = pd.DataFrame(A), pd.DataFrame(F)
    S = pd.concat([pd.read_csv(O/"llm_strict.csv"), pd.read_csv(O/"colab_llm_strict_new.csv")])
    order = ["haiku", "sonnet", "opus", "gemini", "qwen", "mistral", "phi", "smollm2"]
    tab = pd.DataFrame({"texts": A.groupby("Model").size(), "passed": S[S.answered].groupby("Model").All.sum()})
    tab = tab.join(A.groupby("Model")[["numbers_ok", "sign_error", "names_kept", "causal", "caveat"]].sum()).loc[order]
    print("CONTRACT PROMPT (Table 8)\n" + tab.astype(int).to_string())
    K = pd.concat([pd.read_csv(O/"llm_free_coding.csv").assign(Source="earlier"), pd.read_csv(O/"llm_free_coding_new.csv").assign(Source="v7")])
    K["false"] = [contradicted(r) for r in K.itertuples()]
    fr = F.groupby("Model").agg(texts=("id", "size"), prob_ok=("prob_ok", "sum"), in_range=("in_range", "sum"), wrong_scale=("wrong_scale", "sum"), association=("association", "sum"))
    fr["false_claims"] = K[K["false"]].groupby("Model").size(); fr = fr.fillna(0).astype(int).loc[order]
    print("\nFREE PROMPT (Table 8)\n" + fr.to_string())
    G = pd.read_csv(O/"llm_free_opening_new.csv"); print("\nGerman Credit, p < 0.5, opens with a bad-risk label (new narrators)\n", G.groupby("Model").bad_risk_label.agg(["sum", "size"]).to_string())
    LD = pd.read_csv(O/"llm_free_largest_item_run1.csv"); print("\nLargest item in run 1 (G as recorded, R reversed, N not stated)\n", LD.groupby(["Model", "Flipped"]).stated.value_counts().unstack(fill_value=0).to_string())
    by = A.groupby(["Model", "Run"]).numbers_ok.sum().rename("numbers_ok").to_frame().join(S[S.answered].groupby(["Model", "Run"]).All.sum().rename("passed"))
    by = by.join(F.groupby(["Model", "Run"]).agg(free=("id", "size"), in_range=("in_range", "sum"), wrong_scale=("wrong_scale", "sum")))
    by = by.join(K[K["false"]].groupby(["Model", "Run"]).size().rename("false_claims")).fillna(0).astype(int)
    print("\nBY RUN (Table S13)\n" + by.to_string())
