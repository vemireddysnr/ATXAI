"""Test a generative LLM as narrator. Works with any OpenAI-compatible chat endpoint.

  export LLM_BASE_URL=https://.../v1   LLM_API_KEY=...   LLM_MODEL=model-name
  python llm_test.py --n 100

It sends evidence records (feature names, model sensitivities, probability; no raw rows) and applies checks C1-C4.
C3 uses a word list that misses some causal phrasing, so also read a sample of the texts by hand.
"""
import argparse, json, os, urllib.request, pandas as pd
from pathlib import Path
from contract import records, check, CAV
PROMPT = """Explain this model prediction in plain English for a decision maker.
Rules: use only the evidence. Mention every item once, in the given order, each written exactly as 'name: probability change +0.0000'.
State the probability exactly as '{p:.1f}% probability'. Do not use causal language. End with exactly this sentence: {cav}
Evidence: probability of class 1 = {p:.1f}%. {ev}"""
def ask(text):
    r = urllib.request.Request(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", method="POST",
        data=json.dumps({"model": os.environ["LLM_MODEL"], "temperature": 0, "messages": [{"role": "user", "content": text}]}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "")})
    with urllib.request.urlopen(r, timeout=120) as f: return json.load(f)["choices"][0]["message"]["content"]
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=100, help="records per dataset"); n = a.parse_args().n; out = []
    for name, p, ev in records(n):
        t = ask(PROMPT.format(p=100*p, cav=CAV, ev="; ".join(f"{f}: probability change {d:+.4f}" for f, d in ev)))
        out.append(dict(Dataset=name, Text=t, **check(p, ev, t)))
    R = pd.DataFrame(out); O = Path(__file__).resolve().parent/"results"; O.mkdir(exist_ok=True); R.to_csv(O/"llm_test.csv", index=False)
    R["All"] = R[["C1","C2","C3","C4"]].all(axis=1); print(R.groupby("Dataset")[["C1","C2","C3","C4","All"]].mean().round(3))
