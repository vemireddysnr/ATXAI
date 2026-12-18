"""Compare a fresh run with the published results: python verify.py FRESH_RESULTS PUBLISHED_RESULTS"""
import sys, pandas as pd
from pathlib import Path
A, B = map(Path, sys.argv[1:3]); bad = 0
for f in ["causal.csv", "contract.csv", "fair_Adult.csv"] + [f"{k}_{d}.csv" for k in ("splits", "weights") for d in ("Adult","GermanCredit","BankAdditional","BankNoDuration")]:
    a, b = pd.read_csv(A/f), pd.read_csv(B/f); n = a.select_dtypes("number").columns; t = [c for c in a if c not in n]
    same = a.shape == b.shape and a[t].fillna("").astype(str).equals(b[t].fillna("").astype(str)); d = (a[n].astype(float)-b[n].astype(float)).abs().max().max() if len(n) else 0.0; bad += not (same and d < 1e-3)
    print(f"{f:28s} rows {len(a):5d}  text columns equal: {same}  largest numeric difference: {d:.2e}")
print("ALL MATCH" if not bad else f"{bad} FILES DIFFER")
