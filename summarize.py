"""Recompute every Study 2 number in the paper's tables and text from results/*.csv."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
O = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent/"results"
DS = ["Adult", "GermanCredit", "BankAdditional", "BankNoDuration"]
MET = ["LR","SVM","RF","ET","XGB","Uniform","Uniform-noSVM","Adaptive-AUC","Adaptive-Excess","Adaptive-LL","Select-best","Stacking"]
def nb_test(d, ratio=1/3):
    """Corrected resampled t-test (Nadeau and Bengio 2003). ratio = test rows / training rows = 0.2/0.6."""
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n + ratio)*d.var(ddof=1)); t = d.mean()/se
    return d.mean(), d.mean()-stats.t.ppf(.975, n-1)*se, d.mean()+stats.t.ppf(.975, n-1)*se, 2*stats.t.sf(abs(t), n-1)
def main():
    S = pd.concat([pd.read_csv(O/f"splits_{d}.csv") for d in DS]); R = S[S.Recal == 0]
    for c in ("ROC_AUC", "PR_AUC", "LogLoss", "ECE"):
        M = R.groupby(["Method", "Dataset"])[c].mean().unstack().loc[MET, DS]; print(f"\n== mean {c}\n{M.round(3).to_string()}")
        if c != "ECE":
            for b in ("BankNoDuration", "BankAdditional"):
                A = M[["Adult", "GermanCredit", b]]; G = A.max()-A if c != "LogLoss" else A-A.min(); print(f"shortfall with {b} (mean, worst)\n", pd.DataFrame(dict(mean=G.mean(axis=1), worst=G.max(axis=1))).round(4).to_string())
    print("\n== SD of ROC-AUC\n", R.groupby(["Method", "Dataset"]).ROC_AUC.std().unstack().loc[MET, DS].round(4).to_string())
    print("\n== paired differences: mean, 95% interval, p, share of splits where first is larger")
    for c in ("ROC_AUC", "PR_AUC", "LogLoss"):
        P = R.pivot(index=["Dataset", "Seed"], columns="Method", values=c)
        for a, b in (("Adaptive-AUC","Uniform"),("Adaptive-LL","Uniform"),("Adaptive-LL","XGB"),("Adaptive-LL","Stacking"),("Uniform-noSVM","Uniform")):
            for d in DS:
                z = (P[a]-P[b]).loc[d]; m, l, h, p = nb_test(z); print(f"{c:8s} {a} - {b:9s} {d:15s} {m:+.4f} ({l:+.4f}, {h:+.4f}) p={p:.4f} {np.mean(z>0):.0%}")
    Z = S[S.Method == "Adaptive-LL"].pivot(index=["Dataset", "Seed"], columns="Recal", values=["ECE", "LogLoss"])
    print("\n== recalibration of the log-loss ensemble")
    for d in DS: print(d, "ECE", Z["ECE"].loc[d].mean().round(4).tolist(), "log loss change %+.4f p=%.4f" % (nb_test(Z["LogLoss"][1].loc[d]-Z["LogLoss"][0].loc[d])[0::3]))
    F = pd.read_csv(O/"fair_Adult.csv"); F["gap"] = F.TPR_Male-F.TPR_Female; g = F.groupby("Policy").mean(); g["gap_sd"] = F.groupby("Policy").gap.std(); print("\n== threshold policies\n", g.drop(columns="Seed").T.round(4).to_string())
    W = pd.concat([pd.read_csv(O/f"weights_{d}.csv") for d in DS]); print("\n== mean weights\n", W.groupby(["Scheme", "Dataset"])[["LR","SVM","RF","ET","XGB"]].mean().round(3).to_string())
    I = pd.concat([pd.read_csv(O/f"info_{d}.csv") for d in DS]); print("\n== learner chosen on validation data\n", I.groupby("Dataset").Selected.value_counts().to_string())
    print("\n== causal\n", pd.read_csv(O/"causal.csv").round(4).T.to_string()); C = pd.read_csv(O/"contract.csv"); print("\n== checker\n", C.groupby("Fault").Flag.agg(["sum", "size"]).to_string())
def extra():
    r = pd.read_csv(O/"robustness.csv"); r["ROC_loss"] = r.ROC_clean-r.ROC; print("\n== robustness\n", r.groupby(["Dataset","Kind","Level","Model"])[["ROC_loss","Flip","MAE"]].mean().round(4).to_string())
    e = pd.read_csv(O/"explanation_agreement.csv"); print("\n== explanation agreement with the ensemble\n", e.groupby(["Dataset","Model"])[["top1","overlap3","sign3","rho"]].mean().round(3).to_string())
    z = pd.read_csv(O/"sensitivity.csv"); print("\n== weight sensitivity\n", z.groupby(["Rule","Param","Dataset"])[["ROC_AUC","PR_AUC","MaxWeight"]].mean().round(4).to_string())

NEW = ["BankFull", "CreditDefault", "Diabetes", "StudentDropout"]   # added in version 7, run with the Colab notebook
def extended():
    """Tables 4-6 and S6-S9, S12 of version 7: all eight settings."""
    D8 = DS + [d for d in NEW if (O/f"splits_{d}.csv").exists()]; S = pd.concat([pd.read_csv(O/f"splits_{d}.csv") for d in D8]); R = S[S.Recal == 0]
    for c in ("ROC_AUC", "PR_AUC", "LogLoss", "ECE"): print(f"\n== mean {c}, eight settings\n{R.groupby(['Method', 'Dataset'])[c].mean().unstack().loc[MET, D8].round(3).to_string()}")
    D7 = [d for d in D8 if d != "BankAdditional"]
    for c in ("ROC_AUC", "PR_AUC", "LogLoss"):
        M = R.groupby(["Method", "Dataset"])[c].mean().unstack().loc[MET, D7]; G = M.max()-M if c != "LogLoss" else M-M.min()
        print(f"\n== shortfall {c} over the seven settings without call duration (mean, worst)\n", pd.DataFrame(dict(mean=G.mean(axis=1), worst=G.max(axis=1))).round(4).to_string())
    print("\n== paired differences on the added datasets: mean, 95% interval, p, share of splits where first is larger")
    for c in ("ROC_AUC", "PR_AUC", "LogLoss"):
        P = R.pivot(index=["Dataset", "Seed"], columns="Method", values=c)
        for a, b in (("Adaptive-AUC","Uniform"),("Adaptive-LL","Uniform"),("Adaptive-LL","XGB"),("Adaptive-LL","Stacking"),("Adaptive-LL","Select-best")):
            for d in NEW:
                if d not in D8: continue
                z = (P[a]-P[b]).loc[d]; m, l, h, p = nb_test(z); print(f"{c:8s} {a} - {b:11s} {d:15s} {m:+.4f} ({l:+.4f}, {h:+.4f}) p={p:.4f} {np.mean(z>0):.0%}")
    Z = S[S.Method == "Adaptive-LL"].pivot(index=["Dataset", "Seed"], columns="Recal", values=["ECE", "LogLoss"])
    print("\n== recalibration of the log-loss ensemble")
    for d in D8: print(d, "ECE", Z["ECE"].loc[d].mean().round(4).tolist(), "log loss change %+.4f p=%.4f" % (nb_test(Z["LogLoss"][1].loc[d]-Z["LogLoss"][0].loc[d])[0::3]))
    W = pd.concat([pd.read_csv(O/f"weights_{d}.csv") for d in D8]); print("\n== mean weights\n", W.groupby(["Scheme", "Dataset"])[["LR","SVM","RF","ET","XGB"]].mean().round(3).to_string())
    I = pd.concat([pd.read_csv(O/f"info_{d}.csv") for d in D8]); print("\n== learner chosen on validation data\n", I.groupby("Dataset").Selected.value_counts().to_string())
    F = pd.concat([pd.read_csv(O/f"fair_{d}.csv").assign(Dataset=d) for d in ["Adult"] + NEW if (O/f"fair_{d}.csv").exists()]); F["gap"] = 100*(F.TPR_Male-F.TPR_Female)
    g = F.groupby(["Dataset", "Policy"])[["Acc", "Sel_Female", "Sel_Male", "TPR_Female", "TPR_Male", "FPR_Female", "FPR_Male", "gap"]].mean(); g["gap_sd"] = F.groupby(["Dataset", "Policy"]).gap.std()
    print("\n== threshold policies (gap = TPR men - TPR women, points)\n", g.round(4).to_string())
    for d in F.Dataset.unique():
        P = F[F.Dataset == d].pivot(index="Seed", columns="Policy", values=["Acc", "gap"])
        for pol in ("equal-opportunity", "parity"): print(d, pol, "accuracy change %+.4f p=%.4f" % nb_test(P["Acc"][pol]-P["Acc"]["single"])[0::3], "|gap| change %+.2f p=%.4f" % nb_test(P["gap"][pol].abs()-P["gap"]["single"].abs())[0::3])

if __name__ == "__main__":
    main()
    if (O/"robustness.csv").exists(): extra()
    extended()
