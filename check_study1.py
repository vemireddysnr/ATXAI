"""Rerun Study 1 offline for Adult and GermanCredit: python check_study1.py GermanCredit Adult (needs scikit-learn 1.6.1)."""
from pathlib import Path
import sys, types, numpy as np, pandas as pd, json, time
m=types.ModuleType('ucimlrepo'); m.fetch_ucirepo=None; sys.modules['ucimlrepo']=m
sys.path.insert(0,str(Path(__file__).resolve().parent))
DATA=Path(__file__).resolve().parent.parent/'study2_3_code'/'data'
import atxai_q1_q3_reproducibility as A
from sklearn.base import clone
from sklearn.pipeline import Pipeline
C=["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","y"]
def get(n):
    if n=='Adult':
        d=pd.read_csv(DATA/'adult.csv',header=None,names=C,skipinitialspace=True).replace('?',np.nan); y=(d.pop('y')=='>50K').astype(int)
    else:
        d=pd.read_csv(DATA/'german.csv',header=None); d.columns=[f'Attribute{i}' for i in range(1,21)]+['y']; y=(d.pop('y')==2).astype(int)
    for c in d.columns:
        if d[c].dtype!=np.int64: d[c]=d[c].astype(object)
    return d,y
for n in sys.argv[1:]:
    X,y=get(n); a=A.split_data(X,y); Xt,Xv,Xs,yt,yv,ys=a; T,V,P={}, {}, {}
    for k,e in A.get_model_definitions().items():
        t=time.time(); p=Pipeline([('preprocessor',A.make_preprocessor(Xt)),('classifier',clone(e))]).fit(Xt,yt); T[k]=p; V[k]=p.predict_proba(Xv)[:,1]; P[k]=p.predict_proba(Xs)[:,1]
        print(n,k,{a:round(b,6) for a,b in A.metric_row(ys,P[k]).items()},round(time.time()-t),flush=True)
    s={k:A.safe_auc(yv,v) for k,v in V.items()}; w={k:v/sum(s.values()) for k,v in s.items()}
    print(n,'WEIGHTS',{k:round(v,4) for k,v in w.items()},'VALAUC',{k:round(v,4) for k,v in s.items()})
    print(n,'ENSEMBLE',{a:round(b,6) for a,b in A.metric_row(ys,sum(w[k]*P[k] for k in w)).items()},flush=True)
    num=Xt.select_dtypes('number').columns; ref={c:Xt[c].median() if c in num else Xt[c].mode()[0] for c in X}
    f={'ens':lambda Z:sum(w[k]*T[k].predict_proba(Z)[:,1] for k in w)}; f.update({k:(lambda Z,k=k:T[k].predict_proba(Z)[:,1]) for k in T})
    x=Xs.iloc[[0]]
    for k,g in f.items():
        p0=g(x)[0]; d={}
        for c in X:
            z=x.copy(); z[c]=ref[c] if c not in num else float(ref[c]); d[c]=p0-g(z)[0]
        print(n,k,'p=',round(p0,6),[(c,round(v,4)) for c,v in sorted(d.items(),key=lambda q:-abs(q[1]))[:6]],flush=True)
