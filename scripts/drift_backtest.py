"""Historical drift backtest (lecture: "when in doubt, look at historical data drift").

Measures the detector alert rate on NVDA history and its detection delay on
injected shifts. Run: .venv/bin/python scripts/drift_backtest.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from nvda.data import load_dev_csv
from nvda.features import build_features
from nvda.drift import check_drift, DRIFT_FEATURES, CURRENT_WINDOW
bars = load_dev_csv("data/nvda.csv"); f = build_features(bars)
res=[]
for end in range(600, len(f), 5):          # every 5 sessions over 2015-2018
    hist = f.iloc[:end+1]
    ref = hist[DRIFT_FEATURES].dropna().iloc[:-CURRENT_WINDOW].tail(750)
    r = check_drift(ref, hist.tail(CURRENT_WINDOW))
    res.append((hist.date.iloc[-1], r.data_drift, r.statistic, r.domain_auc, r.reasons))
df=pd.DataFrame(res,columns=["date","alert","psi_max","auc","reasons"])
print("checks",len(df),"alert rate",round(df.alert.mean(),3))
print(df.psi_max.describe().round(3).to_dict()); print(df.auc.describe().round(3).to_dict())
print(pd.Series([x for r in df.reasons for x in r]).value_counts().to_dict())
print(df[df.alert].head(15).to_string())
# power: inject instructor-style shifts into the last k rows of a calm window
from nvda.features import build_features as bf
calm_end = 1100
def shifted(kind, k):
    b = bars.iloc[:calm_end+1].copy()
    idx = b.index[-k:]
    if kind=="vol2x":
        c = b.close.to_numpy().copy(); r = np.diff(np.log(c))
        r[-k:] *= 2.5; c = c[0]*np.exp(np.r_[0,np.cumsum(r)])
        scale = c/b.close.to_numpy(); 
        for col in ["open","high","low","close"]: b[col]=b[col]*scale
        b.loc[idx,"high"] = b.loc[idx,["open","close"]].max(axis=1)*(1+2.5*(b.loc[idx,"high"]/b.loc[idx,["open","close"]].max(axis=1)-1))
    if kind=="volume3x": b.loc[idx,"volume"] = b.loc[idx,"volume"]*3
    if kind=="trend_down":
        c=b.close.to_numpy().copy(); r=np.diff(np.log(c)); r[-k:] -= 0.02; c=c[0]*np.exp(np.r_[0,np.cumsum(r)])
        scale=c/b.close.to_numpy()
        for col in ["open","high","low","close"]: b[col]=b[col]*scale
    f2=bf(b); ref=f2[DRIFT_FEATURES].dropna().iloc[:-CURRENT_WINDOW-k].tail(750)
    return check_drift(ref, f2.tail(CURRENT_WINDOW))
for kind in ["vol2x","volume3x","trend_down"]:
    print(kind, [(k, shifted(kind,k).data_drift) for k in (5,10,15,20)])
