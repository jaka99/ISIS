"""Faza 1 - dublja analiza anomalija."""
import glob, os, sys
import pandas as pd, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
fr=[]
for f in sorted(glob.glob(os.path.join(ROOT,"Load Data","*","*.csv"))):
    d=pd.read_csv(f,dtype=str); d["src"]=os.path.basename(f); fr.append(d)
L=pd.concat(fr,ignore_index=True)
L["ts"]=pd.to_datetime(L["Time Stamp"],format="%m/%d/%Y %H:%M:%S"); L["v"]=pd.to_numeric(L["Load"],errors="coerce")
print("Duplikati - po datumu:", L[L.ts.duplicated(keep=False)].ts.dt.date.value_counts().head(15).to_dict())
dup=L[L.ts.duplicated(keep=False)].sort_values("ts")
print(dup.head(12)[["Time Stamp","Load","src"]].to_string())
print("Da li duplikati imaju iste vrijednosti:", (dup.groupby("ts").v.nunique()==1).mean())
# raspodjela outliera
for thr in [4000,5000,6000,8000]: print(f">{thr}:",(L.v>thr).sum())
print("Vrijednosti <500:", (L.v<500).sum(), L.loc[L.v<500,"v"].value_counts().head().to_dict())
print(L.loc[L.v<500,"ts"].dt.date.value_counts().head(10).to_dict())
big=L[L.v>4500].sort_values("ts")
print(big[["Time Stamp","Load"]].head(20).to_string())
# kontekst jednog spike-a
i=L.index[L.v==L.v.max()][0]; print(L.loc[i-3:i+3,["Time Stamp","Load"]].to_string())
# po godini / mjesecu
s=L.set_index("ts").v.sort_index(); s=s[~s.index.duplicated()]
print(s.resample("ME").median().round(0).to_string())
# NaN raspodjela
print("NaN po danu:", L.loc[L.v.isna(),"ts"].dt.date.value_counts().head(10).to_dict())
# zaglavljeni niz od 70
run=(s.diff()==0).astype(int); g=(run!=run.shift()).cumsum(); sz=run.groupby(g).transform("sum")
print("Zaglavljeno (>=10):", s[(sz>=10)&(run==1)].index.date[:1], s[(sz>=10)&(run==1)].groupby(s[(sz>=10)&(run==1)].index.date).agg(["count","first"]).to_string())
# mali fajl
print(L[L.src=="20180213_load.csv"][["Time Stamp"]].iloc[[0,-1]].to_string())
# DST provjera
for d in ["2018-03-11","2018-11-04","2020-11-01","2021-03-14"]:
    x=L[L.ts.dt.date==pd.Timestamp(d).date()]; print(d, len(x), x.ts.dt.hour.value_counts().sort_index().to_dict())
W=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT,"Weather Data","*.csv")))],ignore_index=True)
W["t"]=pd.to_datetime(W.datetime)
for c in ["temp","humidity","feelslike","dew","sealevelpressure","windspeed","precip","snowdepth"]:
    q=W[c]; print(c, "min",q.min(),"max",q.max(),"p01",q.quantile(.001),"p999",q.quantile(.999))
print(W.loc[W.temp>50,["datetime","temp","feelslike"]].to_string())
print(W.loc[W.humidity>100,["datetime","humidity"]].to_string())
print(W.loc[W.temp<-30,["datetime","temp"]].to_string())
print(W.loc[W.snowdepth>60,["datetime","snowdepth"]].head().to_string())
dd=W[W.t.duplicated(keep=False)].sort_values("t"); print(dd[["datetime","temp","humidity"]].head(10).to_string())
print("solarradiation NaN po godini:", W.groupby(W.t.dt.year).solarradiation.apply(lambda x:x.isna().mean()).round(2).to_dict())
print("windgust NaN po godini:", W.groupby(W.t.dt.year).windgust.apply(lambda x:x.isna().mean()).round(2).to_dict())
print("temp NaN najduzi niz:", W.temp.isna().astype(int).groupby(W.temp.notna().cumsum()).sum().max())
print("korelacija dnevna temp-load:")
dl=s.resample("D").mean(); dw=W.set_index("t").temp.where(lambda x:x<50).resample("D").mean()
print(pd.concat([dl,dw],axis=1).corr())
