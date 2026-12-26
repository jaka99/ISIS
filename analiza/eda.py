"""Faza 1 - istrazivacka analiza sirovih podataka (EDA)."""
import glob, os, sys
import pandas as pd, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]

files = sorted(glob.glob(os.path.join(ROOT, "Load Data", "*", "*.csv")))
print("Broj load fajlova:", len(files))
hdrs, frames = {}, []
for f in files:
    d = pd.read_csv(f, dtype=str)
    hdrs.setdefault(tuple(d.columns), []).append(os.path.basename(f))
    d["src"] = os.path.basename(f)
    frames.append(d)
print("Razliciti headeri:", {k: len(v) for k, v in hdrs.items()})
load = pd.concat(frames, ignore_index=True)
print("Ukupno redova:", len(load))
rows_per_file = load.groupby("src").size()
print("Redova po fajlu - opis:\n", rows_per_file.describe())
print("Fajlovi sa neobicnim brojem redova:\n", rows_per_file[(rows_per_file != 288)].head(40))

ts = pd.to_datetime(load["Time Stamp"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
print("Neparsabilni timestampovi:", ts.isna().sum(), load.loc[ts.isna(), "Time Stamp"].head(10).tolist())
val = pd.to_numeric(load["Load"], errors="coerce")
print("Ne-numericke/prazne Load vrijednosti:", val.isna().sum(), load.loc[val.isna(), "Load"].value_counts(dropna=False).head(10).to_dict())
load["ts"], load["val"] = ts, val
print("Duplikati timestampova:", load["ts"].duplicated().sum())
print("Opis Load:\n", load["val"].describe())
print("Vrijednosti <=0:", (load["val"] <= 0).sum())
print("Najmanjih 10:", load["val"].nsmallest(10).tolist())
print("Najvecih 10:", load["val"].nlargest(10).tolist())
# minute koje nisu na 5 min
m = load["ts"].dt.minute
print("Timestampovi koji nisu na 5-min mrezi:", ((m % 5 != 0) | (load["ts"].dt.second != 0)).sum())
print(load.loc[(m % 5 != 0) | (load["ts"].dt.second != 0), "Time Stamp"].head(10).tolist())
# fajl datum vs timestamp datum
fdate = pd.to_datetime(load["src"].str[:8], format="%Y%m%d")
print("Redovi ciji datum ne odgovara fajlu:", (load["ts"].dt.normalize() != fdate).sum())
# nedostajuci dani
days = pd.date_range(load["ts"].min().normalize(), load["ts"].max().normalize())
present = set(fdate.dt.normalize().unique())
missing_days = [d.date() for d in days if d not in present]
print("Nedostajuci dani (fajlovi):", len(missing_days), missing_days[:50])
# satni agregat i rupe
h = load.dropna(subset=["ts", "val"]).set_index("ts")["val"].sort_index()
h = h[~h.index.duplicated()]
hourly_cnt = h.resample("h").count()
print("Sati bez ijednog mjerenja:", (hourly_cnt == 0).sum())
print("Sati sa <12 mjerenja:", ((hourly_cnt > 0) & (hourly_cnt < 12)).sum())
hm = h.resample("h").mean()
# skokovi
diff = hm.diff().abs()
print("Najveci satni skokovi:\n", diff.nlargest(10))
# konstantne serije (zaglavljeni senzor)
run = (h.diff() == 0).astype(int)
grp = (run != run.shift()).cumsum()
lens = run.groupby(grp).sum()
print("Najduzi nizovi identicnih uzastopnih 5-min vrijednosti:", lens.nlargest(5).tolist())

print("\n================ WEATHER ================")
w = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "Weather Data", "*.csv")))], ignore_index=True)
print(w.shape); print(w.dtypes)
print("Nedostajuce po koloni (%):\n", (w.isna().mean() * 100).round(2))
wt = pd.to_datetime(w["datetime"], errors="coerce")
print("Neparsabilni:", wt.isna().sum())
print("Duplikati:", wt.duplicated().sum(), wt[wt.duplicated(keep=False)].head(10).tolist())
full = pd.date_range(wt.min(), wt.max(), freq="h")
miss = full.difference(wt)
print("Nedostajuci sati:", len(miss), list(miss[:30]))
print("Nisu na punom satu:", ((wt.dt.minute != 0) | (wt.dt.second != 0)).sum())
print(w.describe().T)
print("conditions:", w["conditions"].value_counts().head(15).to_dict())
print("preciptype:", w["preciptype"].value_counts().to_dict())
print("Raspon load:", h.index.min(), h.index.max(), " Raspon weather:", wt.min(), wt.max())
