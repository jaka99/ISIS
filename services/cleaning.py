"""Servisni sloj - ciscenje i priprema sirovih podataka.

Sve funkcije vracaju (ociscen_DataFrame, izvjestaj_dict) kako bi se
pronadjeni problemi mogli evidentirati u bazi i prikazati korisniku.
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- PARAMETRI
LOAD_MIN_VALID = 500.0        # MW - ispod ovoga fizicki nemoguce za ovaj sistem (0, 1, -5, -150 su greske)
LOAD_SPIKE_REL = 0.15         # odstupanje >15% od lokalne medijane (1h prozor) = siljak
STUCK_RUN = 6                 # >=6 identicnih uzastopnih 5-min vrijednosti (30 min) = "zaglavljen" senzor
MIN_SAMPLES_PER_HOUR = 6      # sat je validan ako ima bar pola 5-min mjerenja
MAX_INTERP_HOURS = 3          # kratke rupe se interpoliraju, duze ostaju prazne

WEATHER_LIMITS = {            # fizicki opsezi (New York); van opsega = greska senzora/sentinel vrijednost
    "temp": (-35, 45), "feelslike": (-45, 55), "dew": (-40, 35), "humidity": (0, 100),
    "precip": (0, 120), "snow": (0, 100), "snowdepth": (0, 200), "windspeed": (0, 150),
    "winddir": (0, 360), "sealevelpressure": (940, 1070), "cloudcover": (0, 100),
    "visibility": (0, 50), "uvindex": (0, 12),
}
WEATHER_KEEP = list(WEATHER_LIMITS) + ["conditions"]
WEATHER_TEMP_JUMP = 8.0       # |temp - medijana(5h)| > 8 C => nerealan skok
WEATHER_INTERP_HOURS = 6


# ================================================================ LOAD
def parse_load_frames(frames):
    """frames: lista DataFrame-ova sa kolonama 'Time Stamp','Load' (string)."""
    raw = pd.concat(frames, ignore_index=True)
    rep = {"rows_raw": int(len(raw))}
    cols = {c.strip().lower(): c for c in raw.columns}
    ts_col = cols.get("time stamp") or cols.get("timestamp") or cols.get("datetime")
    v_col = cols.get("load")
    if ts_col is None or v_col is None:
        raise ValueError(f"Očekivane kolone 'Time Stamp' i 'Load', dobijeno: {list(raw.columns)}")
    ts = pd.to_datetime(raw[ts_col].astype(str).str.strip(), format="%m/%d/%Y %H:%M:%S", errors="coerce")
    miss = ts.isna()
    if miss.any():  # rezervni pokusaj za drugacije formate
        ts[miss] = pd.to_datetime(raw.loc[miss, ts_col], errors="coerce")
    v = pd.to_numeric(raw[v_col], errors="coerce")
    rep["bad_timestamp"] = int(ts.isna().sum())
    rep["missing_or_non_numeric_value"] = int(v.isna().sum())
    df = pd.DataFrame({"ts": ts, "v": v}).dropna()
    rep["off_grid_timestamps"] = int(((df.ts.dt.minute % 5 != 0) | (df.ts.dt.second != 0)).sum())
    return df, rep


def clean_load(df, rep):
    """5-min -> ocisceno satno opterecenje."""
    # 1) Duplikati
    n0 = len(df)
    df = df.drop_duplicates(subset=["ts", "v"])
    rep["exact_duplicates_removed"] = n0 - len(df)
    # Isti timestamp sa razlicitim vrijednostima: u DST jesen (01:00-01:59 dva puta) to su
    # dva razlicita stvarna sata -> uprosjecavanjem dobijamo jedan sat 01:00 (kao u meteo podacima).
    rep["same_ts_diff_value"] = int(df.ts.duplicated().sum())
    df = df.groupby("ts", as_index=True)["v"].mean().sort_index()

    # 2) Fizicki nemoguce vrijednosti
    bad = df < LOAD_MIN_VALID
    rep["impossible_values_removed"] = int(bad.sum())
    df = df[~bad]

    # 3) Siljci - poredjenje sa lokalnom medijanom (centrirani 1h prozor, vremenski)
    med = df.rolling("65min", center=True, min_periods=3).median()
    rel = (df - med).abs() / med
    spikes = rel > LOAD_SPIKE_REL
    rep["spikes_removed"] = int(spikes.sum())
    rep["spike_examples"] = [f"{t} {v:.1f} (medijana {m:.1f})" for t, v, m in
                             zip(df[spikes].index[:10], df[spikes].values[:10], med[spikes].values[:10])]
    df = df[~spikes]

    # 4) "Zaglavljen" senzor - niz identicnih vrijednosti
    same = df.diff().eq(0)
    grp = (~same).cumsum()
    run_len = same.groupby(grp).transform("sum") + 1
    stuck = run_len >= STUCK_RUN
    rep["stuck_values_removed"] = int(stuck.sum())
    df = df[~stuck]

    # 5) Agregacija na satni nivo (pocetak sata)
    hourly = df.resample("h").agg(["mean", "count"])
    hourly.columns = ["load", "n_samples"]
    weak = hourly.n_samples < MIN_SAMPLES_PER_HOUR
    rep["hours_insufficient_samples"] = int((weak & (hourly.n_samples > 0)).sum())
    rep["hours_without_data"] = int((hourly.n_samples == 0).sum())
    hourly.loc[weak, "load"] = np.nan

    # 6) Kratke rupe -> interpolacija; duge ostaju prazne (ne izmisljamo podatke)
    was_nan = hourly.load.isna()
    gap_id = (~was_nan).cumsum()
    gap_len = was_nan.groupby(gap_id).transform("sum")
    interp = hourly.load.interpolate(method="time", limit_area="inside")
    fill = was_nan & (gap_len <= MAX_INTERP_HOURS)
    hourly.loc[fill, "load"] = interp[fill]
    hourly["imputed"] = fill.astype(int)
    rep["hours_interpolated"] = int(fill.sum())
    long_gaps = hourly.load.isna()
    rep["hours_left_missing"] = int(long_gaps.sum())
    if long_gaps.any():
        g = (~long_gaps).cumsum()[long_gaps]
        spans = long_gaps[long_gaps].groupby(g).apply(lambda s: (s.index[0], s.index[-1], len(s)))
        rep["long_gaps"] = [f"{a} .. {b} ({n} h)" for a, b, n in spans.tolist()]
    hourly = hourly.dropna(subset=["load"])
    rep["rows_hourly"] = int(len(hourly))
    rep["range"] = [str(hourly.index.min()), str(hourly.index.max())]
    return hourly, rep


# ================================================================ WEATHER
def clean_weather(raw: pd.DataFrame):
    rep = {"rows_raw": int(len(raw))}
    raw = raw.copy()
    raw.columns = [c.strip() for c in raw.columns]
    tcol = "datetime" if "datetime" in raw.columns else raw.columns[0]
    raw["ts"] = pd.to_datetime(raw[tcol], errors="coerce")
    rep["bad_timestamp"] = int(raw.ts.isna().sum())
    raw = raw.dropna(subset=["ts"])
    raw["ts"] = raw.ts.dt.floor("h")

    empty = [c for c in raw.columns if raw[c].isna().all()]
    rep["empty_columns_dropped"] = empty
    sparse = [c for c in raw.columns if c not in empty and raw[c].isna().mean() > 0.4]
    rep["sparse_columns_dropped"] = sparse   # windgust, solarradiation, solarenergy...

    keep = [c for c in WEATHER_KEEP if c in raw.columns]
    df = raw[["ts"] + keep].copy()
    num = [c for c in keep if c != "conditions"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Sentinel / nerealne vrijednosti -> NaN
    out = {}
    for c in num:
        lo, hi = WEATHER_LIMITS[c]
        m = (df[c] < lo) | (df[c] > hi)
        if m.any():
            out[c] = {"count": int(m.sum()), "values": sorted(map(float, df.loc[m, c].unique()))[:10]}
        df.loc[m, c] = np.nan
    rep["out_of_range_set_to_nan"] = out

    # Duplikati (identicni) + DST jesen (dva razlicita reda za 01:00) -> prosjek
    n0 = len(df)
    df = df.drop_duplicates()
    rep["exact_duplicates_removed"] = n0 - len(df)
    rep["same_ts_diff_values_averaged"] = int(df.ts.duplicated().sum())
    agg = {c: "mean" for c in num}
    if "conditions" in df.columns:
        agg["conditions"] = "first"
    df = df.groupby("ts").agg(agg).sort_index()

    # Nerealni skokovi temperature (npr. 65 C ili -60 koji su upali u opseg sezone)
    if "temp" in df.columns:
        med = df.temp.rolling(5, center=True, min_periods=3).median()
        jump = (df.temp - med).abs() > WEATHER_TEMP_JUMP
        rep["temp_jumps_set_to_nan"] = int(jump.sum())
        df.loc[jump, "temp"] = np.nan

    # Nedostajuci sati (ukljucujuci DST proljece 02:00) -> reindeksiranje
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    rep["missing_hours_added"] = int(len(full.difference(df.index)))
    df = df.reindex(full)
    missing_before = df[num].isna().any(axis=1)
    rep["missing_values_per_column"] = {c: int(df[c].isna().sum()) for c in num}

    # Popunjavanje: interpolacija do 6h, pa sezonski (isti sat dan ranije/kasnije), pa ffill/bfill
    df[num] = df[num].interpolate(method="time", limit=WEATHER_INTERP_HOURS, limit_area="inside")
    for c in num:
        s = df[c]
        if s.isna().any():
            seasonal = pd.concat([s.shift(24), s.shift(-24)], axis=1).mean(axis=1)
            df[c] = s.fillna(seasonal)
    df[num] = df[num].ffill().bfill()
    if "conditions" in df.columns:
        df["conditions"] = df["conditions"].ffill().bfill()
    df["imputed"] = missing_before.astype(int)
    rep["rows_imputed"] = int(missing_before.sum())
    rep["rows_hourly"] = int(len(df))
    rep["range"] = [str(df.index.min()), str(df.index.max())]
    return df, rep
