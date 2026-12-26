"""Servisni sloj - uvoz CSV datoteka u bazu (load i meteo)."""
import io
import pandas as pd
from data_access.repositories import LoadRepository, WeatherRepository, ImportLogRepository
from . import cleaning


def _read(f):
    """f moze biti putanja, bytes ili file-like objekat."""
    if isinstance(f, (bytes, bytearray)):
        f = io.BytesIO(f)
    return pd.read_csv(f, dtype=str)


def detect_kind(df: pd.DataFrame):
    cols = {c.strip().lower() for c in df.columns}
    if "load" in cols and ("time stamp" in cols or "timestamp" in cols):
        return "load"
    if "temp" in cols and "datetime" in cols:
        return "weather"
    return None


def import_files(files):
    """files: lista (ime, sadrzaj). Automatski prepoznaje tip datoteke po kolonama."""
    load_frames, weather_frames, skipped = [], [], []
    for name, content in files:
        if not name.lower().endswith(".csv"):
            continue
        try:
            df = _read(content)
        except Exception as e:  # osteceni fajl
            skipped.append(f"{name}: {e}")
            continue
        kind = detect_kind(df)
        if kind == "load":
            load_frames.append(df)
        elif kind == "weather":
            weather_frames.append(df)
        else:
            skipped.append(f"{name}: nepoznat format kolona {list(df.columns)[:5]}")
    result = {"skipped": skipped}
    if load_frames:
        result["load"] = import_load(load_frames)
    if weather_frames:
        result["weather"] = import_weather(weather_frames)
    if not load_frames and not weather_frames:
        raise ValueError("Nijedna datoteka nije prepoznata kao podaci o potrošnji ili meteo podaci.")
    return result


def import_load(frames):
    raw, rep = cleaning.parse_load_frames(frames)
    hourly, rep = cleaning.clean_load(raw, rep)
    LoadRepository.upsert(hourly)
    ImportLogRepository.add("load", len(frames), rep["rows_raw"], rep["rows_hourly"], rep)
    rep["n_files"] = len(frames)
    return rep


def import_weather(frames):
    raw = pd.concat(frames, ignore_index=True)
    hourly, rep = cleaning.clean_weather(raw)
    WeatherRepository.upsert(hourly)
    ImportLogRepository.add("weather", len(frames), rep["rows_raw"], rep["rows_hourly"], rep)
    rep["n_files"] = len(frames)
    return rep
