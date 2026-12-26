"""Globalna konfiguracija aplikacije (putanje, konstante)."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "isis.db")
SCHEMA_PATH = os.path.join(BASE_DIR, "database", "schema.sql")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")

MAX_FORECAST_DAYS = 7          # najvise 7 dana = 168 sati
HOLIDAY_COUNTRY = "US"         # podaci su iz SAD (New York - vremenska zona sa DST)
HOLIDAY_SUBDIV = "NY"

for d in (os.path.dirname(DB_PATH), MODELS_DIR, EXPORTS_DIR):
    os.makedirs(d, exist_ok=True)
