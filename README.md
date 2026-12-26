# ISIS 2026 – Kratkoročna prognoza potrošnje električne energije

Aplikacija za satnu prognozu potrošnje (1–7 dana, max 168 h) pomoću neuronske mreže (MLP, PyTorch),
u višeslojnoj arhitekturi: **baza (SQLite) → pristup bazi → servisni sloj → korisnički interfejs (web)**.

## Pokretanje
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt          # torch CPU: --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python run.py
```
Zatim u pregledaču otvoriti **http://127.0.0.1:5000**.

## Korišćenje
1. **Uvoz podataka** – izabrati CSV datoteke ili ceo folder (`Load Data`, `Weather Data`). Tip se prepoznaje
   automatski; podaci se čiste, svode na satni nivo i upisuju u bazu.
2. **Trening modela** – izabrati datumski opseg i hiperparametre → *Trening*. Model se čuva u `models/`.
3. **Prognoza** – početni datum + broj dana (≤ 7) → *Pokreni prognozu*. Rezultat se upisuje u bazu i u
   `exports/*.csv` (kolone *Datum i vreme*, *Prognozirano opterećenje*).
4. **Prikaz prognoza** – tabela + grafik za datumski opseg, eksport u CSV (poslednja prognoza je relevantna).
5. **Obrazac za predaju** – nakon uvoza `weather_test.csv`, izabrati `forecast_template.csv` → popunjen obrazac.

## Struktura
| Sloj | Folder |
|---|---|
| Baza podataka | `database/schema.sql`, `data/isis.db` |
| Pristup bazi | `data_access/` |
| Servisni sloj (čišćenje, obeležja, trening, prognoza) | `services/` |
| Korisnički interfejs | `presentation/` |
| Istraživanje (EDA, eksperimenti) | `analiza/` |
| Izveštaj | `izvestaj/` |
