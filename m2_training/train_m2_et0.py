"""Module 2 ML model: estimate daily crop water demand (reference evapotranspiration, ET0)
from only temperature, rain, day of year and latitude, and compare it with the Hargreaves formula.

    python train_m2_et0.py --fetch --start 2019-01-01 --end 2025-12-31 --out outputs/m2     (needs internet)
    python train_m2_et0.py --csv outputs/m2/et0_data.csv --out outputs/m2

Weather and the ET0 target come from Open-Meteo's free archive API. If it returns an error about a
variable name, check the names in the Open-Meteo documentation.
Models are tested on locations they never saw (leave-one-location-out).
"""
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

LOCS = {"Pune": (18.52, 73.86), "Nashik": (19.99, 73.79), "Nagpur": (21.15, 79.09),
        "Kolhapur": (16.70, 74.24), "Chhatrapati Sambhajinagar": (19.88, 75.34)}
API = "https://archive-api.open-meteo.com/v1/archive"
VARS = "temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration"


def fetch(start, end):
    frames = []
    for name, (lat, lon) in LOCS.items():
        r = requests.get(API, params=dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                                          daily=VARS, timezone="auto"), timeout=60)
        r.raise_for_status()
        d = pd.DataFrame(r.json()["daily"]).rename(columns={
            "time": "date", "temperature_2m_max": "tmax", "temperature_2m_min": "tmin",
            "precipitation_sum": "rain", "et0_fao_evapotranspiration": "et0"})
        d["location"], d["lat"] = name, lat
        frames.append(d)
        print("fetched", name, len(d), "days")
    return pd.concat(frames, ignore_index=True)


def ra(lat_deg, doy):
    """Extraterrestrial radiation, MJ/m2/day (FAO-56 eq. 21)."""
    phi, J = np.radians(lat_deg), np.asarray(doy, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * J)
    dl = 0.409 * np.sin(2 * np.pi / 365 * J - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dl), -1, 1))
    return (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dl) + np.cos(phi) * np.cos(dl) * np.sin(ws))


def hargreaves(tmax, tmin, lat, doy):
    """Hargreaves-Samani ET0 in mm/day (FAO-56 eq. 52)."""
    return 0.0023 * ((tmax + tmin) / 2 + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None)) * 0.408 * ra(lat, doy)


def features(df):
    doy = pd.to_datetime(df["date"]).dt.dayofyear.values
    f = pd.DataFrame({"tmax": df["tmax"], "tmin": df["tmin"], "trange": df["tmax"] - df["tmin"], "rain": df["rain"],
                      "sin_doy": np.sin(2 * np.pi * doy / 365), "cos_doy": np.cos(2 * np.pi * doy / 365), "lat": df["lat"]})
    f["hargreaves"] = hargreaves(df["tmax"].values, df["tmin"].values, df["lat"].values, doy)
    return f


def score(y, p):
    return dict(RMSE=float(np.sqrt(mean_squared_error(y, p))), MAE=float(mean_absolute_error(y, p)), R2=float(r2_score(y, p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--out", default="outputs/m2")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.csv:
        df = pd.read_csv(a.csv)
    elif a.fetch:
        df = fetch(a.start, a.end); df.to_csv(out / "et0_data.csv", index=False)
    else:
        raise SystemExit("Use --fetch (downloads data) or --csv FILE")
    df = df.dropna(subset=["tmax", "tmin", "rain", "et0"]).reset_index(drop=True)
    X, y, groups = features(df), df["et0"].values, df["location"].values
    print(f"{len(df)} days, {df['location'].nunique()} locations, mean ET0 {y.mean():.2f} mm/day")

    models = {"Hargreaves formula": None, "Hargreaves, recalibrated": LinearRegression(),
              "Random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=42, n_jobs=-1),
              "Gradient boosting": HistGradientBoostingRegressor(random_state=42)}
    pred = {n: np.zeros(len(df)) for n in models}
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups):
        for n, m in models.items():
            if m is None:
                pred[n][te] = X["hargreaves"].values[te]
            else:
                cols = ["hargreaves"] if n == "Hargreaves, recalibrated" else list(X.columns)
                pred[n][te] = m.fit(X.iloc[tr][cols], y[tr]).predict(X.iloc[te][cols])
    res = pd.DataFrame({n: score(y, p) for n, p in pred.items()}).T
    print("\nTested on locations not used for training:\n", res.round(3).to_string())
    res.to_csv(out / "et0_comparison.csv")

    best = res.drop(index="Hargreaves formula").sort_values("RMSE").index[0]
    cols = ["hargreaves"] if best == "Hargreaves, recalibrated" else list(X.columns)
    final = models[best].fit(X[cols], y)
    joblib.dump({"model": final, "columns": cols, "name": best}, out / "m2_et0.joblib")
    json.dump({"best": best, **res.loc[best].to_dict()}, open(out / "et0_metrics.json", "w"), indent=2)
    print("Best:", best, "-> saved", out / "m2_et0.joblib")


if __name__ == "__main__":
    main()
