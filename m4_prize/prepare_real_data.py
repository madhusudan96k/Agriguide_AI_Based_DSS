"""
Turn a typical Indian district-level crop production file into crop_yield.csv.

Expected input columns (names are case-insensitive; common in data.gov.in / Kaggle exports):
  State_Name, District_Name, Crop_Year, Season, Crop, Area (hectare), Production (tonnes)

Usage:  python prepare_real_data.py raw_crop_production.csv

What it does: renames columns, computes yield = production / area, converts
tonnes/ha -> quintal/ha (x10), builds previous_year_yield_q_ha, drops bad rows.
What it CANNOT do: weather and soil are NOT in that file. Join rainfall/temperature/humidity
(IMD) and soil data (Soil Health Card / ICAR / NBSS&LUP) on district + year yourself, using the
column names in README.md. Without them the model only learns crop/region/history patterns.
"""
import sys

import pandas as pd

raw = pd.read_csv(sys.argv[1])
raw.columns = [c.strip().lower() for c in raw.columns]
ren = {"state_name": "region", "crop_year": "year", "area": "area_ha", "production": "production_t"}
df = raw.rename(columns=ren)
for c in ["crop", "season"]:
    if c in df:
        df[c] = df[c].astype(str).str.strip()

df = df[(df["area_ha"] > 0) & (df["production_t"] >= 0)].dropna(subset=["area_ha", "production_t"])
df["yield_q_per_ha"] = df["production_t"] / df["area_ha"] * 10      # t/ha -> q/ha
df["production_q"] = df["production_t"] * 10                         # kept so the leakage check can drop it
keys = [c for c in ["district_name", "region", "crop", "season"] if c in df]
df = df.sort_values(keys + ["year"])
df["previous_year_yield_q_ha"] = df.groupby(keys)["yield_q_per_ha"].shift(1)
# only keep the lag if it really is the previous calendar year
df["_gap"] = df.groupby(keys)["year"].diff()
df.loc[df["_gap"] != 1, "previous_year_yield_q_ha"] = float("nan")
df = df.drop(columns=["_gap", "production_t"])
df["data_source"] = "REAL - " + sys.argv[1]
df.to_csv("crop_yield.csv", index=False)
print(f"crop_yield.csv written: {df.shape}. Now merge weather/soil columns, then run train_model.py")
