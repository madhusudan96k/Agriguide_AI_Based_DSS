"""Shared settings and helper functions for the yield model (AgriGuide Module 4)."""
import numpy as np
import pandas as pd

TARGET = "yield_q_per_ha"          # unit: quintal per hectare (1 quintal = 100 kg)
YEAR_COL = "year"                  # used ONLY for the time-based train/test split

# Candidate features. Columns missing from your CSV are skipped automatically.
# NOTE: area is deliberately NOT a feature: yield is already "per hectare".
# Area is used afterwards: production = yield x area.
NUMERIC = [
    "rainfall_mm", "temp_c", "humidity_pct",
    "soil_ph", "soil_organic_carbon_pct", "soil_nitrogen_kg_ha",
    "irrigation_available",        # 1 = irrigated, 0 = rainfed
    "fertilizer_kg_ha",
    "previous_year_yield_q_ha",    # historical yield, when available
]
CATEGORICAL = ["crop", "season", "soil_type", "region"]

# Columns computed FROM the target. They must never be used as inputs (target leakage).
LEAKY_COLUMNS = ["production_q", "production_t", "production", "total_production_q"]


def available_features(df):
    num = [c for c in NUMERIC if c in df.columns]
    cat = [c for c in CATEGORICAL if c in df.columns]
    return num, cat


def predict_yield(bundle, inputs, area_ha):
    """Predict yield (q/ha), production (q) and an interval (if one was validated)."""
    cols = bundle["numeric"] + bundle["categorical"]
    row = pd.DataFrame([{c: inputs.get(c, np.nan) for c in cols}])
    pred = max(float(bundle["pipeline"].predict(row)[0]), 0.0)
    out = {"yield_q_per_ha": pred, "production_q": pred * area_ha}
    rel = bundle.get("interval_rel_halfwidth")
    if rel is not None:
        out["yield_low"] = max(pred * (1 - rel), 0.0)
        out["yield_high"] = pred * (1 + rel)
        out["production_low"] = out["yield_low"] * area_ha
        out["production_high"] = out["yield_high"] * area_ha
    return out
