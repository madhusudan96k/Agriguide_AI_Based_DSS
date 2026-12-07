"""
Creates SYNTHETIC files so you can test the whole pipeline.

  crop_yield.csv        -> synthetic field-level yield records   (NOT real data)
  mandi_prices_demo.csv -> demo market prices                    (NOT real prices)

Every row carries a data_source column saying so. Replace both files with real data
before reporting any result as a real-world result (see README.md).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

CROPS = {  # base yield q/ha, season, optimum seasonal rainfall mm
    "Rice": (38, "Kharif", 1200), "Wheat": (40, "Rabi", 450),
    "Maize": (42, "Kharif", 700), "Cotton": (16, "Kharif", 750),
    "Soybean": (13, "Kharif", 800), "Groundnut": (15, "Kharif", 650),
}
SOIL = {"Alluvial": 1.05, "Black": 1.0, "Red": 0.90, "Sandy": 0.80, "Loamy": 1.08}
REGIONS = [f"Region_{c}" for c in "ABCDEFGH"]
region_effect = dict(zip(REGIONS, rng.normal(1, 0.06, len(REGIONS))))
YEARS = range(2010, 2023)
UNITS_PER_REGION = 3

rows = []
for region in REGIONS:
    for u in range(UNITS_PER_REGION):
        unit_id = f"{region}_U{u+1}"
        soil = rng.choice(list(SOIL))
        ph0, oc0, n0 = rng.uniform(5.8, 8.2), rng.uniform(0.3, 1.1), rng.uniform(160, 380)
        for crop, (base, season, opt_rain) in CROPS.items():
            prev = np.nan
            for year in YEARS:
                rain = opt_rain * rng.lognormal(0, 0.28)
                temp = rng.normal(28 if season == "Kharif" else 20, 2.0)
                hum = float(np.clip(rng.normal(68, 10), 30, 95))
                ph = float(np.clip(ph0 + rng.normal(0, 0.1), 4.5, 9))
                oc = float(np.clip(oc0 + rng.normal(0, 0.05), 0.1, 2))
                nit = float(np.clip(n0 + rng.normal(0, 10), 80, 500))
                irr = int(rng.random() < 0.55)
                fert = float(np.clip(rng.normal(100, 40), 0, 250))
                area = float(np.clip(rng.lognormal(np.log(2.0), 0.6), 0.2, 20))

                f_rain = 0.65 + 0.35 * np.exp(-0.5 * ((rain - opt_rain) / (0.4 * opt_rain)) ** 2)
                f_temp = 1 - 0.015 * max(0, abs(temp - (28 if season == "Kharif" else 20)) - 1)
                f_soil = SOIL[soil] * (1 - 0.04 * abs(ph - 6.8)) * (1 + 0.1 * (oc - 0.6))
                f_irr = 1.12 if irr else 1.0
                f_fert = 1 + 0.25 * (1 - np.exp(-fert / 80))
                shock = rng.lognormal(0, 0.05)
                y = base * f_rain * f_temp * f_soil * f_irr * f_fert * region_effect[region] * shock
                y *= rng.lognormal(0, 0.07)
                rows.append(dict(
                    unit_id=unit_id, year=year, region=region, crop=crop, season=season,
                    soil_type=soil, soil_ph=round(ph, 2), soil_organic_carbon_pct=round(oc, 2),
                    soil_nitrogen_kg_ha=round(nit, 1), rainfall_mm=round(rain, 1),
                    temp_c=round(temp, 1), humidity_pct=round(hum, 1),
                    irrigation_available=irr, fertilizer_kg_ha=round(fert, 1),
                    area_ha=round(area, 2), previous_year_yield_q_ha=prev,
                    yield_q_per_ha=round(y, 2),
                ))
                prev = round(y, 2)

df = pd.DataFrame(rows)
# Derived from the target -> deliberately included so the leakage check can catch it
df["production_q"] = (df["yield_q_per_ha"] * df["area_ha"]).round(2)
# Realistic mess so the data-quality checks have something to do
df.loc[df.sample(frac=0.01, random_state=1).index, "humidity_pct"] = np.nan
df.loc[df.sample(frac=0.005, random_state=2).index, "soil_ph"] = np.nan
df["data_source"] = "SYNTHETIC - generated for pipeline testing, NOT real data"
df.to_csv("crop_yield.csv", index=False)
print(f"crop_yield.csv written: {df.shape}")

# ---- demo markets (generic names on purpose; prices are made up) ----
base_price = {"Rice": 2200, "Wheat": 2300, "Maize": 2000, "Cotton": 6500,
              "Soybean": 4500, "Groundnut": 5800}
dist = [12, 35, 60, 95, 140]
m = []
for crop, p in base_price.items():
    for i, d in enumerate(dist):
        m.append(dict(crop=crop, market=f"Demo Mandi {i+1}", distance_km=d,
                      price_per_quintal=round(p * rng.normal(1.0, 0.04), 0),
                      market_fee_pct=1.0, handling_cost_per_q=10.0,
                      data_source="DEMO - not real mandi prices"))
pd.DataFrame(m).to_csv("mandi_prices_demo.csv", index=False)
print("mandi_prices_demo.csv written")
