"""Command-line demo of the full chain: inputs -> yield -> production -> market ranking."""
import joblib
import pandas as pd
from pathlib import Path

from netreturn import compute_net_returns, scenario_check, summarise
from yield_utils import predict_yield

HERE = Path(__file__).parent
bundle = joblib.load(HERE / "yield_model.pkl")
if bundle["is_synthetic"]:
    print("NOTE: model trained on SYNTHETIC data; mandi prices are DEMO values.\n")

crop = "Wheat"
inputs = dict(bundle["defaults"][crop])
inputs.update(crop=crop, season="Rabi", soil_type="Loamy", region="Region_A",
              irrigation_available=1, fertilizer_kg_ha=120, rainfall_mm=450)
area_ha = 4.0

res = predict_yield(bundle, inputs, area_ha)
print(f"Predicted yield : {res['yield_q_per_ha']:.1f} quintal/ha")
print(f"Production ({area_ha} ha): {res['production_q']:.1f} quintal")
if "yield_low" in res:
    print(f"Likely range    : {res['production_low']:.0f} - {res['production_high']:.0f} quintal "
          f"(validated on test, coverage {bundle['interval_coverage_test']:.0%})")

mk = pd.read_csv(HERE / "mandi_prices_demo.csv")
mk = mk[mk["crop"] == crop]
ranked = compute_net_returns(mk, res["production_q"])
cols = ["rank", "market", "price_per_quintal", "distance_km", "gross_revenue",
        "transport_cost", "other_costs", "net_return"]
print("\n" + ranked[cols].round(0).to_string(index=False))
print("\n" + summarise(ranked))
if "yield_low" in res:
    print("\n" + scenario_check(mk, res["production_low"], res["production_q"],
                                res["production_high"]).to_string(index=False))
