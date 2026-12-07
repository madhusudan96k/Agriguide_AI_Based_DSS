"""AgriGuide Module 4 - Streamlit app.   Run:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from netreturn import compute_net_returns, scenario_check, summarise
from yield_utils import predict_yield

HERE = Path(__file__).parent
st.set_page_config(page_title="AgriGuide - Yield & Net Return", layout="wide")
st.title("AgriGuide - Module 4: Yield Prediction and Net-Return Optimisation")

model_path = HERE / "yield_model.pkl"
if not model_path.exists():
    st.error("yield_model.pkl not found. Run:  python train_model.py")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(model_path)


bundle = load_bundle()
if bundle["is_synthetic"]:
    st.warning("The model was trained on SYNTHETIC test data and mandi prices are DEMO values. "
               "Results demonstrate the pipeline only - they are not real predictions.")

# ------------------------------------------------------------ inputs
st.sidebar.header("1. Field details")
cats = bundle["categories"]
crop = st.sidebar.selectbox("Crop", cats["crop"])
inputs = {"crop": crop}
for c in bundle["categorical"]:
    if c != "crop":
        inputs[c] = st.sidebar.selectbox(c.replace("_", " ").title(), cats[c])
area_ha = st.sidebar.number_input("Cultivated area (hectares)", 0.1, 1000.0, 2.0, 0.1)
d = bundle["defaults"].get(crop, {})
for c in bundle["numeric"]:
    default = float(d.get(c, 0.0)) if pd.notna(d.get(c, 0.0)) else 0.0
    if c == "irrigation_available":
        inputs[c] = 1 if st.sidebar.checkbox("Irrigation available", value=bool(default >= 0.5)) else 0
    else:
        label = c.replace("_", " ")
        if c == "previous_year_yield_q_ha":
            label += " (leave as default if unknown)"
        inputs[c] = st.sidebar.number_input(label, value=default)

st.sidebar.header("2. Transport & costs (assumptions - edit)")
truck_cap = st.sidebar.number_input("Truck capacity (quintal)", 10.0, 500.0, 100.0, 10.0)
truck_rate = st.sidebar.number_input("Truck rate (Rs per km)", 5.0, 200.0, 30.0, 1.0)
fee_pct = st.sidebar.number_input("Market fee (% of sale)", 0.0, 10.0, 1.0, 0.1)
handling = st.sidebar.number_input("Handling/loading (Rs per quintal)", 0.0, 200.0, 10.0, 1.0)

# ------------------------------------------------------------ part A
res = predict_yield(bundle, inputs, area_ha)
st.header("A. Yield prediction")
c1, c2, c3 = st.columns(3)
c1.metric("Predicted yield", f"{res['yield_q_per_ha']:.1f} quintal/ha")
c2.metric(f"Estimated production ({area_ha:g} ha)", f"{res['production_q']:.1f} quintal")
if "yield_low" in res:
    c3.metric("Likely range (production)", f"{res['production_low']:.0f} - {res['production_high']:.0f} q")
    st.caption(f"Range = prediction +/- {bundle['interval_rel_halfwidth']:.0%}, from out-of-bag residuals; "
               f"covered {bundle['interval_coverage_test']:.0%} of held-out test cases (target 80%).")
else:
    st.caption("No prediction range shown: the interval did not validate on the test set.")

with st.expander("Model quality (test set) and what drives the prediction"):
    st.caption(f"Split: {bundle['split']}")
    st.dataframe(pd.DataFrame(bundle["metrics"]).T.round(3))
    imp_path = HERE / "outputs" / "feature_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path).set_index("feature")["importance"]
        st.bar_chart(imp)
        st.caption("Permutation importance: how much test R2 drops when a feature is shuffled.")

# ------------------------------------------------------------ part B
st.header("B. Market comparison by net return")
up = st.file_uploader("Optional: upload your own market CSV "
                      "(crop, market, price_per_quintal, distance_km)", type="csv")
markets = pd.read_csv(up) if up else pd.read_csv(HERE / "mandi_prices_demo.csv")
if not up:
    st.caption("Using DEMO prices from mandi_prices_demo.csv (not real).")
mk = markets[markets["crop"] == crop] if "crop" in markets.columns else markets
if mk.empty:
    st.info(f"No market rows for {crop}.")
    st.stop()

kw = dict(truck_capacity_q=truck_cap, truck_rate_per_km=truck_rate,
          default_fee_pct=fee_pct, default_handling_per_q=handling)
ranked = compute_net_returns(mk, res["production_q"], **kw)
show = ["rank", "market", "price_per_quintal", "distance_km", "gross_revenue",
        "transport_cost", "other_costs", "net_return", "net_per_quintal"]
st.dataframe(ranked[show].round(0), hide_index=True, use_container_width=True)
st.success(summarise(ranked))
st.bar_chart(ranked.set_index("market")["net_return"])

if "yield_low" in res:
    st.subheader("Does the answer hold if the yield is lower or higher?")
    st.dataframe(scenario_check(mk, res["production_low"], res["production_q"],
                                res["production_high"], **kw), hide_index=True)
