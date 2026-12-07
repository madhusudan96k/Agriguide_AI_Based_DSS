# AgriGuide - Module 4: Crop Yield Prediction and Net-Return Optimisation

> **Honesty note.** The bundled `crop_yield.csv` and `mandi_prices_demo.csv` are **synthetic / demo**
> (every row says so in `data_source`). They exist only to test the code. Metrics from them
> (e.g. R2 ~0.93) show the pipeline works - **not** that the model is accurate on real farms.
> Report results only after training on real data.

## Setup (Windows, PowerShell, VS Code)
```powershell
cd AgriGuide_Model4
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python generate_sample_data.py      # only if you have no real data yet
python train_model.py               # checks data, trains, evaluates, saves yield_model.pkl
python demo_cli.py                  # full chain in the terminal
streamlit run app.py                # web app
```

## Files
| File | Purpose |
|---|---|
| `generate_sample_data.py` | Writes SYNTHETIC `crop_yield.csv` + DEMO `mandi_prices_demo.csv` |
| `prepare_real_data.py` | Converts a district-level production file into `crop_yield.csv` |
| `train_model.py` | Data checks, Linear Regression baseline, Random Forest, metrics, importance, interval, save |
| `yield_utils.py` | Feature lists, unit, `predict_yield()` |
| `netreturn.py` | Gross revenue, transport, other costs, net return, ranking, scenario check |
| `app.py` / `demo_cli.py` | Streamlit app / terminal demo |
| `outputs/` | `metrics.json`, `data_quality_report.txt`, feature-importance and actual-vs-predicted charts, per-crop error |

## How the two parts connect
`predicted yield (q/ha) x area (ha) = expected quantity (quintal)` is the quantity fed to the market ranking.
Because trucks are whole units, transport cost is not proportional to quantity, so `scenario_check`
re-ranks markets at the low / predicted / high yield to show whether the best market is stable.

## Required CSV columns (`crop_yield.csv`)
Required: `yield_q_per_ha` (target, **quintal/hectare**), `crop`.
Recommended: `year`, `region`, `season`, `soil_type`, `soil_ph`, `soil_organic_carbon_pct`,
`soil_nitrogen_kg_ha`, `rainfall_mm`, `temp_c`, `humidity_pct`, `irrigation_available` (0/1),
`fertilizer_kg_ha`, `area_ha`, `previous_year_yield_q_ha`, `data_source`.
Missing optional columns are skipped automatically. Market file: `crop, market, price_per_quintal, distance_km`
(optional `market_fee_pct`, `handling_cost_per_q`).

## Units
- Yield: **quintal/hectare** (1 q = 100 kg; 1 tonne/ha = 10 q/ha). Production: quintal. Price: Rs/quintal.
- Check the per-crop medians printed by `train_model.py`; cereals near 2-6 mean the file is in tonnes/ha.

## Getting and preparing a real dataset
1. **Yield/production + area (district-level, multi-year):** India Data Portal / data.gov.in crop production
   statistics, Ministry of Agriculture's APY/ICRISAT-DES district data. Check each source's licence.
2. **Weather:** IMD gridded rainfall/temperature (or NASA POWER) aggregated to the crop season, per district and year.
3. **Soil:** Soil Health Card data, ICAR / NBSS&LUP district soil maps.
4. **Irrigation, fertiliser:** state/district agricultural statistics; use farm survey data if you have it.
5. **Mandi prices:** Agmarknet (agmarknet.gov.in) daily market arrivals/prices; **distance** from Google Maps / OSRM.
6. Run `python prepare_real_data.py raw.csv`, join weather and soil on district + year, keep a `data_source` column, then `python train_model.py`.

## Design decisions you should be able to defend in viva
- **Area is not a model feature**: yield is already per hectare. Area scales yield into production.
- **Leakage**: `production` is `yield x area`, so it is removed. `previous_year_yield_q_ha` is allowed because it is last year's
  value, and the **time-based split** (train on older years, test on the newest 2) stops future information leaking.
- **Interval**: +/- a relative width from Random Forest out-of-bag residuals, shown only if its measured coverage on the
  test set is close to the 80% target (it is reported in the output).
- **Feature importance**: permutation importance on the test set (model-agnostic, works on raw columns).
  It shows association, not causation.
- **Limits**: no cross-validation by region, and rare weather extremes are not covered; real data will give lower R2 than the synthetic set.
- **Cost defaults** (Rs 30/km per truck, 100 q truck, 1% fee, Rs 10/q handling) are assumptions - replace with local quotes.
