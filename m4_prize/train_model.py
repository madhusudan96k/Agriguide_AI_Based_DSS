"""
Train and evaluate the AgriGuide yield model.

Run:  python train_model.py            (uses crop_yield.csv in this folder)
      python train_model.py my.csv     (use another file)

Steps: data checks -> time-based split -> Linear Regression baseline ->
Random Forest (primary) -> metrics -> feature importance -> validated interval -> save.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from yield_utils import CATEGORICAL, LEAKY_COLUMNS, NUMERIC, TARGET, YEAR_COL, available_features

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

RANGES = {  # physically plausible limits; rows outside are removed as invalid
    "rainfall_mm": (0, 6000), "temp_c": (0, 50), "humidity_pct": (0, 100),
    "soil_ph": (3, 10), "fertilizer_kg_ha": (0, 1000), "soil_organic_carbon_pct": (0, 10),
    "irrigation_available": (0, 1), TARGET: (0, 1000),
}


# ----------------------------------------------------------------- 1. data checks
def run_data_checks(df):
    log = []
    say = lambda s="": (log.append(s), print(s))
    say("=== DATA QUALITY REPORT ===")
    say(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    if TARGET not in df.columns:
        sys.exit(f"ERROR: target column '{TARGET}' not found. See README for the required columns.")

    # data source / honesty flag
    synthetic = False
    if "data_source" in df.columns:
        srcs = df["data_source"].astype(str).unique()
        say(f"data_source values: {list(srcs)}")
        synthetic = any(("SYNTHETIC" in s.upper()) or ("DEMO" in s.upper()) for s in srcs)
        if synthetic:
            say("WARNING: synthetic data detected. Metrics only show the pipeline works;")
            say("         they say NOTHING about real-world accuracy.")

    # missing values
    miss = df.isna().sum()
    miss = miss[miss > 0]
    say("\nMissing values:" + (" none" if miss.empty else ""))
    for c, n in miss.items():
        say(f"  {c}: {n} ({n / len(df):.1%})  -> handled by median/most-frequent imputation")

    # duplicates
    dups = int(df.duplicated().sum())
    say(f"\nExact duplicate rows: {dups} (removed)")
    df = df.drop_duplicates()

    # invalid values
    before = len(df)
    for col, (lo, hi) in RANGES.items():
        if col in df.columns:
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            if col == TARGET:
                bad |= df[col] <= 0
            if bad.sum():
                say(f"  invalid {col} (outside {lo}..{hi}): {int(bad.sum())} rows removed")
                df = df[~bad]
    if "area_ha" in df.columns:
        bad = df["area_ha"].notna() & (df["area_ha"] <= 0)
        if bad.sum():
            say(f"  area_ha <= 0: {int(bad.sum())} rows removed")
            df = df[~bad]
    df = df[df[TARGET].notna()]
    say(f"Invalid/empty-target rows removed: {before - len(df)}")

    # units sanity: eyeball these medians (quintal/ha: cereals ~20-60; if ~2-6, you have tonnes/ha)
    if "crop" in df.columns:
        say("\nMedian yield per crop (must be in quintal/hectare):")
        for crop, v in df.groupby("crop")[TARGET].median().items():
            say(f"  {crop}: {v:.1f} q/ha")
        q1 = df.groupby("crop")[TARGET].transform(lambda s: s.quantile(0.25))
        q3 = df.groupby("crop")[TARGET].transform(lambda s: s.quantile(0.75))
        out = ((df[TARGET] < q1 - 3 * (q3 - q1)) | (df[TARGET] > q3 + 3 * (q3 - q1))).sum()
        say(f"Extreme outliers (3xIQR within crop): {int(out)} (reported, NOT removed - verify manually)")

    # target leakage
    say("\nTarget-leakage check:")
    leaky = [c for c in LEAKY_COLUMNS if c in df.columns]
    if leaky:
        say(f"  Dropping columns derived from the target: {leaky}")
        if "area_ha" in df.columns and "production_q" in df.columns:
            ratio = (df["production_q"] / (df[TARGET] * df["area_ha"])).median()
            say(f"  (production_q / (yield x area) ~ {ratio:.2f} -> it is the target in disguise)")
        df = df.drop(columns=leaky)
    num, _ = available_features(df)
    for c in num:
        r = df[c].corr(df[TARGET])
        if pd.notna(r) and abs(r) > 0.95:
            say(f"  WARNING: {c} has correlation {r:.2f} with the target - check it is not leaking")
    if "previous_year_yield_q_ha" in df.columns:
        say("  previous_year_yield_q_ha is legitimate ONLY because it is last year's yield;")
        say("  the time-based split below ensures no future year is seen in training.")
    say("  No leakage found in remaining features." if not leaky else "  Leaky columns removed.")
    return df, "\n".join(log), synthetic


# ----------------------------------------------------------------- 2. model helpers
def make_pipeline(model, numeric, categorical, scale):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    prep = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def main(csv_path):
    df = pd.read_csv(csv_path)
    df, report, synthetic = run_data_checks(df)
    numeric, categorical = available_features(df)
    feats = numeric + categorical
    print(f"\nFeatures used: {feats}")

    # ---- time-based split (train on past years, test on the latest 2 years)
    if YEAR_COL in df.columns and df[YEAR_COL].nunique() >= 5:
        cut = df[YEAR_COL].max() - 1
        train, test = df[df[YEAR_COL] < cut], df[df[YEAR_COL] >= cut]
        split_desc = f"time-based: train years < {cut}, test years >= {cut}"
    else:
        test = df.sample(frac=0.2, random_state=42)
        train = df.drop(test.index)
        split_desc = "random 80/20 (no 'year' column - note: optimistic for time-series data)"
    print(f"Split: {split_desc}  | train={len(train)} test={len(test)}")
    Xtr, ytr, Xte, yte = train[feats], train[TARGET], test[feats], test[TARGET]

    results = {}
    # ---- baseline
    lr = make_pipeline(LinearRegression(), numeric, categorical, scale=True).fit(Xtr, ytr)
    results["LinearRegression (baseline)"] = metrics(yte, lr.predict(Xte))

    # ---- primary: Random Forest (OOB used for the uncertainty estimate)
    rf_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, oob_score=True,
                                     n_jobs=-1, random_state=42)
    rf = make_pipeline(rf_model, numeric, categorical, scale=False).fit(Xtr, ytr)
    rf_pred = rf.predict(Xte)
    results["RandomForest (primary)"] = metrics(yte, rf_pred)
    train_r2 = r2_score(ytr, rf.predict(Xtr))

    # ---- optional XGBoost
    try:
        from xgboost import XGBRegressor
        xgb = make_pipeline(XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                         random_state=42), numeric, categorical, False).fit(Xtr, ytr)
        results["XGBoost (optional)"] = metrics(yte, xgb.predict(Xte))
    except ImportError:
        print("xgboost not installed - skipping the optional model.")

    print("\n=== TEST-SET METRICS (unit: quintal/ha) ===")
    print(pd.DataFrame(results).T.round(3).to_string())
    print(f"RandomForest train R2 = {train_r2:.3f} vs test R2 = {results['RandomForest (primary)']['R2']:.3f}"
          " (a big gap means overfitting)")

    # ---- per-crop error
    per_crop = None
    if "crop" in test.columns:
        tmp = test.assign(pred=rf_pred, abs_err=(rf_pred - yte).abs())
        per_crop = tmp.groupby("crop").agg(rows=("abs_err", "size"), MAE=("abs_err", "mean"),
                                           mean_actual=(TARGET, "mean")).round(2)
        per_crop["MAE_%_of_mean"] = (100 * per_crop["MAE"] / per_crop["mean_actual"]).round(1)
        print("\nPer-crop test error:\n" + per_crop.to_string())
        per_crop.to_csv(OUT / "per_crop_error.csv")

    # ---- validated prediction interval (relative out-of-bag residuals, 80% target)
    oob = rf.named_steps["model"].oob_prediction_
    rel_res = np.abs(ytr.values - oob) / np.maximum(oob, 1e-6)
    rel_hw = float(np.quantile(rel_res, 0.80))
    lo, hi = rf_pred * (1 - rel_hw), rf_pred * (1 + rel_hw)
    coverage = float(np.mean((yte.values >= lo) & (yte.values <= hi)))
    print(f"\nPrediction interval: +/-{rel_hw:.1%} of prediction (from out-of-bag residuals, 80% target)")
    print(f"Empirical coverage on held-out test set: {coverage:.1%}")
    use_interval = coverage >= 0.70
    if not use_interval:
        print("Coverage far below 80% -> interval NOT shipped (not validated).")

    # ---- feature importance (permutation, on raw columns, test set)
    pi = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=42, scoring="r2")
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    print("\nFeature importance (drop in test R2 when the feature is shuffled):")
    print(imp.round(4).to_string(index=False))
    s = imp.sort_values("importance")
    plt.figure(figsize=(7, 4.5))
    plt.barh(s["feature"], s["importance"], xerr=s["std"])
    plt.xlabel("Drop in R2 when feature is shuffled")
    plt.title("Permutation feature importance (test set)")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(yte, rf_pred, s=8, alpha=0.5)
    m = [min(yte.min(), rf_pred.min()), max(yte.max(), rf_pred.max())]
    plt.plot(m, m, "r--")
    plt.xlabel("Actual yield (q/ha)")
    plt.ylabel("Predicted yield (q/ha)")
    plt.title("Random Forest: predicted vs actual (test)")
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # ---- defaults for the app + save
    defaults = {}
    if "crop" in df.columns and numeric:
        defaults = df.groupby("crop")[numeric].median().round(2).to_dict("index")
    cats = {c: sorted(df[c].dropna().unique().tolist()) for c in categorical}
    bundle = dict(pipeline=rf, numeric=numeric, categorical=categorical, categories=cats,
                  defaults=defaults, target=TARGET, unit="quintal/hectare",
                  interval_rel_halfwidth=rel_hw if use_interval else None,
                  interval_coverage_test=coverage, metrics=results, split=split_desc,
                  is_synthetic=synthetic, n_train=len(train), n_test=len(test))
    joblib.dump(bundle, HERE / "yield_model.pkl")
    (OUT / "metrics.json").write_text(json.dumps(
        {"split": split_desc, "synthetic_data": synthetic, "metrics": results,
         "rf_train_r2": train_r2, "interval_rel_halfwidth": rel_hw,
         "interval_test_coverage": coverage}, indent=2))
    (OUT / "data_quality_report.txt").write_text(report)
    print("\nSaved: yield_model.pkl and outputs/ (metrics.json, charts, reports)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "crop_yield.csv")
