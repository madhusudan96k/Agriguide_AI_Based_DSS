"""Module 2 ML model: recommend a fertilizer from soil, crop and weather readings.

    python train_m2_fertilizer.py --csv "Fertilizer Prediction.csv" --out outputs/m2

Expected columns: Temperature (or the dataset's typo "Temparature"), Humidity, Moisture, Soil Type,
Crop Type, Nitrogen, Potassium, Phosphorous, and the target "Fertilizer Name".
The model suggests WHICH fertilizer. The rule engine in agriguide_web/backend/m2 says HOW MUCH.
"""
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["Temperature", "Humidity", "Moisture", "Nitrogen", "Phosphorous", "Potassium"]
CAT = ["Soil Type", "Crop Type"]
SEED = 42


def load(csv, target):
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Temparature": "Temperature", "Phosphorus": "Phosphorous"})
    miss = [c for c in NUM + CAT + [target] if c not in df.columns]
    if miss:
        raise SystemExit(f"Columns not found: {miss}\nColumns in your file: {list(df.columns)}")
    for c in CAT + [target]:
        df[c] = df[c].astype(str).str.strip()
    return df.dropna(subset=NUM + CAT + [target]).reset_index(drop=True)


def pipe(model):
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return Pipeline([("pre", pre), ("m", model)])


MODELS = {
    "Baseline (most common)": lambda: DummyClassifier(strategy="most_frequent"),
    "Logistic regression": lambda: LogisticRegression(max_iter=3000),
    "Random forest": lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--target", default="Fertilizer Name")
    ap.add_argument("--out", default="outputs/m2")
    ap.add_argument("--max_rows", type=int, default=30000, help="subsample very large files for speed")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load(a.csv, a.target)
    print(f"{len(df)} rows, {df[a.target].nunique()} fertilizer classes")
    print(df[a.target].value_counts().to_string())
    if len(df) > a.max_rows:
        print(f"Large file: using a random {a.max_rows} rows for the comparison.")
        df = df.sample(a.max_rows, random_state=SEED).reset_index(drop=True)
    X, y = df[NUM + CAT], df[a.target]

    k = min(5, int(y.value_counts().min()))
    if k < 2:
        raise SystemExit("A class has fewer than 2 rows. Remove or merge it.")
    cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=3, random_state=SEED)
    rows = []
    for name, mk in MODELS.items():
        r = cross_validate(pipe(mk()), X, y, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"})
        rows.append(dict(model=name, accuracy=r["test_acc"].mean(), acc_std=r["test_acc"].std(),
                         macro_f1=r["test_f1"].mean(), f1_std=r["test_f1"].std()))
        print(f"{name:24s} acc {rows[-1]['accuracy']:.3f} +/- {rows[-1]['acc_std']:.3f}   macro-F1 {rows[-1]['macro_f1']:.3f}")
    res = pd.DataFrame(rows); res.to_csv(out / "model_comparison.csv", index=False)
    best = res.iloc[1:].sort_values("macro_f1", ascending=False).iloc[0]["model"]
    print("Best model:", best)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    m = pipe(MODELS[best]()).fit(Xtr, ytr)
    pred = m.predict(Xte)
    print(f"\nHold-out test: accuracy {accuracy_score(yte, pred):.3f}, macro-F1 {f1_score(yte, pred, average='macro'):.3f}")
    print(classification_report(yte, pred, zero_division=0))
    pi = permutation_importance(m, Xte.iloc[:5000], yte.iloc[:5000], n_repeats=5, random_state=SEED, scoring="f1_macro")
    imp = pd.Series(pi.importances_mean, index=NUM + CAT).sort_values(ascending=False)
    print("Most useful inputs (drop in macro-F1 when shuffled):\n", imp.round(3).to_string())

    final = pipe(MODELS[best]()).fit(X, y)
    joblib.dump({"pipeline": final, "features": NUM + CAT, "classes": list(final.classes_)}, out / "m2_fertilizer.joblib")
    json.dump({"best_model": best, "holdout_accuracy": accuracy_score(yte, pred),
               "holdout_macro_f1": f1_score(yte, pred, average="macro"), "rows_used": len(df)},
              open(out / "metrics.json", "w"), indent=2)
    print("Saved to", out)


if __name__ == "__main__":
    main()
