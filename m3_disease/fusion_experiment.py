"""Experiment 2: does weather (and growth stage) improve disease prediction over image-only?

Inputs
  --probs  probs.csv from evaluate_cnn.py (run on REAL field photos, not on PlantVillage)
  --meta   CSV with columns: path, temp_mean, rh_mean, rain_7d  [, stage]
Variants (stratified k-fold CV, logistic regression on top of frozen CNN probabilities)
  A image only | B image + weather | C image + weather + growth stage
Reports accuracy, macro-F1 and a McNemar test (A vs B, A vs C).

Only meaningful with REAL weather matched to each photo. Do NOT use simulated weather for claims.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from weather_risk import disease_weather_risk


def mcnemar(y, pa, pb):
    a_ok, b_ok = pa == y, pb == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n10, n01 + n10, 0.5).pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.probs).merge(pd.read_csv(args.meta), on="path")
    pcols = [c for c in df.columns if c.startswith("p_")]
    classes = [c[2:] for c in pcols]
    y = df["true"].values
    P = df[pcols].values

    W = np.array([[disease_weather_risk(c.partition("___")[2], r.temp_mean, r.rh_mean, r.rain_7d) or 0.0
                   for c in classes] for r in df.itertuples()])
    raw = df[["temp_mean", "rh_mean", "rain_7d"]].values
    feats = {"A image only": P, "B image+weather": np.hstack([P, W, raw])}
    if "stage" in df:
        feats["C image+weather+stage"] = np.hstack([feats["B image+weather"], pd.get_dummies(df["stage"]).values.astype(float)])

    cv = StratifiedKFold(args.folds, shuffle=True, random_state=42)
    preds = {}
    for name, X in feats.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        preds[name] = cross_val_predict(clf, X, y, cv=cv)
        print(f"{name:24s} acc={accuracy_score(y, preds[name]):.4f}  macro-F1={f1_score(y, preds[name], average='macro'):.4f}")
    base = preds["A image only"]
    for name, p in preds.items():
        if name != "A image only":
            print(f"McNemar A vs {name}: p = {mcnemar(y, base, p):.4f}")


if __name__ == "__main__":
    main()
