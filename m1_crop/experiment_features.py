"""Experiment 1: does adding weather to soil data improve crop recommendation?
Compares soil-only, weather-only and soil+weather with repeated stratified 5-fold CV (3 repeats).
The folds overlap between repeats, so treat the p-value as descriptive, not as a strict test.
    python experiment_features.py"""
import argparse
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

import config
from train import load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DATA_CSV))
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    df = load(a.csv, a.exclude)
    if df[config.LABEL].value_counts().min() < 5:
        raise SystemExit("Repeated 5-fold cross-validation needs at least five rows per crop.")
    y = df[config.LABEL]
    sets = {"soil only (N,P,K,pH)": config.SOIL, "weather only": config.WEATHER, "soil + weather": config.FEATURES}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=config.SEED)
    scores, rows = {}, []
    for name, cols in sets.items():
        r = cross_validate(RandomForestClassifier(n_estimators=200, random_state=config.SEED, n_jobs=2),
                           df[cols], y, cv=cv, scoring=["accuracy", "f1_macro"])
        scores[name] = r["test_f1_macro"]
        rows.append(dict(features=name, accuracy=r["test_accuracy"].mean(), accuracy_sd=r["test_accuracy"].std(),
                         macro_f1=r["test_f1_macro"].mean(), macro_f1_sd=r["test_f1_macro"].std()))
    res = pd.DataFrame(rows).round(4)
    print(res.to_string(index=False))
    for other in ("soil only (N,P,K,pH)", "weather only"):
        d = scores["soil + weather"] - scores[other]
        p = 1.0 if (d == 0).all() else wilcoxon(d).pvalue
        print(f"soil+weather vs {other}: mean macro-F1 gain {d.mean():+.4f}, Wilcoxon p = {p:.4g}")
    config.OUT.mkdir(exist_ok=True)
    res.to_csv(config.OUT / "experiment1_feature_sets.csv", index=False)


if __name__ == "__main__":
    main()
