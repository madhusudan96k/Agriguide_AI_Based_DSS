"""Which inputs matter most? Uses SHAP if installed, otherwise permutation importance.
    python explain.py"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

import config
from train import load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DATA_CSV))
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    df = load(a.csv, a.exclude)
    X_tr, X_te, y_tr, y_te = train_test_split(df[config.FEATURES], df[config.LABEL], test_size=0.2,
                                              stratify=df[config.LABEL], random_state=config.SEED)
    rf = RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=2).fit(X_tr, y_tr)
    try:
        import shap
        sv = shap.TreeExplainer(rf).shap_values(X_te.iloc[:300])
        imp = np.mean([np.abs(s).mean(0) for s in sv], axis=0) if isinstance(sv, list) else \
              (np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(0))
        how = "mean |SHAP value|"
    except ImportError:
        imp = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=config.SEED).importances_mean
        how = "permutation importance (install shap for SHAP values)"
    res = pd.DataFrame({"feature": config.FEATURES, "importance": imp}).sort_values("importance", ascending=False)
    print(how); print(res.round(4).to_string(index=False))
    config.OUT.mkdir(exist_ok=True)
    res.to_csv(config.OUT / "feature_importance.csv", index=False)


if __name__ == "__main__":
    main()
