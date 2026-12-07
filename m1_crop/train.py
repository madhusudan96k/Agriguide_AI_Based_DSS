"""Train and compare crop-recommendation models. Split 70/15/15 (same as Module 3).
Models are chosen on the validation set; the test set is used once at the end.
    python train.py                                 (uses data/Crop_recommendation.csv)
    python train.py --exclude apple coffee jute     (drop crops that do not suit your region)
"""
import argparse, json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


def load(csv, exclude=()):
    try:
        df = pd.read_csv(csv)
    except FileNotFoundError:
        raise SystemExit(f"Dataset not found: {csv}. See README.md for setup.")
    need = config.FEATURES + [config.LABEL]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing columns {missing}. Columns found: {list(df.columns)}")
    df = df[need].dropna(subset=[config.LABEL]).drop_duplicates()
    df[config.LABEL] = df[config.LABEL].astype(str).str.strip().str.lower()
    df[config.FEATURES] = df[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if exclude:
        df = df[~df[config.LABEL].isin([e.lower() for e in exclude])]
    if df.empty:
        raise SystemExit("No usable rows remain after cleaning and exclusions.")
    counts = df[config.LABEL].value_counts()
    if len(counts) < 2 or counts.min() < 3:
        raise SystemExit("At least two crops with three or more rows each are required for stratified train/validation/test splits.")
    return df.reset_index(drop=True)


def models():
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=2),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=config.SEED),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DATA_CSV))
    ap.add_argument("--out", default=str(config.OUT))
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load(a.csv, a.exclude)
    X, y = df[config.FEATURES], df[config.LABEL]
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=config.SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.15 / 0.85, stratify=y_tmp, random_state=config.SEED)
    print(f"{len(df)} rows, {y.nunique()} crops | train {len(X_tr)}, val {len(X_va)}, test {len(X_te)}")

    val = {}
    for name, m in models().items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_va)
        val[name] = dict(val_accuracy=accuracy_score(y_va, p), val_macro_f1=f1_score(y_va, p, average="macro"))
        print(f"{name:24s} val acc {val[name]['val_accuracy']:.4f}  macro-F1 {val[name]['val_macro_f1']:.4f}")
    best = max(val, key=lambda k: val[k]["val_macro_f1"])

    final = clone(models()[best]).fit(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))   # refit on train+val
    pred = final.predict(X_te)
    test = dict(accuracy=accuracy_score(y_te, pred), macro_f1=f1_score(y_te, pred, average="macro"))
    print(f"\nBEST: {best} | TEST accuracy {test['accuracy']:.4f}  macro-F1 {test['macro_f1']:.4f}")
    (out / "test_report.txt").write_text(classification_report(y_te, pred, zero_division=0))

    labels = sorted(y.unique())
    cm = confusion_matrix(y_te, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150)

    full = pd.concat([X_tr, X_va]).assign(**{config.LABEL: pd.concat([y_tr, y_va])})
    profiles = {c: {f: dict(p10=float(g[f].quantile(.1)), mean=float(g[f].mean()), p90=float(g[f].quantile(.9)))
                    for f in config.FEATURES} for c, g in full.groupby(config.LABEL)}
    meta = dict(best_model=best, validation=val, test=test, features=config.FEATURES, excluded=a.exclude,
                feature_ranges={f: [float(df[f].min()), float(df[f].max())] for f in config.FEATURES})
    joblib.dump(final, out / "model.joblib")
    (out / "profiles.json").write_text(json.dumps(profiles, indent=1))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("Saved model, profiles and metrics to", out)
    return meta


if __name__ == "__main__":
    main()
