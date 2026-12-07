"""Recommend crops for one farm.
    python recommend.py --N 90 --P 42 --K 43 --ph 6.5 --temperature 25 --humidity 80 --rainfall 200"""
import argparse, csv, json
import joblib
import pandas as pd

import config

_cache = {}


def load_bundle(out=config.OUT):
    key = str(out)
    if key not in _cache:
        _cache[key] = (joblib.load(out / "model.joblib"),
                       json.loads((out / "profiles.json").read_text()),
                       json.loads((out / "meta.json").read_text()))
    return _cache[key]


def varieties_for(crop, path=config.VARIETIES_CSV):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["crop"].strip().lower() == crop]


def _fit(value, prof):
    if value < prof["p10"]:
        return "below the usual range"
    if value > prof["p90"]:
        return "above the usual range"
    return "within the usual range"


def recommend(inputs, topk=3, out=config.OUT):
    model, profiles, meta = load_bundle(out)
    if topk < 1:
        raise ValueError("topk must be at least 1")
    try:
        row = {f: float(inputs[f]) for f in config.FEATURES}
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Provide numbers for {config.FEATURES} ({e})")
    warnings = [f"{f} = {v} is outside the values the model was trained on ({lo:.1f} to {hi:.1f}). Treat the result with caution."
                for f, v in row.items() for lo, hi in [meta["feature_ranges"][f]] if not lo <= v <= hi]
    p = model.predict_proba(pd.DataFrame([row])[config.FEATURES])[0]
    order = sorted(range(len(p)), key=lambda i: -p[i])[:min(topk, len(p))]
    results = []
    for i in order:
        crop = model.classes_[i]
        why = [dict(feature=f, your_value=row[f], usual_range=[round(profiles[crop][f]["p10"], 1), round(profiles[crop][f]["p90"], 1)],
                    status=_fit(row[f], profiles[crop][f])) for f in config.FEATURES]
        results.append(dict(crop=crop, match_score=round(float(p[i]), 4), details=why,
                            outside=[w["feature"] for w in why if w["status"] != "within the usual range"],
                            varieties=varieties_for(crop)))
    return dict(recommendations=results, warnings=warnings,
                note="Match score shows how closely your inputs resemble the training data for each crop. It is not a probability of success.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in config.FEATURES:
        ap.add_argument(f"--{f}", type=float, required=True)
    a = vars(ap.parse_args())
    r = recommend(a)
    for w in r["warnings"]:
        print("WARNING:", w)
    for k, c in enumerate(r["recommendations"], 1):
        print(f"\n{k}. {c['crop'].upper()}  (match {c['match_score']:.0%})")
        for d in c["details"]:
            print(f"   {d['feature']:12s} {d['your_value']:>8}  usual {d['usual_range'][0]}-{d['usual_range'][1]}  -> {d['status']}")
        print("   varieties:", ", ".join(v["variety"] for v in c["varieties"]) or "none added yet (see data/varieties.csv)")
    print("\n" + r["note"])
