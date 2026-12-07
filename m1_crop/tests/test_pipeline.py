"""Wiring test on SYNTHETIC data (not the real dataset). Run: python tests/test_pipeline.py"""
import sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import config, train, recommend

rng = np.random.default_rng(0)
rows = []
for k, crop in enumerate(["rice", "maize", "cotton", "chickpea", "mango"]):
    c = dict(N=20 + 25 * k, P=15 + 20 * k, K=20 + 30 * k, temperature=18 + 3 * k, humidity=40 + 10 * k, ph=5.5 + 0.4 * k, rainfall=50 + 40 * k)
    for _ in range(100):
        rows.append({**{f: c[f] + rng.normal(0, 3 if f != "ph" else .2) for f in config.FEATURES}, "label": crop})
d = Path(tempfile.mkdtemp())
pd.DataFrame(rows).to_csv(d / "c.csv", index=False)
meta = train.main(["--csv", str(d / "c.csv"), "--out", str(d / "out")])
r = recommend.recommend(rows[0] | {}, topk=2, out=d / "out")
assert r["recommendations"][0]["crop"] == "rice" and len(r["recommendations"]) == 2, r
assert recommend.recommend({**rows[0], "ph": 12}, out=d / "out")["warnings"]
try:
    recommend.recommend({"N": 1}, out=d / "out"); raise SystemExit("should have failed")
except ValueError:
    pass
train.main(["--csv", str(d / "c.csv"), "--out", str(d / "o2"), "--exclude", "mango"])
print("pipeline test passed")
