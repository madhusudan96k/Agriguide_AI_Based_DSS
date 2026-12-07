import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from weather_risk import disease_weather_risk
from fusion import fuse

CLASSES = ["Tomato___Late_blight", "Tomato___Early_blight", "Tomato___healthy"]


def test_late_blight_favourable_vs_unfavourable():
    assert disease_weather_risk("Late_blight", 18, 95, 40) > 0.9
    assert disease_weather_risk("Late_blight", 36, 40, 0) == 0.0


def test_unknown_disease_returns_none():
    assert disease_weather_risk("Mosaic_virus", 25, 80, 10) is None


def test_fuse_diseased_leaf_high_weather_risk():
    r = fuse([0.9, 0.05, 0.05], CLASSES, dict(temp_mean=18, rh_mean=95, rain_7d=40))
    assert r["disease"] == "Late_blight" and r["risk_level"] in ("High", "Severe")


def test_fuse_diseased_leaf_low_weather_risk_is_lower():
    hi = fuse([0.9, 0.05, 0.05], CLASSES, dict(temp_mean=18, rh_mean=95, rain_7d=40))
    lo = fuse([0.9, 0.05, 0.05], CLASSES, dict(temp_mean=36, rh_mean=40, rain_7d=0))
    assert lo["progression_risk"] < hi["progression_risk"]


def test_preventive_alert_on_healthy_leaf():
    r = fuse([0.02, 0.03, 0.95], CLASSES, dict(temp_mean=18, rh_mean=95, rain_7d=40))
    assert "PREVENTIVE" in r["alert"]


def test_healthy_leaf_dry_weather_no_alert():
    r = fuse([0.02, 0.03, 0.95], CLASSES, dict(temp_mean=30, rh_mean=45, rain_7d=0))
    assert "PREVENTIVE" not in r["alert"]
