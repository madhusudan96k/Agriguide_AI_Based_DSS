"""Rule-based weather favourability for foliar diseases (0 = unfavourable, 1 = highly favourable).
Inputs are 7-day aggregates: mean temperature (C), mean relative humidity (%), total rain (mm).
Each rule is a trapezoid (a, b, c, d). STARTER values: verify against ICAR / university guidelines.
"""

RULES = {
    "late_blight":          dict(temp=(5, 10, 24, 30),  rh=(70, 90, 100, 101), rain=(-1, 8, 150, 600)),
    "early_blight":         dict(temp=(15, 24, 29, 35), rh=(60, 80, 100, 101), rain=(-1, 5, 100, 500)),
    "leaf_mold":            dict(temp=(16, 21, 25, 32), rh=(75, 85, 100, 101), rain=(-1, 0, 500, 1000)),
    "septoria_leaf_spot":   dict(temp=(10, 20, 25, 30), rh=(70, 85, 100, 101), rain=(-1, 10, 150, 600)),
    "bacterial_spot":       dict(temp=(15, 24, 30, 35), rh=(70, 85, 100, 101), rain=(-1, 15, 200, 600)),
    "black_rot":            dict(temp=(10, 20, 27, 32), rh=(70, 85, 100, 101), rain=(-1, 10, 150, 600)),
    "common_rust":          dict(temp=(10, 16, 23, 30), rh=(75, 95, 100, 101), rain=(-1, 5, 150, 600)),
    "northern_leaf_blight": dict(temp=(12, 18, 27, 32), rh=(70, 90, 100, 101), rain=(-1, 8, 150, 600)),
}


def trap(x, a, b, c, d):
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def rule_for(disease_name):
    name = disease_name.lower()
    for key, rule in RULES.items():
        if key in name:
            return rule
    return None


def disease_weather_risk(disease_name, temp_mean, rh_mean, rain_7d):
    rule = rule_for(disease_name)
    if rule is None:
        return None
    t = trap(temp_mean, *rule["temp"])
    h = trap(rh_mean, *rule["rh"])
    r = trap(rain_7d, *rule["rain"])
    return round(t * (0.55 * h + 0.45 * r), 4)


def crop_weather_risks(crop, class_names, weather):
    out = {}
    for c in class_names:
        crop_name, _, disease = c.partition("___")
        if crop_name != crop or disease.lower() == "healthy":
            continue
        risk = disease_weather_risk(disease, weather["temp_mean"], weather["rh_mean"], weather["rain_7d"])
        if risk is not None:
            out[c] = risk
    return out
