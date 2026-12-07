"""Late fusion of CNN output and weather risk into a disease progression-risk score."""
from .weather_risk import crop_weather_risks, disease_weather_risk

LEVELS = [(0.25, "Low"), (0.50, "Moderate"), (0.75, "High"), (1.01, "Severe")]


def is_healthy(c):
    return c.partition("___")[2].lower() == "healthy"


def level(score):
    for limit, name in LEVELS:
        if score < limit:
            return name
    return "Severe"


def fuse(probs, class_names, weather, alpha=0.5, preventive_threshold=0.6):
    """progression_risk = P(diseased) * (alpha + (1 - alpha) * weather_risk). A healthy-looking
    leaf with strongly favourable weather raises a PREVENTIVE alert instead."""
    if not probs or len(probs) != len(class_names):
        raise ValueError("Probabilities and class names must have the same non-zero length.")
    if any(not 0 <= p <= 1 for p in probs):
        raise ValueError("Class probabilities must be between 0 and 1.")
    if not all(k in weather and weather[k] is not None for k in ("temp_mean", "rh_mean", "rain_7d")):
        raise ValueError("Weather must include temperature, humidity and 7-day rain values.")
    top = max(range(len(probs)), key=lambda i: probs[i])
    pred = class_names[top]
    crop, _, disease = pred.partition("___")
    p_diseased = sum(p for p, c in zip(probs, class_names)
                     if c.partition("___")[0] == crop and not is_healthy(c))
    crop_risks = crop_weather_risks(crop, class_names, weather)
    result = dict(prediction=pred, confidence=round(probs[top], 4), crop=crop,
                  disease=None if is_healthy(pred) else disease)
    if is_healthy(pred):
        worst = max(crop_risks.items(), key=lambda kv: kv[1], default=(None, 0.0))
        result.update(weather_risk=worst[1], progression_risk=round(p_diseased * worst[1], 4))
        result["alert"] = (f"PREVENTIVE: leaf looks healthy, but weather strongly favours {worst[0].partition('___')[2]}."
                           if worst[1] >= preventive_threshold else "No disease detected and weather risk is low.")
        result["risk_level"] = level(result["progression_risk"])
        return result
    w = disease_weather_risk(disease, weather["temp_mean"], weather["rh_mean"], weather["rain_7d"])
    w = 0.5 if w is None else w
    score = round(p_diseased * (alpha + (1 - alpha) * w), 4)
    result.update(weather_risk=w, progression_risk=score, risk_level=level(score),
                  alert=f"{disease} detected ({result['confidence']:.0%} confidence); weather favourability {w:.0%}.")
    return result
