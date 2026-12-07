import requests

URL = "https://api.open-meteo.com/v1/forecast"


def parse_hourly(j, days=7):
    """Mean temperature, mean humidity and total rain over the `days` full days before today."""
    h = j["hourly"]
    n = days * 24
    t, rh, rain = (h[k][:n] for k in ("temperature_2m", "relative_humidity_2m", "precipitation"))
    ok = lambda xs: [x for x in xs if x is not None]
    if not ok(t) or not ok(rh) or not ok(rain):
        raise ValueError("Weather provider returned incomplete observations.")
    return dict(temp_mean=round(sum(ok(t)) / len(ok(t)), 1),
                rh_mean=round(sum(ok(rh)) / len(ok(rh)), 1),
                rain_7d=round(sum(ok(rain)), 1))


def last7_weather(lat, lon):
    r = requests.get(URL, params=dict(latitude=lat, longitude=lon, past_days=7, forecast_days=1,
                                      hourly="temperature_2m,relative_humidity_2m,precipitation",
                                      timezone="auto"), timeout=15)
    r.raise_for_status()
    return parse_hourly(r.json())
