"""Fetch 7-day weather features from Open-Meteo for a location/date, or for a folder of field photos.

Phone photos usually store GPS + capture date in EXIF, so you can build the weather metadata
for your own field images automatically:
    python weather_fetch.py --photos data/raw/field_photos --out data/processed/field_meta.csv
Folder layout: field_photos/<Crop___Disease>/img.jpg
NOTE: the archive API lags a few days behind real time. Verify variable names in the Open-Meteo docs.
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

API = "https://archive-api.open-meteo.com/v1/archive"


def weather_features(lat, lon, end_date, days=7):
    end = date.fromisoformat(end_date)
    start = end - timedelta(days=days - 1)
    r = requests.get(API, params=dict(
        latitude=lat, longitude=lon, start_date=start.isoformat(), end_date=end.isoformat(),
        daily="temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum", timezone="auto"), timeout=30)
    r.raise_for_status()
    d = r.json()["daily"]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    def total(xs):
        return sum(x for x in xs if x is not None)

    temperature, humidity = mean(d["temperature_2m_mean"]), mean(d["relative_humidity_2m_mean"])
    if temperature is None or humidity is None:
        raise ValueError("Weather provider returned no temperature or humidity observations.")
    return dict(temp_mean=temperature, rh_mean=humidity, rain_7d=total(d["precipitation_sum"]))


def exif_gps_date(path):
    ex = Image.open(path).getexif()
    gps = ex.get_ifd(0x8825)
    dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
    if not gps or 2 not in gps or 4 not in gps or not dt:
        return None

    def conv(v, ref):
        d, m, s = [float(x) for x in v]
        val = d + m / 60 + s / 3600
        return -val if ref in ("S", "W") else val

    return conv(gps[2], gps[1]), conv(gps[4], gps[3]), str(dt)[:10].replace(":", "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(Path(args.photos).rglob("*")):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        try:
            info = exif_gps_date(f)
        except Exception as e:
            print("could not read EXIF:", f, e); continue
        if info is None:
            print("no GPS/date EXIF:", f); continue
        lat, lon, day = info
        try:
            w = weather_features(lat, lon, day)
        except Exception as e:
            print("weather failed for", f, e); continue
        rows.append(dict(path=str(f), label=f.parent.name, lat=lat, lon=lon, date=day, **w))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["path", "label", "lat", "lon", "date", "temp_mean", "rh_mean", "rain_7d"]).to_csv(args.out, index=False)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
