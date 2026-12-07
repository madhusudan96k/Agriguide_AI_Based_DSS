"""AgriGuide web backend. Each module exposes its own /api/<module>/... route."""
import io, json, os, sys
from pathlib import Path
from typing import Optional
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from m3.fusion import fuse
from m3.model import DiseaseModel
from m3.severity import lesion_severity
from m3.weather import last7_weather
from farmer_store import get_file, get_profile, save_profile

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", HERE / "models"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.5"))   # provisional: tune on validation data
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

app = FastAPI(title="AgriGuide")
_model = None
_fertilizer_bundle = None
_et0_bundle = None
_yield_bundle = None

PROJECT_DIR = HERE.parents[1]
M2_DIR = PROJECT_DIR / "m2_training" / "outputs" / "m2"
M4_DIR = PROJECT_DIR / "m4_prize"


class FertilizerRequest(BaseModel):
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    moisture: float = Field(ge=0, le=100)
    soil_type: str
    crop_type: str
    nitrogen: float = Field(ge=0)
    phosphorus: float = Field(ge=0)
    potassium: float = Field(ge=0)


class Et0Request(BaseModel):
    tmax: float = Field(ge=-20, le=60)
    tmin: float = Field(ge=-30, le=50)
    rain: float = Field(ge=0, le=2000)
    date: date
    latitude: float = Field(ge=-90, le=90)


class YieldRequest(BaseModel):
    crop: str
    area_ha: float = Field(gt=0, le=10000)
    season: str = ""
    soil_type: str = ""
    region: str = ""
    rainfall_mm: Optional[float] = Field(None, ge=0, le=6000)
    temp_c: Optional[float] = Field(None, ge=0, le=50)
    humidity_pct: Optional[float] = Field(None, ge=0, le=100)
    soil_ph: Optional[float] = Field(None, ge=3, le=10)
    soil_organic_carbon_pct: Optional[float] = Field(None, ge=0, le=10)
    soil_nitrogen_kg_ha: Optional[float] = Field(None, ge=0)
    irrigation_available: Optional[bool] = None
    fertilizer_kg_ha: Optional[float] = Field(None, ge=0, le=1000)
    previous_year_yield_q_ha: Optional[float] = Field(None, ge=0, le=1000)
    truck_capacity_q: float = Field(100, gt=0, le=500)
    truck_rate_per_km: float = Field(30, ge=0, le=10000)
    market_fee_pct: float = Field(1, ge=0, le=100)
    handling_cost_per_q: float = Field(10, ge=0, le=10000)


def get_model():
    global _model
    if _model is None:
        onnx = MODEL_DIR / "effnet_b0.onnx"
        if not onnx.exists():
            raise HTTPException(503, "Model file missing. Put effnet_b0.onnx in backend/models/ (see README).")
        _model = DiseaseModel(onnx, MODEL_DIR / "classes.json")
    return _model


def _load_joblib(path):
    import joblib
    if not path.exists():
        raise HTTPException(503, f"Trained model is missing: {path.name}. Train the module model first.")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise HTTPException(503, f"Could not load {path.name}; check the installed scikit-learn version.") from exc


def _load_fertilizer():
    global _fertilizer_bundle
    if _fertilizer_bundle is None:
        _fertilizer_bundle = _load_joblib(M2_DIR / "m2_fertilizer.joblib")
    return _fertilizer_bundle


def _load_et0():
    global _et0_bundle
    if _et0_bundle is None:
        _et0_bundle = _load_joblib(M2_DIR / "m2_et0.joblib")
    return _et0_bundle


def _load_yield():
    global _yield_bundle
    if _yield_bundle is None:
        _yield_bundle = _load_joblib(M4_DIR / "yield_model.pkl")
    return _yield_bundle


def guidelines():
    p = HERE / "guidelines.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@app.get("/api/health")
def health():
    return {"status": "ok", "model_file": (MODEL_DIR / "effnet_b0.onnx").exists()}


@app.get("/api/modules")
def modules():
    return [{"id": "m1", "name": "Crop & variety", "ready": True},
            {"id": "m2", "name": "Nutrient & water", "ready": True},
            {"id": "m3", "name": "Disease & pest alert", "ready": True},
            {"id": "m4", "name": "Yield & market", "ready": True},
            {"id": "farmer", "name": "Farmer profile", "ready": True}]


def _weather_for_coordinates(latitude: float, longitude: float, place: str = ""):
    import requests
    try:
        response = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": latitude, "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "forecast_days": 1, "timezone": "auto",
        }, timeout=12)
        response.raise_for_status()
        data = response.json()
        current = data.get("current", {})
        daily = data.get("daily", {})
        rainfall = (daily.get("precipitation_sum") or [None])[0]
        temperature = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")
        if temperature is None or humidity is None or rainfall is None:
            raise ValueError("Weather response did not include all required values.")
        return {"temperature": temperature, "humidity": humidity, "rainfall": rainfall,
                "tmax": (daily.get("temperature_2m_max") or [None])[0],
                "tmin": (daily.get("temperature_2m_min") or [None])[0],
                "date": (daily.get("time") or [None])[0], "latitude": latitude,
                "place": place or f"{latitude:.3f}, {longitude:.3f}",
                "rainfall_period": "today's forecast", "source": "Open-Meteo"}
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise HTTPException(502, "Could not retrieve complete weather data right now. Enter the values manually or try again later.") from exc


def _m2_weather_for_coordinates(latitude: float, longitude: float, place: str = ""):
    import requests
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(422, "Latitude or longitude is outside the valid range.")
    try:
        response = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": latitude, "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "forecast_days": 1, "timezone": "auto",
        }, timeout=12)
        response.raise_for_status()
        data = response.json()
        current, daily = data.get("current", {}), data.get("daily", {})
        result = {
            "temperature": current.get("temperature_2m"),
            "humidity": current.get("relative_humidity_2m"),
            "tmax": (daily.get("temperature_2m_max") or [None])[0],
            "tmin": (daily.get("temperature_2m_min") or [None])[0],
            "rainfall": (daily.get("precipitation_sum") or [None])[0],
            "date": (daily.get("time") or [None])[0],
            "latitude": latitude,
            "place": place or f"{latitude:.3f}, {longitude:.3f}",
            "source": "Open-Meteo",
        }
        if any(result[key] is None for key in ("temperature", "humidity", "tmax", "tmin", "rainfall", "date")):
            raise ValueError("Weather response did not include all required values.")
        return result
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise HTTPException(502, "Could not retrieve complete weather data right now. Try again or enter the values manually.") from exc


@app.get("/api/m2/weather/current")
def m2_weather_current(latitude: float, longitude: float):
    return _m2_weather_for_coordinates(latitude, longitude)


@app.get("/api/m2/weather/location")
def m2_weather_location(location: str):
    import requests
    location = location.strip()
    if not location or len(location) > 120:
        raise HTTPException(422, "Enter a place name up to 120 characters.")
    try:
        response = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                                params={"name": location, "count": 1, "language": "en", "format": "json"}, timeout=12)
        response.raise_for_status()
        matches = response.json().get("results", [])
        if not matches:
            raise HTTPException(404, "No matching place found. Try a nearby city or district.")
        match = matches[0]
        place = ", ".join(str(value) for value in (match.get("name"), match.get("admin1"), match.get("country")) if value)
        return _m2_weather_for_coordinates(float(match["latitude"]), float(match["longitude"]), place)
    except HTTPException:
        raise
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise HTTPException(502, "Could not look up weather for that place right now. Try again later.") from exc


@app.get("/api/m1/weather/current")
def m1_weather_current(latitude: float, longitude: float):
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(422, "Latitude or longitude is outside the valid range.")
    return _weather_for_coordinates(latitude, longitude)


@app.get("/api/m1/weather/location")
def m1_weather_location(location: str):
    import requests
    location = location.strip()
    if not location or len(location) > 120:
        raise HTTPException(422, "Enter a place name up to 120 characters.")
    try:
        response = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                                params={"name": location, "count": 1, "language": "en", "format": "json"}, timeout=12)
        response.raise_for_status()
        matches = response.json().get("results", [])
        if not matches:
            raise HTTPException(404, "No matching place found. Try a nearby city or district.")
        match = matches[0]
        place = ", ".join(str(value) for value in (match.get("name"), match.get("admin1"), match.get("country") ) if value)
        return _weather_for_coordinates(float(match["latitude"]), float(match["longitude"]), place)
    except HTTPException:
        raise
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise HTTPException(502, "Could not look up weather for that place right now. Enter the values manually or try again later.") from exc


@app.get("/api/m2/options")
def m2_options():
    bundle = _load_fertilizer()
    encoder = bundle["pipeline"].named_steps["pre"].named_transformers_["cat"]
    return {"fertilizers": [str(c) for c in bundle["classes"]],
            "crops": sorted(map(str, encoder.categories_[1])),
            "soil_types": sorted(map(str, encoder.categories_[0])),
            "et0_model": _load_et0()["name"]}


@app.post("/api/m2/fertilizer")
def fertilizer_predict(data: FertilizerRequest):
    import pandas as pd
    bundle = _load_fertilizer()
    x = pd.DataFrame([{
        "Temperature": data.temperature, "Humidity": data.humidity, "Moisture": data.moisture,
        "Nitrogen": data.nitrogen, "Phosphorous": data.phosphorus, "Potassium": data.potassium,
        "Soil Type": data.soil_type, "Crop Type": data.crop_type,
    }], columns=bundle["features"])
    pipeline = bundle["pipeline"]
    pred = str(pipeline.predict(x)[0])
    confidence = None
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(x)[0]
        confidence = round(float(max(probabilities)), 4)
    return {"fertilizer": pred, "confidence": confidence,
            "note": "This model selects a fertilizer type. It does not calculate an application rate."}


@app.post("/api/m2/et0")
def et0_predict(data: Et0Request):
    import pandas as pd
    model_bundle = _load_et0()
    m2_script = PROJECT_DIR / "m2_training"
    sys.path.insert(0, str(m2_script))
    try:
        import train_m2_et0
        row = pd.DataFrame([{"date": data.date.isoformat(), "tmax": data.tmax, "tmin": data.tmin,
                             "rain": data.rain, "lat": data.latitude}])
        features = train_m2_et0.features(row)
    finally:
        if sys.path and sys.path[0] == str(m2_script):
            sys.path.pop(0)
    return {"et0_mm_day": round(float(model_bundle["model"].predict(features[model_bundle["columns"]])[0]), 2),
            "model": model_bundle["name"],
            "note": "ET0 is reference evapotranspiration, not a complete irrigation schedule. Crop stage, soil and effective rainfall also affect irrigation needs."}


@app.get("/api/m4/options")
def m4_options():
    bundle = _load_yield()
    return {"categories": bundle["categories"], "defaults": bundle["defaults"],
            "numeric": bundle["numeric"], "categorical": bundle["categorical"],
            "is_synthetic": bundle["is_synthetic"], "metrics": bundle["metrics"],
            "split": bundle["split"], "interval_coverage_test": bundle["interval_coverage_test"]}


@app.post("/api/m4/estimate")
def yield_estimate(data: YieldRequest):
    import pandas as pd
    m4_dir = str(M4_DIR)
    sys.path.insert(0, m4_dir)
    try:
        from yield_utils import predict_yield
        bundle = _load_yield()
        if "crop" in bundle["categories"] and data.crop not in bundle["categories"]["crop"]:
            raise HTTPException(422, "Choose a crop available in the trained yield model.")
        inputs = data.dict(exclude={"area_ha", "truck_capacity_q", "truck_rate_per_km", "market_fee_pct", "handling_cost_per_q"})
        inputs["irrigation_available"] = (int(data.irrigation_available) if data.irrigation_available is not None else None)
        for key in bundle["categorical"]:
            if not inputs.get(key):
                choices = bundle["categories"].get(key, [])
                inputs[key] = choices[0] if choices else "Unknown"
        defaults = bundle["defaults"].get(data.crop, {})
        for key in bundle["numeric"]:
            if inputs.get(key) is None:
                inputs[key] = defaults.get(key)
        result = predict_yield(bundle, inputs, data.area_ha)
        market_path = M4_DIR / "mandi_prices_demo.csv"
        markets = pd.read_csv(market_path)
        crop_markets = markets[markets["crop"].astype(str).str.casefold() == data.crop.casefold()]
        if crop_markets.empty:
            raise HTTPException(422, "No bundled market prices are available for this crop.")
        m4_net = __import__("netreturn")
        ranked = m4_net.compute_net_returns(crop_markets, result["production_q"],
            truck_capacity_q=data.truck_capacity_q, truck_rate_per_km=data.truck_rate_per_km,
            default_fee_pct=data.market_fee_pct, default_handling_per_q=data.handling_cost_per_q)
        result["markets"] = ranked[["rank", "market", "price_per_quintal", "distance_km", "gross_revenue", "transport_cost", "other_costs", "net_return", "net_per_quintal"]].round(2).to_dict("records")
        result["best_market_summary"] = m4_net.summarise(ranked)
        result["is_synthetic"] = bundle["is_synthetic"]
        result["market_prices_demo"] = True
        result["interval_coverage_test"] = bundle["interval_coverage_test"]
        return result
    finally:
        if sys.path and sys.path[0] == m4_dir:
            sys.path.pop(0)


@app.post("/api/m3/predict")
async def m3_predict(image: UploadFile = File(...), crop: str = Form(""),
                     temp: Optional[float] = Form(None), rh: Optional[float] = Form(None),
                     rain: Optional[float] = Form(None), lat: Optional[float] = Form(None),
                     lon: Optional[float] = Form(None)):
    data = await image.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB. Use a smaller photo.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "Image dimensions are too large. Use an image under 25 megapixels.")
        img.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
        img = img.convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "This file is not a readable image. Upload a JPG or PNG leaf photo.")
    m = get_model()
    try:
        probs = m.probs(img, crop or None)
    except ValueError as e:
        raise HTTPException(400, str(e))

    weather, note = None, None
    manual_weather = (temp, rh, rain)
    if any(value is not None for value in manual_weather) and not all(value is not None for value in manual_weather):
        raise HTTPException(422, "Enter temperature, humidity and rain together, or leave all three blank.")
    if all(value is not None for value in manual_weather):
        if not (-10 <= temp <= 60 and 0 <= rh <= 100 and 0 <= rain <= 5000):
            raise HTTPException(422, "Weather values are outside the supported range.")
        weather = dict(temp_mean=temp, rh_mean=rh, rain_7d=rain, source="entered by you")
    elif lat is not None and lon is not None:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HTTPException(422, "Latitude or longitude is outside the valid range.")
        try:
            weather = {**last7_weather(lat, lon), "source": "Open-Meteo, last 7 days"}
        except Exception:
            note = "Weather could not be fetched. Enter it manually or try again."
    elif (lat is None) != (lon is None):
        raise HTTPException(422, "Enter both latitude and longitude, or leave both blank.")

    if weather:
        res = fuse(probs, m.classes, weather)
    else:
        i = max(range(len(probs)), key=probs.__getitem__)
        cls = m.classes[i]
        res = dict(prediction=cls, confidence=round(probs[i], 4), crop=cls.split("___")[0],
                   disease=None if cls.endswith("healthy") else cls.split("___")[1],
                   weather_risk=None, progression_risk=None, risk_level=None,
                   alert=note or "Add weather to get a risk level.")
    top = sorted(range(len(probs)), key=lambda i: -probs[i])[:3]
    res.update(top_k=[[m.classes[i], round(probs[i], 4)] for i in top], weather=weather,
               severity=lesion_severity(img), status="ok")
    if res["confidence"] < CONF_THRESHOLD:
        res.update(status="uncertain", alert="Not sure about this photo. Retake it in daylight with one leaf filling the frame, or ask an agriculture officer.")
    g = guidelines().get(res["prediction"])
    res["guideline"] = g if g and g.get("summary") else None
    return res


@app.post("/api/farmers", status_code=201)
async def create_farmer(name: str = Form(...), phone: str = Form(...), village: str = Form(...),
                        district: str = Form(...), state: str = Form(...), land_acres: str = Form(...),
                        crops: str = Form(...), email: str = Form(""), postal_code: str = Form(""),
                        soil_type: str = Form(""), soil_n: str = Form(""), soil_p: str = Form(""),
                        soil_k: str = Form(""), soil_ph: str = Form(""),
                        latitude: str = Form(""), longitude: str = Form(""),
                        irrigation: str = Form(""), soil_notes: str = Form(""),
                        profile_photo: Optional[UploadFile] = File(None),
                        files: list[UploadFile] = File(default=[])):
    fields = locals()
    return await save_profile(fields, files, profile_photo)


@app.get("/api/farmers/{farmer_id}")
def farmer_profile(farmer_id: str):
    if not farmer_id.startswith("AG-") or len(farmer_id) != 23:
        raise HTTPException(404, "Farmer ID not found.")
    return get_profile(farmer_id)


@app.get("/api/farmers/{farmer_id}/files/{file_id}")
def farmer_file(farmer_id: str, file_id: int):
    if not farmer_id.startswith("AG-") or len(farmer_id) != 23:
        raise HTTPException(404, "File not found.")
    from farmer_store import UPLOAD_DIR
    row = get_file(farmer_id, file_id)
    if row is None:
        raise HTTPException(404, "File not found.")
    path = UPLOAD_DIR / farmer_id / row["stored_name"]
    if not path.is_file():
        raise HTTPException(404, "File is unavailable.")
    return FileResponse(path, media_type=row["content_type"], filename=row["original_name"], content_disposition_type="attachment")


@app.get("/api/farmers/{farmer_id}/photo")
def farmer_photo(farmer_id: str):
    if not farmer_id.startswith("AG-") or len(farmer_id) != 23:
        raise HTTPException(404, "Photo not found.")
    from farmer_store import UPLOAD_DIR
    row = get_file(farmer_id, None, profile_photo=True)
    if row is None:
        raise HTTPException(404, "Profile photo not found.")
    path = UPLOAD_DIR / farmer_id / row["stored_name"]
    if not path.is_file():
        raise HTTPException(404, "Photo is unavailable.")
    return FileResponse(path, media_type=row["content_type"], content_disposition_type="inline")


@app.post("/api/m1/recommend")
def crop_recommend(n: float = Form(...), p: float = Form(...), k: float = Form(...),
                   ph: float = Form(...), temperature: float = Form(...),
                   humidity: float = Form(...), rainfall: float = Form(...)):
    crop_dir = HERE.parents[1] / "m1_crop"
    sys.path.insert(0, str(crop_dir))
    try:
        import recommend as crop_recommender
        return crop_recommender.recommend({"N": n, "P": p, "K": k, "ph": ph,
                                           "temperature": temperature, "humidity": humidity,
                                           "rainfall": rainfall})
    except FileNotFoundError:
        raise HTTPException(503, "Crop model files are missing. Train Module 1 first.")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        if sys.path and sys.path[0] == str(crop_dir):
            sys.path.pop(0)


app.mount("/", StaticFiles(directory=HERE.parent / "frontend", html=True), name="web")
