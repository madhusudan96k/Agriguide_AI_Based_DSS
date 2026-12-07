from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "Crop_recommendation.csv"   # download from Kaggle (see README)
VARIETIES_CSV = ROOT / "data" / "varieties.csv"
OUT = ROOT / "outputs"

SOIL = ["N", "P", "K", "ph"]
WEATHER = ["temperature", "humidity", "rainfall"]
FEATURES = SOIL + WEATHER
LABEL = "label"
SEED = 42
