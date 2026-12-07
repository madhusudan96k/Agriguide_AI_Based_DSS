from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "plantvillage"      # class folders like Tomato___Late_blight
PROCESSED_DIR = ROOT / "data" / "processed"           # train/ val/ test/ created by prepare_data.py
OUTPUT_DIR = ROOT / "outputs"
GUIDELINES_DIR = ROOT / "data" / "guidelines"          # ICAR / university PDFs
CHROMA_DIR = ROOT / "data" / "chroma"

# PlantVillage has no cotton and only "Soybean___healthy", so cotton/soybean disease
# classes must come from PlantDoc or your own field photos.
SELECTED_CROPS = ["Tomato", "Potato", "Grape", "Corn_(maize)"]

SEED = 42
