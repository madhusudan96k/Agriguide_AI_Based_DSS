# AgriGuide

AgriGuide contains a FastAPI website, a soil and weather based crop recommender, and a
leaf disease classifier with provisional weather risk rules. See the module guides:

- [Website and Farmer Profile](agriguide_web/README.md)
- [Module 1: crop recommendation](m1_crop/README.md)
- [Module 3: disease and pest warning](m3_disease/README.md)

To start the website from Windows PowerShell:

```powershell
cd agriguide_web
python -m pip install -r requirements.txt
cd backend
python -m uvicorn main:app --reload --port 8000
```

Then open `http://127.0.0.1:8000`. The local Farmer Profile database and uploads are
created under `agriguide_web/backend/data/` on first start. Modules 2 and 4 are previews.

To install test and smoke-check dependencies, run `python -m pip install -r requirements-dev.txt`
from the project root after installing the website and module requirements.
