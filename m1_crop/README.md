# AgriGuide Module 1: Crop recommendation

Input: soil test (N, P, K, pH) + weather (temperature, humidity, rainfall).
Output: top crops with a match score and a plain "why" (is each input in the usual range for that crop?).
Runs on a laptop: the dataset has only 2,200 rows and no GPU is needed.

## Steps (Windows, from the project root `agri`, venv active)
1. Download the dataset from Kaggle (free account):
   https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
   Unzip it and copy `Crop_recommendation.csv` into `m1_crop\data\`.
2. `pip install -r requirements.txt`   (inside m1_crop)
3. `python train.py`                   trains 3 models, picks the best on validation, tests once
4. `python experiment_features.py`     soil only vs weather only vs soil+weather
5. `python explain.py`                 which inputs matter most
6. `python recommend.py --N 90 --P 42 --K 43 --ph 6.5 --temperature 25 --humidity 80 --rainfall 200`

Optional: `python train.py --exclude apple coffee jute` removes crops that do not suit your region
(agree the list with your guide). Run `python tests/test_pipeline.py` to check the code (synthetic data).

## Honest limits
- The Kaggle data is a curated, balanced set (100 rows per crop, 22 crops). Published studies commonly report
  very high accuracy on it, so a high score here does not prove the system works on real farms.
- It has no season, market or water-availability logic yet, and the varieties table is empty:
  fill `data/varieties.csv` from ICAR / state university sources (columns are in the header).
- The match score is not a probability of success.
