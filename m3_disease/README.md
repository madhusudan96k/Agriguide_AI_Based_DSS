# AgriGuide Module 3: Disease & Pest Early Warning

Pipeline: leaf photo -> CNN (PyTorch) -> disease probabilities -> fuse with 7-day weather risk
-> progression-risk score + alert -> management advice retrieved ONLY from verified guideline PDFs.

## Setup
    pip install -r requirements.txt

## Run order
1. Put PlantVillage class folders in `data/raw/plantvillage/` (e.g. `Tomato___Late_blight/`).
2. `python prepare_data.py`                      leak-free group split -> data/processed/{train,val,test}
3. `python train_cnn.py --arch resnet50`         saves outputs/cnn/best.pt (use a GPU, e.g. Colab/Kaggle)
4. `python evaluate_cnn.py --ckpt outputs/cnn/best.pt --data data/processed/test --out outputs/eval_pv`
5. Put PlantDoc / your field photos in class folders and repeat step 4 -> measures the lab-to-field drop.
6. `python weather_fetch.py --photos data/raw/field_photos --out data/processed/field_meta.csv`
7. `python fusion_experiment.py --probs outputs/eval_field/probs.csv --meta data/processed/field_meta.csv`
8. Add guideline PDFs to `data/guidelines/`, then `python guidelines_rag.py index`
9. `python predict.py --image leaf.jpg --ckpt outputs/cnn/best.pt --temp 18 --rh 92 --rain 35 --guidelines`

## Tests (no GPU or data needed)
Install `pytest` from the project root with `python -m pip install -r requirements-dev.txt`, then run:
    python -m pytest tests -q

## Things to be honest about in the thesis
- PlantVillage has no weather. Experiment 2 needs REAL field photos with date + GPS (EXIF), matched to real weather.
- Weather rules in `weather_risk.py` are starter values: replace with ICAR/university figures and cite them.
- `lesion_severity` in `predict.py` is a placeholder heuristic: calibrate against expert-scored images.
- PlantVillage lacks cotton and has only healthy soybean: use PlantDoc / own photos for those.
