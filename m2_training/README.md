# Module 2 training scripts

Install (works on a laptop, no PyTorch needed):  pip install pandas scikit-learn joblib requests

1. Fertilizer model (which fertilizer):
   python train_m2_fertilizer.py --csv "Fertilizer Prediction.csv" --out outputs/m2
2. Water-demand model (daily ET0 from temperature, rain, date, latitude; needs internet once):
   python train_m2_et0.py --fetch --start 2019-01-01 --end 2025-12-31 --out outputs/m2

Outputs: model_comparison.csv / et0_comparison.csv (tables for your thesis), metrics json, and a saved model (.joblib).
The scripts were dry-run on FAKE data only. Real results will differ: run them on the real data.
