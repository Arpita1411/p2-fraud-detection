# Credit Card / Mobile-Money Fraud Detection

XGBoost fraud classifier on the PaySim dataset with SMOTE, ROC/PR-AUC evaluation and SHAP explanations.

## Data
Download PaySim from https://www.kaggle.com/datasets/ealaxi/paysim1 and pass the CSV path to the script. A synthetic sample generator is included for testing.

## Run
```bash
pip install -r requirements.txt
python train.py path/to/PaySim.csv
```

## Results
**Status:** The full pipeline runs end to end and is tested on a synthetic dataset (made by `generate_synthetic_data.py`), so the numbers from that run are not reported here. Results on the real PaySim dataset will be added here; `run_on_colab.ipynb` reproduces them.

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
