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
_Add your real metrics here after running on the real dataset. (The `generate_synthetic_data.py` script only exists so the code can be tested; its numbers are not results.)_

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
