"""SYNTHETIC PaySim-style data for testing the pipeline (not real). 
Use the real PaySim CSV from Kaggle for actual results."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 200_000
types = rng.choice(["PAYMENT","TRANSFER","CASH_OUT","DEBIT","CASH_IN"], n, p=[.35,.08,.35,.01,.21])
amount = rng.lognormal(9, 1.5, n)
old_o = rng.lognormal(10, 2, n)
fraud = ((np.isin(types, ["TRANSFER","CASH_OUT"])) & (rng.random(n) < 0.012)).astype(int)
amount = np.where(fraud == 1, old_o * rng.uniform(.8, 1.0, n), amount)  # fraud drains account
new_o = np.where(fraud == 1, 0, (old_o - amount).clip(0))
df = pd.DataFrame({
    "step": rng.integers(1, 744, n), "type": types, "amount": amount,
    "nameOrig": [f"C{i}" for i in rng.integers(0, 60_000, n)],
    "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
    "nameDest": [f"M{i}" for i in rng.integers(0, 50_000, n)],
    "oldbalanceDest": rng.lognormal(9, 2, n), "newbalanceDest": rng.lognormal(9, 2, n),
    "isFraud": fraud,
})
df.to_csv("paysim_sample.csv", index=False)
print(df.shape, df.isFraud.mean())
