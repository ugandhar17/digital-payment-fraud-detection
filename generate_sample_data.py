import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=12000,
    n_features=30,
    n_informative=12,
    n_redundant=8,
    weights=[0.985, 0.015],
    random_state=42
)

columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

df = pd.DataFrame(X, columns=columns)

rng = np.random.default_rng(42)
df["Time"] = rng.integers(0, 172800, size=len(df))
df["Amount"] = np.clip(
    np.exp(df["Amount"] * 0.8 + 3), 1, 25000
).round(2)

df["Class"] = y

df.to_csv("creditcard_demo_synthetic.csv", index=False)

print("Synthetic dataset created successfully!")