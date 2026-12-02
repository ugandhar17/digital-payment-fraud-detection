import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score
)

from generate_sample_data import *

os.makedirs("artifacts", exist_ok=True)

data = pd.read_csv("creditcard_demo_synthetic.csv")

features = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

X = data[features]
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1500
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("Classification Report:")
print(classification_report(y_test, predictions))

print("ROC-AUC:", roc_auc_score(y_test, probabilities))
print("Average Precision:", average_precision_score(y_test, probabilities))

joblib.dump(model, "artifacts/fraud_model.joblib")

print("Model saved successfully!")