import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    brier_score_loss, balanced_accuracy_score,
    confusion_matrix, precision_recall_curve,
    roc_curve, classification_report
)

DATA = "data/flights/processed/domestic_flights_2024_2025.parquet"
OUTPUT = "model/artifacts"

os.makedirs(OUTPUT, exist_ok=True)

print("Loading flight records...")

columns = [
    "Year", "Month", "DayOfWeek", "Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime",
    "Distance", "ArrDelay", "Cancelled", "Diverted"
]

df = pd.read_parquet(DATA, columns=columns)

df = df[
    (df["Cancelled"].fillna(0) == 0) &
    (df["Diverted"].fillna(0) == 0) &
    df["ArrDelay"].notna()
].copy()

df["Delayed"] = (df["ArrDelay"] >= 15).astype(int)
df["DepHour"] = df["CRSDepTime"] // 100
df["DepMinute"] = df["CRSDepTime"] % 100
df["ArrHour"] = df["CRSArrTime"] // 100

features = [
    "Reporting_Airline", "Origin", "Dest",
    "Month", "DayOfWeek", "DepHour",
    "DepMinute", "ArrHour", "Distance"
]

df = df.dropna(subset=features + ["Year"])

# Use 2024 for model development and 2025 as the holdout test year.
train_data = df[df["Year"] == 2024]
test_data = df[df["Year"] == 2025]

train_data = train_data.sample(
    n=min(200000, len(train_data)),
    random_state=42
)

test_data = test_data.sample(
    n=min(80000, len(test_data)),
    random_state=42
)

# Use a validation split from 2024 to select the classification threshold.
X = train_data[features]
y = train_data["Delayed"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test = test_data[features]
y_test = test_data["Delayed"]

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

categorical = ["Reporting_Airline", "Origin", "Dest"]

numerical = [
    "Month", "DayOfWeek", "DepHour",
    "DepMinute", "ArrHour", "Distance"
]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=50
    ), categorical),
    ("num", "passthrough", numerical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42
    ))
])

print("\nTraining the Random Forest model...")
model.fit(X_train, y_train)

# Select the threshold using validation data, not the 2025 test set.
val_prob = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_values.argmax()
best_threshold = float(thresholds[best_index])

print("\nSelected threshold:", round(best_threshold, 4))
print("Validation F1:", round(float(f1_values[best_index]), 4))

# Evaluate once on the separate 2025 test sample.
test_prob = model.predict_proba(X_test)[:, 1]
predictions = (test_prob >= best_threshold).astype(int)

metrics = {
    "threshold": best_threshold,
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(y_test, predictions, zero_division=0)),
    "recall": float(recall_score(y_test, predictions, zero_division=0)),
    "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, test_prob)),
    "pr_auc": float(average_precision_score(y_test, test_prob)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
    "brier_score": float(brier_score_loss(y_test, test_prob)),
    "test_records": int(len(y_test)),
    "training_records": int(len(y_train)),
    "delay_rate": float(y_test.mean()),
    "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    "classification_report": classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
}

fpr, tpr, _ = roc_curve(y_test, test_prob)

metrics["roc_curve"] = {
    "fpr": fpr.tolist()[::100],
    "tpr": tpr.tolist()[::100]
}

classifier = model.named_steps["classifier"]
encoder = model.named_steps["preprocessor"]

names = encoder.get_feature_names_out()
importance = classifier.feature_importances_

top = sorted(
    zip(names, importance),
    key=lambda x: x[1],
    reverse=True
)[:20]

metrics["feature_importance"] = [
    {"feature": str(name), "importance": float(value)}
    for name, value in top
]

joblib.dump(model, f"{OUTPUT}/flight_delay_model.joblib")

with open(f"{OUTPUT}/evaluation.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n========== 2025 TEST RESULTS ==========")

for key in [
    "accuracy", "precision", "recall", "f1_score",
    "roc_auc", "pr_auc", "balanced_accuracy", "brier_score"
]:
    print(f"{key}: {metrics[key]:.4f}")

print("\nConfusion matrix:")
print(metrics["confusion_matrix"])

print("\nTop 10 features:")
for item in metrics["feature_importance"][:10]:
    print(item)

print("\nSaved model and evaluation results.")
