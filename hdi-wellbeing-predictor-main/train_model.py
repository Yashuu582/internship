"""
Epic 4: Data Preprocessing and Label Encoding
Epic 5: Dividing the Model into Train and Test Data
Epic 6: Fitting the Model
Epic 7: Saving the Model
-----------------------------------------------------
Trains a classifier that predicts the HDI category (Very High / High /
Medium / Low) of a country from its four raw development indicators:
life expectancy, mean years of schooling, expected years of schooling,
and GNI per capita.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------
# Epic 3 recap: load the dataset produced by generate_dataset.py
# ---------------------------------------------------------------------
df = pd.read_csv("data/hdi_dataset.csv")
print("Dataset shape:", df.shape)
print(df.isnull().sum())

FEATURES = [
    "life_expectancy",
    "mean_years_schooling",
    "expected_years_schooling",
    "gni_per_capita",
]
TARGET = "hdi_category"

X = df[FEATURES].copy()
y = df[TARGET].copy()

# ---------------------------------------------------------------------
# Epic 4: Data Preprocessing and Label Encoding
# ---------------------------------------------------------------------
label_encoder = LabelEncoder()
# Fix the class order so it always maps Low < Medium < High < Very High
label_encoder.classes_ = np.array(["Low", "Medium", "High", "Very High"])
y_encoded = label_encoder.transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------------------
# Epic 5: Dividing the Model into Train and Test Data
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Train size: {X_train.shape[0]}  Test size: {X_test.shape[0]}")

# ---------------------------------------------------------------------
# Epic 6: Fitting the Model
# ---------------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    class_weight="balanced",
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}\n")
print("Classification Report:\n", classification_report(
    y_test, y_pred, target_names=label_encoder.classes_
))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

feat_importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature Importances:\n", feat_importance)

# ---------------------------------------------------------------------
# Epic 7: Saving the Model
# ---------------------------------------------------------------------
joblib.dump(model, "model/hdi_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(label_encoder, "model/label_encoder.pkl")
print("\nSaved model/hdi_model.pkl, model/scaler.pkl, model/label_encoder.pkl")
