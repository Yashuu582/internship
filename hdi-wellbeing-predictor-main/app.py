"""
Epic 8: Building the Flask Web Application
--------------------------------------------
A small Flask app that loads the trained model and lets a user enter a
country's development indicators to get a predicted HDI category
(Very High / High / Medium / Low), matching the three scenarios in the
project description.
"""

import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

model = joblib.load("model/hdi_model.pkl")
scaler = joblib.load("model/scaler.pkl")
label_encoder = joblib.load("model/label_encoder.pkl")

TIER_INFO = {
    "Very High": {
        "color": "#1b7f4c",
        "message": "This country ranks among the most developed nations, with strong "
                    "outcomes across health, education, and income.",
    },
    "High": {
        "color": "#2e86c1",
        "message": "This country shows solid development, with room to grow further "
                    "in one or more dimensions.",
    },
    "Medium": {
        "color": "#e0a800",
        "message": "This country is developing, with meaningful gaps in healthcare, "
                    "education, or income that could be targeted for improvement.",
    },
    "Low": {
        "color": "#c0392b",
        "message": "This country faces significant development challenges and may "
                    "benefit from prioritized investment and policy intervention.",
    },
}


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        life_expectancy = float(request.form["life_expectancy"])
        mean_years_schooling = float(request.form["mean_years_schooling"])
        expected_years_schooling = float(request.form["expected_years_schooling"])
        gni_per_capita = float(request.form["gni_per_capita"])
    except (KeyError, ValueError):
        return render_template("index.html", error="Please enter valid numeric values for all fields.")

    features = np.array([[life_expectancy, mean_years_schooling,
                           expected_years_schooling, gni_per_capita]])
    features_scaled = scaler.transform(features)

    pred_encoded = model.predict(features_scaled)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]
    probabilities = model.predict_proba(features_scaled)[0]
    confidence = round(max(probabilities) * 100, 2)

    tier = TIER_INFO[pred_label]

    return render_template(
        "result.html",
        prediction=pred_label,
        confidence=confidence,
        color=tier["color"],
        message=tier["message"],
        inputs={
            "Life expectancy": f"{life_expectancy} years",
            "Mean years of schooling": f"{mean_years_schooling} years",
            "Expected years of schooling": f"{expected_years_schooling} years",
            "GNI per capita (PPP $)": f"{gni_per_capita:,.0f}",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
