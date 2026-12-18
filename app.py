"""Flask app serving a pickled scikit-learn LogisticRegression model.

Run locally:   python app.py
Run on Render: gunicorn app:app --bind 0.0.0.0:$PORT
"""
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistict_regression.pkl")

# Labels for the two classes. Change these to match what your target means.
LABEL_POSITIVE = "At Risk"     # class 1
LABEL_NEGATIVE = "On Track"    # class 0

app = Flask(__name__)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)

# Form fields (the gender dummy columns are built from one dropdown).
NUMERIC_FIELDS = [
    "scholarship", "high_school_gpa", "admission_score", "attendance_pct",
    "study_hours_week", "part_time_job_hours", "lms_logins_week",
    "stress_index", "sem1_gpa", "sem1_credits_passed_pct", "sem2_gpa",
    "final_gpa",
]


def build_row(data: dict) -> pd.DataFrame:
    row = {name: float(data[name]) for name in NUMERIC_FIELDS}
    gender = data.get("gender", "Female")
    row["gender_Male"] = 1.0 if gender == "Male" else 0.0
    row["gender_Non-binary"] = 1.0 if gender == "Non-binary" else 0.0
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        X = build_row(data)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify(error=f"Invalid or missing input: {exc}"), 400

    proba = model.predict_proba(X)[0]
    positive_prob = float(proba[list(model.classes_).index(1)])
    label = LABEL_POSITIVE if positive_prob >= 0.5 else LABEL_NEGATIVE
    return jsonify(
        prediction=int(positive_prob >= 0.5),
        label=label,
        probability=round(positive_prob * 100, 2),
        confidence=round(max(positive_prob, 1 - positive_prob) * 100, 2),
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
