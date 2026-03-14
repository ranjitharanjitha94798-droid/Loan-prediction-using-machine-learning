"""Flask app for Loan Prediction."""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder="static", static_url_path="")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

try:
    model = joblib.load(os.path.join(MODEL_DIR, "loan_model.joblib"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    print(f"Loaded loan model. Features: {feature_columns}")
except FileNotFoundError:
    print("ERROR: Model files not found. Run 'python train_model.py' first.")
    sys.exit(1)


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/<path:path>")
def static_files(path):
    return send_from_directory("static", path)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No JSON data provided"}), 400

    try:
        full_name = data.get("full_name", "Applicant")
        gender = 1 if data["gender"] == "Male" else 0
        married = 1 if data["married"] == "Yes" else 0
        dependents = int(data["dependents"].replace("+", "")) if isinstance(data["dependents"], str) else int(data["dependents"])
        education = 1 if data["education"] == "Graduate" else 0
        self_employed = 1 if data["self_employed"] == "Yes" else 0
        applicant_income = float(data["applicant_income"])
        coapplicant_income = float(data["coapplicant_income"])
        loan_amount = float(data["loan_amount"])
        loan_term = float(data["loan_term"])
        credit_history = float(data["credit_history"])
        property_area = data["property_area"]
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"success": False, "error": f"Invalid input: {e}"}), 400

    row = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area_Rural": 1 if property_area == "Rural" else 0,
        "Property_Area_Semiurban": 1 if property_area == "Semiurban" else 0,
        "Property_Area_Urban": 1 if property_area == "Urban" else 0,
    }

    df_input = pd.DataFrame([row])[feature_columns]
    X = df_input.values

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = round(float(probabilities.max()) * 100, 1)

    # Identify key factors for explanation
    factors = []
    if credit_history == 1:
        factors.append("Good credit history")
    else:
        factors.append("No credit history")
    total_income = applicant_income + coapplicant_income
    if total_income > 0 and loan_amount > 0:
        emi_ratio = (loan_amount * 1000) / (total_income * 12)
        if emi_ratio < 0.3:
            factors.append("Healthy income-to-loan ratio")
        elif emi_ratio > 0.8:
            factors.append("High loan relative to income")
    if education == 1:
        factors.append("Graduate education")
    if property_area == "Semiurban":
        factors.append("Semiurban property area")

    return jsonify({
        "success": True,
        "approved": bool(prediction == 1),
        "confidence": confidence,
        "applicant_name": full_name,
        "factors": factors,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5003)
