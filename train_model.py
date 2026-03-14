"""Train a Gradient Boosting model on the real loan prediction dataset.

Dataset source: https://github.com/prasertcbs/basic-dataset
(Analytics Vidhya Loan Prediction dataset)
"""

import os
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import joblib

DATA_FILE = "data_raw.csv"

print(f"Loading dataset from {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)
print(f"Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Target variable
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

# Handle missing values
df["Gender"] = df["Gender"].fillna("Male")
df["Married"] = df["Married"].fillna("Yes")
df["Dependents"] = df["Dependents"].fillna("0")
df["Self_Employed"] = df["Self_Employed"].fillna("No")
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
df["Credit_History"] = df["Credit_History"].fillna(1.0)

# Encode categorical variables
df["Dependents"] = df["Dependents"].replace("3+", "3").astype(int)
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})

# One-hot encode Property_Area
df = pd.get_dummies(df, columns=["Property_Area"])

# Features
feature_columns = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History",
    "Property_Area_Rural", "Property_Area_Semiurban", "Property_Area_Urban"
]

X = df[feature_columns]
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
model.fit(X_train, y_train)

train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)
print(f"Training accuracy: {train_acc:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Approval rate in data: {y.mean():.1%}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/loan_model.joblib")
joblib.dump(feature_columns, "models/feature_columns.joblib")
print(f"Feature columns: {feature_columns}")
print("Saved model to models/loan_model.joblib")
