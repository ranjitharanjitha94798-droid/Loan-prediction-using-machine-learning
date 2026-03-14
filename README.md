# Loan Approval Prediction

A machine learning web app that predicts whether a loan application will be approved or rejected based on applicant demographics and financial details, using a Gradient Boosting classifier trained on real loan data.

## How It Works

1. **Model Training** (`train_model.py`): Loads a real loan dataset (614 applications), handles missing values, encodes categorical features, and trains a Gradient Boosting classifier with 80/20 train-test split.

2. **Prediction** (`app.py`):
   - User enters applicant details: income, loan amount, credit history, education, etc.
   - The model predicts approval/rejection with a confidence percentage.
   - Key decision factors are returned (credit history, income-to-loan ratio, education, property area).

3. **Frontend** (`static/`): Web UI with a detailed form matching the real dataset fields, color-coded results (green=approved, red=rejected), and an explanation of key factors.

## Dataset

**Analytics Vidhya Loan Prediction Dataset** — [github.com/prasertcbs/basic-dataset](https://github.com/prasertcbs/basic-dataset)

- 614 real loan applications
- 12 features: Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area
- Target: Loan_Status (Y=Approved / N=Rejected)
- Approval rate in data: 68.7%
- 5-fold cross-validation accuracy: **75.4%**

**Top Features by Importance:**

| Feature          | Importance |
|------------------|------------|
| Credit History   | 37.6%      |
| Applicant Income | 20.7%      |
| Loan Amount      | 15.3%      |
| Coapplicant Income | 9.4%    |
| Loan Term        | 5.1%       |

## Tech Stack

| Component       | Technology                              |
|-----------------|-----------------------------------------|
| Backend         | Flask (Python)                          |
| ML Algorithm    | Gradient Boosting (100 estimators)      |
| Libraries       | scikit-learn, pandas, numpy, joblib     |
| Frontend        | HTML, CSS, JavaScript                   |
| Auth            | localStorage (client-side)              |

## Project Structure

```
LoanPrediction/
  app.py              # Flask server + /api/predict endpoint
  train_model.py      # Trains Gradient Boosting on loan dataset
  requirements.txt    # Python dependencies
  data_raw.csv        # Raw loan application dataset
  models/
    loan_model.joblib      # Trained Gradient Boosting model
    feature_columns.joblib # Feature column names for consistent encoding
  static/
    index.html        # Login page
    register.html     # Registration page
    dashboard.html    # Prediction form + results
    auth.js           # Client-side authentication
    style.css         # Styling
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (run once)
python train_model.py

# 3. Start the server
python app.py
```

Open **http://localhost:5003** in your browser. Register, log in, and predict loan approvals.

## API

**POST** `/api/predict`

```json
// Request
{
  "full_name": "John Doe",
  "gender": "Male",
  "married": "Yes",
  "dependents": "1",
  "education": "Graduate",
  "self_employed": "No",
  "applicant_income": 8000,
  "coapplicant_income": 2000,
  "loan_amount": 150,
  "loan_term": 360,
  "credit_history": 1,
  "property_area": "Semiurban"
}

// Response
{
  "success": true,
  "approved": true,
  "confidence": 94.7,
  "applicant_name": "John Doe",
  "factors": [
    "Good credit history",
    "Healthy income-to-loan ratio",
    "Graduate education",
    "Semiurban property area"
  ]
}
```

## Sample Results

| Applicant Profile                              | Prediction | Confidence |
|------------------------------------------------|------------|------------|
| Graduate, Married, Good Credit, Income $8000   | Approved   | 94.7%      |
| Not Graduate, Single, Bad Credit, Income $2000 | Rejected   | 99.0%      |
