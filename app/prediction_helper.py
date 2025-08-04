import pandas as pd
from joblib import load

model_data = load(r"app/artifacts/model_data.joblib")

model = model_data["model"]
scaler = model_data["scaler"]
cols_to_scale = model_data["cols_to_scale"]
features = model_data["features"]

def preprocessing_data(age, income, loan_amount, loan_tenure_months,
                       avg_dpd_per_delinquency, delinqueny_ratio, credit_utilization_ratio,
                       number_of_open_accounts, residence_type, loan_purpose, loan_type):
    
    loan_to_income = loan_amount / income if income > 0 else 0

    input_dict = {
        "age": age,
        "loan_to_income": loan_to_income,
        "loan_tenure_months": loan_tenure_months,
        "avg_dpd_per_delinquency": avg_dpd_per_delinquency,
        "delinqueny_ratio": delinqueny_ratio,
        "credit_utilization_ratio": credit_utilization_ratio,
        "number_of_open_accounts": number_of_open_accounts,
        "residence_type_Owned": 1 if residence_type == "Owned" else 0,
        "residence_type_Rented": 1 if residence_type == "Rented" else 0,
        "loan_purpose_Education": 1 if loan_purpose == "Education" else 0,
        "loan_purpose_Home": 1 if loan_purpose == "Home" else 0,
        "loan_purpose_Personal": 1 if loan_purpose == "Personal" else 0,
        "loan_type_Unsecured": 1 if loan_type == "Unsecured" else 0,

        # Only add dummy variables **if they are expected features**
        'number_of_dependants': 1,
        'years_at_current_address': 1,
        'zipcode': 1,
        'sanction_amount': 1,
        'processing_fee': 1,
        'gst': 1,
        'net_disbursement': 1,
        'principal_outstanding': 1,
        'bank_balance_at_application': 1,
        'number_of_closed_accounts': 1,
        'enquiry_count': 1
    }

    df = pd.DataFrame([input_dict])
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    
    return df[features]


def calculate_risk_score(input_df, base_length=300, scale_length=600):

    probability_default = model.predict_proba(input_df)[:,1]
    probability_non_default = 1 - probability_default

    credit_score = base_length + probability_non_default[0] * scale_length
    credit_score = int(credit_score)

    if credit_score < 500:
        rating = 'Poor'
    elif credit_score < 650:
        rating = 'Average'
    elif credit_score < 750:
        rating = 'Good'
    elif credit_score <= 900:
        rating = 'Excellent'
    else:
        rating = 'Undefined'

    return probability_default[0], credit_score, rating

def predict(age, income, loan_amount, loan_tenure_months,
            avg_dpd_per_delinquency, delinqueny_ratio, credit_utilization_ratio,
            number_of_open_accounts, residence_type, loan_purpose, loan_type):
    
    input_df = preprocessing_data(age, income, loan_amount, loan_tenure_months,
                                  avg_dpd_per_delinquency, delinqueny_ratio, credit_utilization_ratio,
                                  number_of_open_accounts, residence_type, loan_purpose, loan_type)
    
    Probability, Credit_Score, Rating = calculate_risk_score(input_df)

    return Probability, Credit_Score, Rating
