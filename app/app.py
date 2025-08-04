import streamlit as st
from prediction_helper import predict

st.title("Lauki Finance: Credit Risk Modelling")

row1 = st.columns(3)
row2 = st.columns(3)
row3 = st.columns(3)
row4 = st.columns(3)

with row1[0]:
    age = st.number_input(label="Age", min_value=18, max_value=100, step=1)
with row1[1]:
    income = st.number_input(label="Income", max_value=100000000, value=1200000, step=1)
with row1[2]:
    loan_amount = st.number_input(label="Loan Amount",  max_value=100000000, value=2560000, step=1)

with row2[0]:
    loan_to_income = loan_amount/income if income > 0 else 0
    st.text(f"Loan to Income Ratio: ")
    st.text(f"{loan_to_income:.2f}")

with row2[1]:
    loan_tenure_months = st.number_input(label="Loan Tenure (months)", max_value=100000, value=36, step=1)
with row2[2]:
    avg_dpd_per_delinquency = st.number_input(label="Avg DPD", max_value=100000, value=20, step=1)

with row3[0]:
    delinqueny_ratio = st.number_input(label="Delinquency Ratio", max_value=100, value=30, step=1)
with row3[1]:
    credit_utilization_ratio = st.number_input(label="Credit Utilization Ratio", max_value=100, value=30, step=1)
with row3[2]:
    number_of_open_accounts = st.number_input(label="Open Loan Accounts", max_value=5, value=2, step=1)

with row4[0]:
    residence_type = st.selectbox(label="Residence Type", options=["Owned", "Rented", "Mortgage"])
with row4[1]:
    loan_purpose = st.selectbox(label="Loan Purpose", options=["Education", "Home", "Auto", "Personal"])
with row4[2]:
    loan_type = st.selectbox(label="Loan Type", options=["Unsecured", "Secured"])

if st.button(label="Calculate Risk"):
    Probability, Credit_Score, Rating = predict(age, income, loan_amount, loan_tenure_months,
                                              avg_dpd_per_delinquency, delinqueny_ratio, credit_utilization_ratio,
                                              number_of_open_accounts, residence_type, loan_purpose, loan_type)
    
    st.write(f"Probability: {Probability:.2%} | Credit_Score: {Credit_Score} | Rating: {Rating}")


