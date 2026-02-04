import streamlit as st
import pickle
import pandas as pd

model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
encoders = pickle.load(open("models/encoders.pkl","rb"))

st.title("Customer Churn Prediction")
st.write("Enter Customer Details Below:")

tenure = st.number_input("Tenure (months)",0,72)
MonthlyCharges = st.number_input("Monthly Charges",0.0,200.0)
TotalCharges = st.number_input("Total Charges",0.0,10000.0)

Contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]) 
OnlineSecurity = st.selectbox("Online Security",["No","Yes","No internet service"])
TechSupport = st.selectbox("Tech Support",["No","Yes","No internet service"])

#Input data must be in the same order as model training for exact scaling
input_df = pd.DataFrame({
    "TotalCharges": [TotalCharges],
    "MonthlyCharges": [MonthlyCharges],
    "tenure": [tenure],
    "Contract": [Contract],
    "PaymentMethod": [PaymentMethod],
    "OnlineSecurity": [OnlineSecurity],
    "TechSupport": [TechSupport]
})

#Input data is encoded exactly as training set
for col, le in encoders.items():
    if col in input_df.columns:
        input_df[col] =  le.transform(input_df[col])

scaled_data = scaler.transform(input_df)

#Prediction(Output)
if st.button("Predict Churn"):
    prediction = model.predict(scaled_data)
    if prediction[0] == 1:
        st.error("This customer is likely to CHURN.")
    else:
        st.success("This customer is likely to STAY.")
