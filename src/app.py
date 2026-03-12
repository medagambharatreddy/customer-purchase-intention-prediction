import streamlit as st
import joblib
import pandas as pd

# Load saved objects
model = joblib.load("../models/random_forest_model.pkl")
selector = joblib.load("../models/selector.pkl")
features = joblib.load("../models/features.pkl")

st.title("Customer Purchase Intention Predictor")

st.write("Enter customer session information")

# User Inputs
Administrative = st.number_input("Administrative Pages", 0, 50)
Informational = st.number_input("Informational Pages", 0, 50)
ProductRelated = st.number_input("Product Related Pages", 0, 500)

BounceRates = st.number_input("Bounce Rate", 0.0, 1.0)
ExitRates = st.number_input("Exit Rate", 0.0, 1.0)
PageValues = st.number_input("Page Value", 0.0, 100.0)

ReturningVisitor = st.selectbox("Returning Visitor", [0,1])

Month = st.selectbox(
    "Month",
    ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
)

# Prediction
if st.button("Predict"):

    input_data = {
        "Administrative": Administrative,
        "Informational": Informational,
        "ProductRelated": ProductRelated,
        "BounceRates": BounceRates,
        "ExitRates": ExitRates,
        "PageValues": PageValues,
        "ReturningVisitor": ReturningVisitor,
        "Month": Month
    }

    df = pd.DataFrame([input_data])

    # One-hot encode month
    df = pd.get_dummies(df, columns=["Month"])

    # Match training columns
    df = df.reindex(columns=features, fill_value=0)

    # Apply feature selection
    df_selected = selector.transform(df)

    # Predict
    prediction = model.predict(df_selected)

    if prediction[0] == 1:
        st.success("Customer will likely make a purchase")
    else:
        st.error("Customer will likely NOT make a purchase")