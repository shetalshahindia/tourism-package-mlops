"""
Streamlit front end for the tourism package model.

Loads the pipeline committed to the repository by the training job, collects
customer details, and predicts whether the customer is likely to buy the
Wellness Tourism Package.
"""

import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "tourism_project/model_building/best_tourism_model.joblib"

st.set_page_config(page_title="Tourism Package Prediction", page_icon="globe_with_meridians",
                   layout="centered")


@st.cache_resource
def load_model():
    # cached so the file is read once rather than on every interaction
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Wellness Tourism Package Prediction")
st.write(
    "Enter a customer's details below to see whether they are likely to buy the "
    "Wellness Tourism Package. The model was trained on past customer and sales "
    "pitch data, and is refreshed automatically by the project's MLOps pipeline."
)

if model is None:
    st.error(
        f"No model found at {MODEL_PATH}. The training job commits the model to the "
        "repository, so check that the pipeline has run successfully."
    )
    st.stop()

st.divider()

# ---- customer details ----
st.subheader("Customer details")
c1, c2 = st.columns(2)

with c1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City tier", [1, 2, 3],
                             help="Tier 1 is the most developed")
    occupation = st.selectbox("Occupation",
                              ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Married", "Single", "Divorced", "Unmarried"])
    designation = st.selectbox("Designation",
                               ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

with c2:
    monthly_income = st.number_input("Monthly income", min_value=1000, max_value=100000,
                                     value=23000, step=500)
    number_of_trips = st.number_input("Trips per year", min_value=0, max_value=25, value=3)
    passport = st.selectbox("Holds a passport", ["No", "Yes"])
    own_car = st.selectbox("Owns a car", ["No", "Yes"])
    number_of_person_visiting = st.number_input("People travelling", min_value=1, max_value=10, value=3)
    number_of_children = st.number_input("Children under 5 travelling", min_value=0, max_value=5, value=0)
    preferred_property_star = st.selectbox("Preferred hotel rating", [3.0, 4.0, 5.0])

# ---- how the pitch went ----
st.subheader("Sales pitch details")
c3, c4 = st.columns(2)

with c3:
    product_pitched = st.selectbox("Product pitched",
                                   ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Pitch duration (minutes)", min_value=1, max_value=60, value=15)

with c4:
    number_of_followups = st.number_input("Follow ups made", min_value=0, max_value=10, value=4)
    pitch_satisfaction = st.selectbox("Pitch satisfaction score", [1, 2, 3, 4, 5], index=2)

st.divider()

if st.button("Predict", type="primary", use_container_width=True):

    # one row, with column names exactly matching what the model was trained on
    customer = pd.DataFrame([{
        "Age": float(age),
        "TypeofContact": type_of_contact,
        "CityTier": int(city_tier),
        "DurationOfPitch": float(duration_of_pitch),
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": int(number_of_person_visiting),
        "NumberOfFollowups": float(number_of_followups),
        "ProductPitched": product_pitched,
        "PreferredPropertyStar": float(preferred_property_star),
        "MaritalStatus": marital_status,
        "NumberOfTrips": float(number_of_trips),
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": int(pitch_satisfaction),
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": float(number_of_children),
        "Designation": designation,
        "MonthlyIncome": float(monthly_income),
    }])

    st.write("Input sent to the model:")
    st.dataframe(customer, use_container_width=True)

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    if prediction == 1:
        st.success(f"Likely to buy. Probability {probability:.1%}")
        st.write("Worth prioritising for a call.")
    else:
        st.warning(f"Unlikely to buy. Probability {probability:.1%}")
        st.write("Lower priority, better to spend the call elsewhere.")

    st.progress(float(probability))
    st.caption(
        "The model is tuned to favour catching buyers, so it will sometimes flag a "
        "customer who does not convert. A wasted call costs far less than a missed sale."
    )
