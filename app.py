# import streamlit as st
# import pandas as pd
# import joblib

# # Load model & features
# model = joblib.load("churn_rf_model.pkl")
# features = joblib.load("model_features.pkl")

# st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

# st.title("📉 Customer Churn Prediction System")
# st.write("Predict whether a customer is likely to churn based on behavior & engagement")

# # Sidebar inputs
# st.sidebar.header("Customer Details")

# input_data = {}

# for feature in features:
#     input_data[feature] = st.sidebar.number_input(feature, value=0.0)

# input_df = pd.DataFrame([input_data])

# # Predict
# if st.button("Predict Churn"):
#     churn_prob = model.predict_proba(input_df)[0][1]
#     churn_pred = model.predict(input_df)[0]

#     st.subheader("Prediction Result")

#     st.metric("Churn Probability", f"{churn_prob*100:.2f}%")

#     if churn_pred == 1:
#         st.error("⚠️ High Risk: Customer likely to churn")
#     else:
#         st.success("✅ Low Risk: Customer likely to stay")



import streamlit as st
import pandas as pd
import joblib

# ------------------------
# Load model & features
# ------------------------
artifact = joblib.load("churn_rf_deployment.pkl")
model = artifact["model"]
features = artifact["features"]
threshold = artifact["threshold"]

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
st.title("📉 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to churn based on behavior & engagement")

# ------------------------
# Sidebar inputs
# ------------------------
st.sidebar.header("Customer Details")
input_data = {}

for feature in features:
    # If binary/categorical, use selectbox, else number_input
    if "Dependent" in feature or "Usage" in feature:  
        input_data[feature] = st.sidebar.selectbox(feature, [0,1], index=0)
    else:
        input_data[feature] = st.sidebar.number_input(feature, value=0.0)

# ------------------------
# Convert to DataFrame & align features
# ------------------------
input_df = pd.DataFrame([input_data])
input_df = input_df.reindex(columns=features, fill_value=0)  # prevents KeyError

# ------------------------
# Prediction
# ------------------------
if st.button("Predict Churn"):
    proba = model.predict_proba(input_df)[:, 1]
    prediction = (proba >= threshold).astype(int)

    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{proba[0]*100:.2f}%")

    if prediction[0] == 1:
        st.error("⚠️ High Risk: Customer likely to churn")
    else:
        st.success("✅ Low Risk: Customer likely to stay")
