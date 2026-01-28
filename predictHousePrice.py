import streamlit as st
import joblib

st.set_page_config(page_title='House Price Prediction',
                  page_icon='🏠',layout='wide')

st.title('House Price Prediction')

lr_model = joblib.load("models/linear_regression.pkl")
rf_model = joblib.load("models/random_forest.pkl")
ann_model = joblib.load("models/ann_model.pkl")

st.subheader("📊 Choose Model for Prediction")

model_type = st.selectbox("Select Model:", 
                          ["Linear Regression", "Random Forest", "ANN"])


st.header('Give your house features:-')

f1=st.number_input('Number of bedrooms?...')
f2=st.number_input('Number of Bathrooms?...')
f3=st.number_input('Area of the house(excluding basement)?...')
f4=st.number_input('Area of basement?...')
f5=st.number_input('Postal code?...')
f6=st.number_input('Built year?...')
f7=st.number_input('Renovation year?...')
f8=st.number_input('No. of schools in teh vicinity?...')
f9=st.number_input('Distance from Airport?...')

if st.button("Predict"):
    if model_type == "Linear Regression":
        prediction = lr_model.predict(input_data)[0]
    elif model_type == "Random Forest":
        prediction = rf_model.predict(input_data)[0]
    else:
        prediction = ann_model.predict(input_data)[0][0]

    st.success(f"🏠 **Predicted Price: ₹ {prediction:,.2f}**")