
import streamlit as st
import requests

st.title("Iris Flower Prediction")

sepal_length = st.number_input("Sepal Length", value=5.1)
sepal_width = st.number_input("Sepal Width", value=3.5)
petal_length = st.number_input("Petal Length", value=1.4)
petal_width = st.number_input("Petal Width", value=0.2)

if st.button("Predict"):

    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }

    try:
        response = requests.post(
            "https://irisdatasetflowerpredict.onrender.com/predict",
            json=data,
            timeout=60
        )

        response.raise_for_status()
        result = response.json()

        st.success(f"Predicted flower: {result['prediction']}")

    except requests.RequestException as e:
        st.error(f"API error: {e}")
