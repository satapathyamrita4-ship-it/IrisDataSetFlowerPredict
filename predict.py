


# 1. Import libraries
import pandas as pd
import joblib

from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from fastapi import FastAPI
from pydantic import BaseModel
# from fastapi.testclient import TestClient

# 2. Load dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# 3. Create and train ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=200))
])

model.fit(X, y)

# 4. Save trained pipeline
joblib.dump(model, "iris_model.pkl")

# 5. Load saved pipeline
loaded_model = joblib.load("iris_model.pkl")

# 6. Create FastAPI application
app = FastAPI()

# 7. Define input format using Pydantic
class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# 8. Create GET endpoint
@app.get("/")
def home():
    return {"message": "Iris Prediction API is running"}

# 9. Create POST endpoint
@app.post("/predict")
def predict(data: Flower):

    input_data = pd.DataFrame([{
        "sepal length (cm)": data.sepal_length,
        "sepal width (cm)": data.sepal_width,
        "petal length (cm)": data.petal_length,
        "petal width (cm)": data.petal_width
    }])

    prediction = loaded_model.predict(input_data)[0]

    return {
        "prediction": iris.target_names[prediction]
    }

# # 10. Test the API
# client = TestClient(app)

# response = client.post(
#     "/predict",
#     json={
#         "sepal_length": 5.1,
#         "sepal_width": 3.5,
#         "petal_length": 1.4,
#         "petal_width": 0.2
#     }
# )

# print("API response:", response.json())
