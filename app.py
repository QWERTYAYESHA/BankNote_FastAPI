
import joblib

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load trained model
classifier = joblib.load("classifier.pkl")


class BankNote(BaseModel):
    variance: float
    skewness: float
    curtosis: float
    entropy: float


@app.get("/")
def index():
    return {"message": "Hello, World"}


@app.get("/{name}")
def get_name(name: str):
    return {"message": f"Welcome to FastAPI, {name}"}


@app.post("/predict")
def predict_banknote(data: BankNote):

    features = [[
        data.variance,
        data.skewness,
        data.curtosis,
        data.entropy
    ]]

    prediction = classifier.predict(features)[0]

    if prediction == 1:
        result = "Fake note"
    else:
        result = "It's a Bank note"

    return {"prediction": result}
