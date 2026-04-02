from fastapi import FastAPI
import pickle

app = FastAPI()

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Crop Yield Prediction API Running"}

@app.post("/predict/")
def predict(area: float, production: float, fertilizer: float, pesticide: float):
    
    # Prepare input
    input_data = [[area, production, fertilizer, pesticide]]
    
    # Predict
    prediction = model.predict(input_data)
    
    return {
        "area": area,
        "production": production,
        "fertilizer": fertilizer,
        "pesticide": pesticide,
        "predicted_yield": prediction[0]
    }