from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
from datetime import datetime, timedelta

# 1. Initialize FastAPI
app = FastAPI(title="Girl Health AI Predictor")

# 2. ENABLE CORS - This allows your HTML file to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (Internal/External)
    allow_credentials=True,
    allow_methods=["*"],  # Allows GET, POST, etc.
    allow_headers=["*"],
)

# 3. Load the trained "Brain" (.pkl file)
try:
    model = joblib.load("period_predictor.pkl")
    print("✅ ML Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# 4. Define the Input Data Structure
class UserHealthData(BaseModel):
    last_period_date: str  # Format: YYYY-MM-DD
    age: int
    bmi: float
    stress_level: int
    exercise_freq: str
    sleep_hours: float
    diet: str
    period_len: int
    symptoms: str

@app.get("/")
def home():
    return {"message": "Girl Health AI API is Live!", "docs": "/docs"}

# 5. Prediction Route
@app.post("/predict")
async def predict_period(data: UserHealthData):
    try:
        # A. Convert incoming JSON to a DataFrame
        input_df = pd.DataFrame({
            'Age': [data.age],
            'BMI': [data.bmi],
            'Stress Level': [data.stress_level],
            'Exercise Frequency': [data.exercise_freq],
            'Sleep Hours': [data.sleep_hours],
            'Diet': [data.diet],
            'Period Length': [data.period_len],
            'Symptoms': [data.symptoms]
        })
        
        # B. Get the Predicted Cycle Length
        predicted_days = model.predict(input_df)[0]
        
        # C. Calculate the Next Period Date
        last_date_obj = datetime.strptime(data.last_period_date, "%Y-%m-%d")
        next_date_obj = last_date_obj + timedelta(days=int(predicted_days))
        
        return {
            "status": "success",
            "prediction_details": {
                "estimated_cycle_length": round(float(predicted_days), 1),
                "next_period_date": next_date_obj.strftime("%Y-%m-%d"),
                "formatted_date": next_date_obj.strftime("%B %d, %Y")
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uvicorn main:app --reload