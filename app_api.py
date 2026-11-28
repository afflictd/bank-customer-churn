from fastapi import FastAPI, Request, HTTPException
import pickle
import pandas as pd
from pydantic import BaseModel


app = FastAPI()

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


request_count = 0

class PredictionInput(BaseModel):
    CreditScore: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    EstimatedSalary: float
    Point_Earned: int
    Satisfaction_Score: int
    Geography: str
    Gender: str
    Card_Type: str
    IsActiveMember: bool
    HasCrCard: bool


@app.get("/stats")
def stats():
    return {"request_count": request_count}

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/predict_model")
def predict_model(input_data: PredictionInput):
    global request_count
    request_count += 1

    new_data = pd.DataFrame({
        'CreditScore': [input_data.CreditScore],
        'Age': [input_data.Age],
        'Tenure': [input_data.Tenure],
        'Balance': [input_data.Balance],
        'NumOfProducts': [input_data.NumOfProducts],
        'EstimatedSalary': [input_data.EstimatedSalary],
        'Point Earned': [input_data.Point_Earned],
        'Satisfaction Score': [input_data.Satisfaction_Score],
        'Geography': [input_data.Geography],
        'Gender': [input_data.Gender],
        'Card Type': [input_data.Card_Type],
        'IsActiveMember': [input_data.IsActiveMember],
        'HasCrCard': [input_data.HasCrCard]
    })

    predictions = model.predict(new_data)

    result = "Left" if predictions[0] == 1 else "Stayed"

    return {"prediction": result}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)

