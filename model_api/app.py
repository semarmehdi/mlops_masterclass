"""
API du modèle (FastAPI).

Au démarrage, on charge le modèle en alias @production depuis le
Model Registry MLflow, puis on l'expose via POST /predict.

Lancement local : fastapi run app.py
Documentation interactive : /docs
"""

import os
from typing import Union

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

# On sert toujours le modèle qui porte l'alias "production" :
# pour changer de modèle, on déplace l'alias dans MLflow, pas le code !
MODEL_URI = "models:/ibm_attrition_detector@production"
MODEL = mlflow.sklearn.load_model(MODEL_URI)

app = FastAPI(
    title="API de prédiction d'attrition",
    description="Prédit le risque de départ d'un employé (dataset IBM HR). Essaie le `/predict` dans `/docs` 🕹️",
    version="1.0",
)


# Le schéma d'entrée : une ligne du dataset IBM HR, sans la cible Attrition.
# Pydantic valide automatiquement les types à chaque appel.
class Employee(BaseModel):
    Age: Union[int, float]
    BusinessTravel: str
    DailyRate: Union[int, float]
    Department: str
    DistanceFromHome: Union[int, float]
    Education: Union[int, float]
    EducationField: str
    EmployeeCount: Union[int, float]
    EmployeeNumber: Union[int, float]
    EnvironmentSatisfaction: Union[int, float]
    Gender: str
    HourlyRate: Union[int, float]
    JobInvolvement: Union[int, float]
    JobLevel: Union[int, float]
    JobRole: str
    JobSatisfaction: Union[int, float]
    MaritalStatus: str
    MonthlyIncome: Union[int, float]
    MonthlyRate: Union[int, float]
    NumCompaniesWorked: Union[int, float]
    Over18: str
    OverTime: str
    PercentSalaryHike: Union[int, float]
    PerformanceRating: Union[int, float]
    RelationshipSatisfaction: Union[int, float]
    StandardHours: Union[int, float]
    StockOptionLevel: Union[int, float]
    TotalWorkingYears: Union[int, float]
    TrainingTimesLastYear: Union[int, float]
    WorkLifeBalance: Union[int, float]
    YearsAtCompany: Union[int, float]
    YearsInCurrentRole: Union[int, float]
    YearsSinceLastPromotion: Union[int, float]
    YearsWithCurrManager: Union[int, float]


@app.get("/")
def index():
    return {"message": "API de prédiction d'attrition. Documentation : /docs"}


@app.post("/predict")
def predict(employee: Employee):
    """Prédit l'attrition d'un employé (0 = reste, 1 = part)."""
    df = pd.DataFrame([employee.dict()])

    prediction = MODEL.predict(df)
    probabilities = MODEL.predict_proba(df)  # tableau 2D, ex: [[0.87, 0.13]]

    return {
        "prediction": int(prediction[0]),
        "proba_0": float(probabilities[0][0]),  # probabilité de rester
        "proba_1": float(probabilities[0][1]),  # probabilité de partir
    }


@app.post("/reload-model")
def reload_model():
    """Recharge le modèle @production sans redémarrer l'API.
    À appeler après avoir déplacé l'alias dans MLflow (promotion ou rollback)."""
    global MODEL
    MODEL = mlflow.sklearn.load_model(MODEL_URI)
    return {"status": "success", "message": f"Modèle rechargé depuis {MODEL_URI}"}
