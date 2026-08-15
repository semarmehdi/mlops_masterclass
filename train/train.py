"""
Entraînement initial du modèle (amorçage).

Ce script sert à créer la PREMIÈRE version du modèle dans le Model Registry.
Ensuite, le (ré)entraînement automatisé est géré par le repo train-repo.

Étapes :
  1. Charger le dataset IBM HR Attrition
  2. Split train/test stratifié
  3. Pipeline : preprocessing + RandomForest
  4. Évaluation sur le test
  5. Log dans MLflow + enregistrement dans le Model Registry

Lancement : python train.py
"""

import os

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow.models.signature import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_dotenv()
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

DATA_URL = (
    "https://full-stack-assets.s3.eu-west-3.amazonaws.com/"
    "Deployment/ibm_hr_attrition.xlsx"
)
MODEL_NAME = "ibm_attrition_detector"

# 1. Données : la cible Attrition devient 0/1
df = pd.read_excel(DATA_URL, index_col=0)
y = df["Attrition"].map({"No": 0, "Yes": 1})
X = df.drop(columns=["Attrition"])

# 2. Split stratifié : l'attrition est déséquilibrée (~16% de départs),
#    stratify=y garantit la même proportion dans train et test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Pipeline : encodage des catégorielles + standardisation des numériques,
#    puis RandomForest avec class_weight="balanced" pour gérer le déséquilibre
categorical = X.select_dtypes("object").columns
numerical = X.columns.difference(categorical)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
        ("numerical", StandardScaler(), numerical),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42)),
    ]
)

# 4. Entraînement + évaluation, le tout tracé dans MLflow
mlflow.set_experiment(MODEL_NAME)

with mlflow.start_run():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    mlflow.log_metric("test_f1", f1_score(y_test, y_pred))
    mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, y_proba))
    print(classification_report(y_test, y_pred, target_names=["Stay (0)", "Leave (1)"]))

    # 5. Enregistrement dans le Model Registry (crée la version 1)
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name=MODEL_NAME,
        signature=infer_signature(X_test, y_pred),
        input_example=X_test.head(5),
    )

print("✅ Modèle enregistré. Prochaine étape : poser l'alias 'production' dans l'UI MLflow.")
