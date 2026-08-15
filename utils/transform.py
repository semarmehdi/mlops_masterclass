"""TRANSFORM : reconstruire un DataFrame et l'enrichir avec les prédictions du modèle."""

import json
import logging
import os

import pandas as pd
import requests


def item_to_row(it, rows):
    """Transforme un item brut de l'API ({"columns": [...], "data": [[...]]})
    en dictionnaire {colonne: valeur}, et l'ajoute à la liste rows."""
    payload = it.get("data")

    if isinstance(payload, str):
        payload = json.loads(payload)

    cols = payload.get("columns")
    data = payload.get("data")

    # Si le payload est vide, on n'ajoute rien
    if not cols or not data:
        return

    row = dict(zip(cols, data[0]))

    # La colonne current_time ne fait pas partie des features du modèle
    row.pop("current_time", None)

    rows.append(row)


def transform_employees(raw_batch):
    """Reconstruit les lignes, appelle l'API modèle pour chaque employé,
    et renvoie un DataFrame avec les colonnes prediction / proba_0 / proba_1."""
    predict_url = os.getenv("IBM_ATTRITION_MODEL_API_BASE_URL") + os.getenv(
        "IBM_ATTRITION_MODEL_API_PREDICT_ENDPOINT", "/predict"
    )
    timeout = int(os.getenv("IBM_ATTRITION_MODEL_API_TIMEOUT", "120"))

    # 1. Reconstruction des lignes à partir de la donnée brute
    rows = []
    for it in raw_batch.get("items", []):
        item_to_row(it, rows)

    if not rows:
        raise ValueError("Aucune ligne exploitable dans le batch brut.")

    df = pd.DataFrame(rows)
    logging.info(f"DataFrame créé : {df.shape}")

    # 2. Une prédiction par employé (appel de l'API modèle)
    predictions, proba_0, proba_1 = [], [], []
    for idx, row in df.iterrows():
        payload = json.loads(row.to_json())  # conversion propre en JSON natif
        response = requests.post(predict_url, json=payload, timeout=timeout)
        response.raise_for_status()
        result = response.json()

        predictions.append(result["prediction"])
        proba_0.append(result["proba_0"])
        proba_1.append(result["proba_1"])
        logging.info(f"Prédiction OK pour la ligne {idx}")

    # 3. On ajoute les résultats au DataFrame
    df["prediction"] = predictions
    df["proba_0"] = proba_0
    df["proba_1"] = proba_1

    logging.info(f"Transformation terminée ({len(df)} lignes)")
    return df
