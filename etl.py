"""
Pipeline ETL : Extract -> Transform -> Load.

1. EXTRACT   : on récupère des données depuis l'API et on garde un backup brut sur S3
2. TRANSFORM : on reconstruit un DataFrame et on ajoute les prédictions du modèle
3. LOAD      : on sauvegarde le résultat sur S3 (CSV) et dans Postgres

Lancement : python etl.py
"""

import logging
import sys

from dotenv import load_dotenv

# Grâce au __init__.py du package utils, les imports sont centralisés
from utils import extract_employees, load_employees, transform_employees

# Configuration des logs pour voir défiler les étapes
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def run_pipeline():
    logging.info("🚀 DÉBUT DU PIPELINE ETL")

    # 1. EXTRACT
    logging.info("--- Étape 1 : Extraction des données API + backup S3 ---")
    raw_data = extract_employees()

    # 2. TRANSFORM
    logging.info("--- Étape 2 : Transformation + prédictions du modèle ---")
    processed_df = transform_employees(raw_data)

    # 3. LOAD
    logging.info("--- Étape 3 : Chargement final (S3 + Postgres) ---")
    load_summary = load_employees(processed_df)

    logging.info("✅ Pipeline terminé. Résumé : %s", load_summary)


if __name__ == "__main__":
    load_dotenv()  # charge le fichier .env (en local)
    run_pipeline()
