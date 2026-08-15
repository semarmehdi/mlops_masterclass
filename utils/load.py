"""LOAD : sauvegarder les prédictions sur S3 (CSV) et dans Postgres."""

import logging
import os
from datetime import datetime

import boto3
from sqlalchemy import create_engine


def load_employees(df):
    """Exporte le DataFrame en CSV sur S3 et l'insère dans Postgres (mode append)."""
    # 1. CSV horodaté sur S3 (c'est cette donnée que le monitoring analysera)
    bucket = os.getenv("S3BucketName")
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    s3_key = f"{os.getenv('IBM_ATTRITION_S3_PRED_PREFIX')}/{ts}_ibm_predictions.csv"

    s3 = boto3.client("s3")
    s3.put_object(Bucket=bucket, Key=s3_key, Body=df.to_csv(index=False))
    logging.info(f"Prédictions sauvegardées sur S3 : s3://{bucket}/{s3_key}")

    # 2. Insertion dans Postgres : to_sql crée la table si elle n'existe pas,
    #    et le mode "append" ajoute les lots successifs sans écraser l'historique
    engine = create_engine(os.getenv("DATABASE_URL"))
    table_name = os.getenv("DB_TARGET_TABLE", "ibm_attrition_predictions")
    df.to_sql(table_name, engine, if_exists="append", index=False)
    logging.info(f"Insertion Postgres OK ({len(df)} lignes dans '{table_name}')")

    return {"s3_key": s3_key, "rows_loaded": len(df)}
