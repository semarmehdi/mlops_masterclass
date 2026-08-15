"""EXTRACT : appeler l'API de données et garder un backup brut sur S3."""

import json
import logging
import os
import time
from datetime import datetime

import boto3
import requests


def get_data(url):
    """Appelle l'API et renvoie le JSON sous forme de dictionnaire."""
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    payload = r.json()
    # L'API renvoie parfois du JSON encodé en string : on décode une 2e fois
    return json.loads(payload) if isinstance(payload, str) else payload


def extract_employees():
    """Appelle l'API plusieurs fois, sauvegarde le tout sur S3, renvoie la donnée brute."""
    url = os.getenv("IBM_ATTRITION_BASE_URL") + os.getenv("IBM_ATTRITION_ENDPOINT")
    batch_size = int(os.getenv("IBM_ATTRITION_BATCH_SIZE", "20"))
    sleep_seconds = float(os.getenv("IBM_ATTRITION_SLEEP_SECONDS", "1.0"))

    # 1. Collecte : on appelle l'API batch_size fois (1 employé par appel)
    items = []
    for i in range(batch_size):
        data = get_data(url)
        items.append({"pulled_at_utc": datetime.utcnow().isoformat(), "data": data})
        time.sleep(sleep_seconds)

    artifact = {
        "meta": {"records_collected": len(items)},
        "items": items,
    }

    # 2. Backup brut sur S3 (bonne pratique : toujours garder la donnée d'origine)
    bucket = os.getenv("S3BucketName")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    s3_key = f"{os.getenv('IBM_ATTRITION_S3_PREFIX')}/{timestamp}_ibm_employees.json"

    s3 = boto3.client("s3")
    s3.put_object(Bucket=bucket, Key=s3_key, Body=json.dumps(artifact, indent=4))
    logging.info(f"Backup brut envoyé sur S3 : s3://{bucket}/{s3_key}")

    # 3. On renvoie la donnée en mémoire pour l'étape suivante (transform)
    return artifact
