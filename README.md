# Demo MLOps — Prédiction d'attrition (IBM HR)

**Masterclass MLOps — Jedha Bootcamp (Lead Data Science)**

Ce projet te montre une chaîne MLOps **de bout en bout** sur un cas métier RH :
prédire le risque de départ d'un employé (*attrition*) à partir du dataset public
IBM HR Attrition.

L'objectif n'est pas seulement d'entraîner un modèle, mais de couvrir tout son
cycle de vie :

| Brique | Outil |
| --- | --- |
| Suivi d'expériences + Model Registry | MLflow |
| Servir le modèle via une API REST | FastAPI + Docker |
| Pipeline de données batch | ETL Python |
| Intégration continue | GitHub Actions |
| Monitoring de dérive + réentraînement | Evidently (repo `train-repo`) |

Le projet est réparti sur **deux repos complémentaires** :

| Repo | Rôle |
| --- | --- |
| **bloc4_mlops** (ce repo) | ETL, API modèle, serveur MLflow, CI, tests |
| [**train-repo**](https://github.com/semarmehdi/train-repo) | (Ré)entraînement automatisé + monitoring de dérive |

---

## 1. Architecture

![Architecture MLOps](docs/diagrams/architecture.svg)

> Source éditable : [`docs/diagrams/architecture.drawio`](docs/diagrams/architecture.drawio) (ouvrir avec [draw.io](https://app.diagrams.net)).

Trois composants tournent en tant que **Spaces Docker sur Hugging Face** : le serveur
MLflow, l'API modèle et l'API données. L'ETL s'exécute en local, dans Docker ou
dans la CI. La boucle monitoring → réentraînement vit dans `train-repo`.

---

## 2. Structure du repo

```
bloc4_mlops/
├── .github/workflows/
│   └── ci.yaml                 # CI : tests + build Docker + run de l'ETL
├── mlflow/                     # Serveur MLflow (image à déployer sur HF)
├── model_api/                  # API du modèle FastAPI (à déployer sur HF)
│   └── app.py
├── train/                      # Entraînement INITIAL (amorçage du 1er modèle)
│   └── train.py
├── utils/                      # Package ETL
│   ├── extract.py              # Appels API + backup brut S3
│   ├── transform.py            # DataFrame + prédictions du modèle
│   └── load.py                 # CSV S3 + insertion Postgres
├── tests/
│   ├── test_transform.py       # Tests unitaires (logique pure)
│   └── test_smoke_apis.py      # Smoke tests des APIs (skip si env absent)
├── etl.py                      # Point d'entrée du pipeline ETL
├── Dockerfile                  # Image de l'ETL
└── .env.example
```

---

## 3. Prérequis

- Un compte **Hugging Face** (pour les Spaces Docker)
- Un compte **AWS** avec un bucket **S3** et une paire de clés IAM
- Une base **PostgreSQL** gratuite chez **Neon**
- **Python 3.11** et **Docker** en local

---

## 4. Variables d'environnement

Aucun secret n'est versionné : tout passe par un fichier `.env` en local (copie
`.env.example`), les *GitHub Secrets* en CI, et les *secrets du Space* sur
Hugging Face.

**`.env` racine (ETL)**

| Variable | Exemple | Rôle |
| --- | --- | --- |
| `IBM_ATTRITION_BASE_URL` | `https://semarmehdi-ibmattritionapi.hf.space` | URL de l'API données |
| `IBM_ATTRITION_ENDPOINT` | `/current-employee` | Endpoint données |
| `IBM_ATTRITION_BATCH_SIZE` | `20` | Nombre de lignes collectées |
| `IBM_ATTRITION_SLEEP_SECONDS` | `1.0` | Pause entre deux appels |
| `IBM_ATTRITION_MODEL_API_BASE_URL` | `https://semarmehdi-model-api.hf.space` | URL de l'API modèle |
| `IBM_ATTRITION_MODEL_API_PREDICT_ENDPOINT` | `/predict` | Endpoint de prédiction |
| `S3BucketName` | `mon-bucket` | Bucket S3 |
| `IBM_ATTRITION_S3_PREFIX` | `raw/ibm` | Préfixe des backups bruts |
| `IBM_ATTRITION_S3_PRED_PREFIX` | `clean/ibm` | Préfixe des prédictions |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` | — | Accès S3 |
| `DATABASE_URL` | `postgresql://user:pwd@host/neondb?sslmode=require` | Connexion Neon |
| `DB_TARGET_TABLE` | `ibm_attrition_predictions` | Table cible |

> ⚠️ **Piège classique avec `docker run --env-file .env`** : jamais de guillemets
> autour des valeurs, jamais d'espace autour du `=`. Une URL entre guillemets casse
> `requests` (*No connection adapters were found*).

**`mlflow/.env`** : `BACKEND_STORE_URI` (Neon), `ARTIFACT_ROOT` (`s3://...`), clés AWS.
**`model_api/.env` et `train/.env`** : `MLFLOW_TRACKING_URI` + clés AWS.

---

## 5. Mise en route pas à pas

### 5.1 Préparer le stockage

1. **Neon** : créer deux bases — une pour MLflow (`BACKEND_STORE_URI`), une pour
   l'ETL (`DATABASE_URL`).
2. **S3** : créer un bucket + un utilisateur IAM (`s3:PutObject`, `s3:GetObject`,
   `s3:ListBucket`) et noter la paire de clés.

### 5.2 Déployer le serveur MLflow (Space Docker HF)

Le serveur centralise les expériences : métadonnées dans Neon, artefacts sur S3.
Renseigner dans les secrets du Space : `BACKEND_STORE_URI`, `ARTIFACT_ROOT`,
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`.
L'URL du Space devient ton `MLFLOW_TRACKING_URI`.

### 5.3 Entraîner le premier modèle

```bash
conda create -n demo-mlflow-train python=3.11 -y && conda activate demo-mlflow-train
pip install -r train/requirements.txt
python train/train.py
```

Le modèle est enregistré dans le Model Registry sous le nom
`ibm_attrition_detector` (version 1).

### 5.4 Promouvoir le modèle en production

L'API charge `models:/ibm_attrition_detector@production`. Il faut donc poser
l'alias `production` sur la version 1, via l'UI MLflow ou par code :

```python
from mlflow import MlflowClient
MlflowClient().set_registered_model_alias(
    name="ibm_attrition_detector", alias="production", version=1
)
```

💡 **C'est LE concept clé du versioning** : au réentraînement, une nouvelle version
est créée. Déplacer l'alias `production` suffit à changer le modèle servi — sans
toucher au code. Le **rollback**, c'est exactement pareil : on repointe l'alias
sur une version antérieure.

### 5.5 Déployer l'API modèle (Space Docker HF)

`model_api/app.py` charge le modèle `@production` au démarrage et expose
`POST /predict`. Secrets du Space : `MLFLOW_TRACKING_URI`, `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`.

```bash
curl -X POST https://<space>.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":36,"BusinessTravel":"Travel_Rarely", ...}'
# -> { "prediction": 0, "proba_0": 0.87, "proba_1": 0.13 }
```

Le Swagger interactif est sur `https://<space>.hf.space/docs`.

### 5.6 L'API de données

Le Space `ibmattritionapi` simule notre "SI d'entreprise" : il sert des lignes
d'employés via `GET /current-employee`, au format
`{"columns": [...], "data": [[...]]}`. C'est la source de l'ETL.

### 5.7 Lancer le pipeline ETL

![Pipeline ETL](docs/diagrams/etl_flow.svg)

> Source éditable : [`docs/diagrams/etl_flow.drawio`](docs/diagrams/etl_flow.drawio).

`etl.py` enchaîne les trois étapes du package `utils/` :

1. **extract** — appelle l'API données `BATCH_SIZE` fois et sauvegarde un backup
   JSON brut sur S3 (on garde toujours la donnée d'origine !)
2. **transform** — reconstruit un DataFrame et appelle l'API modèle pour ajouter
   `prediction` / `proba_0` / `proba_1`
3. **load** — exporte un CSV sur S3 et insère les lignes dans Neon (append)

```bash
pip install -r requirements.txt
python etl.py
# ou en Docker :
docker build -t ibm-attrition-etl .
docker run --rm --env-file .env ibm-attrition-etl
```

### 5.8 Les tests

```bash
pip install -r requirements-tests.txt
pytest -v
```

- `tests/test_transform.py` : tests de logique pure, motif **Arrange / Act / Assert**
- `tests/test_smoke_apis.py` : appels réels aux deux APIs, qui se **skippent**
  automatiquement si les variables d'environnement sont absentes

### 5.9 La CI avec GitHub Actions

`.github/workflows/ci.yaml` se déclenche sur push et PR vers `main` :
checkout → install → `pytest` → build Docker → run réel de l'ETL.

Les secrets se définissent dans **Settings → Secrets and variables → Actions**.
Règle simple : une valeur dont la fuite est un risque va en *Secret* (`AWS_*`,
`DATABASE_URL`) ; un simple paramètre va en *Variable* (`*_BATCH_SIZE`, `*_TIMEOUT`).

---

## 6. Et après ? Monitoring et réentraînement

Une fois le modèle en prod, le travail ne fait que commencer : les données de prod
finissent toujours par **dériver** de celles d'entraînement. La suite se passe
dans [**train-repo**](https://github.com/semarmehdi/train-repo) :

- un workflow planifié compare les prédictions de prod (les CSV S3 écrits par
  l'ETL) à la distribution d'entraînement avec **Evidently**
- si la dérive dépasse un seuil, il **déclenche automatiquement le réentraînement**
- le nouveau modèle arrive en alias `challenger`, et c'est toi qui décides de le
  promouvoir en `production`

---

## 7. Sécurité — les réflexes à avoir

- Aucun secret dans le code ni dans les Dockerfiles : `.env` en local (gitignoré),
  *GitHub Secrets* en CI, *secrets HF* sur les Spaces.
- Avant chaque `git push`, vérifier qu'aucun secret n'est suivi :
  `git ls-files | grep -E "\.env$"` (ne doit rien retourner).
- Un secret poussé par erreur = un secret **compromis** : on le révoque et on le
  régénère, on ne se contente jamais de le supprimer de l'historique.

---

## Démarrage rapide (résumé)

```bash
# 1. Stockage : base Neon + bucket S3
# 2. Déployer le serveur MLflow (Space Docker)
# 3. Entraîner et promouvoir le premier modèle
pip install -r train/requirements.txt
python train/train.py            # log + register dans MLflow
# -> poser l'alias 'production' sur la version 1 (UI MLflow)

# 4. Déployer l'API modèle (Space Docker)

# 5. Lancer l'ETL
pip install -r requirements.txt
python etl.py

# 6. Tests
pip install -r requirements-tests.txt
pytest -v
```

---

Masterclass MLOps — **M'Carré**, Jedha Bootcamp (Lead Data Science).
Repo associé : [train-repo](https://github.com/semarmehdi/train-repo)
(réentraînement automatisé + monitoring).
