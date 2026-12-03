# Prêt à dépenser — Projet 7 (AIE)

Scoring crédit (Home Credit) + chaîne MLOps Partie 2 : API FastAPI, Docker, CI/CD, logs/BDD, drift Evidently, inférence ONNX.

Branche de travail : **`mlops2`**  
Repo : https://github.com/Mathieurgrd/AIE_project7/tree/mlops2

---

## Structure

```text
api/                  # FastAPI (predict, validation, logs, BDD)
src/                  # FE, training, drift, optimisation ONNX
tests/test_api.py     # Pytest API (cas OK + 422)
models/               # champion .onnx + cat maps (+ .txt legacy)
reports/              # schéma API, drift, optimisation, SHAP
notebooks/            # EDA, FE, MLflow, drift (04_*)
.github/workflows/    # CI/CD GitHub Actions
Dockerfile            # image API slim (ONNX Runtime)
docs/                 # Roadmap, Decision, commandes
```

---

## Prérequis

- Python 3.11+
- [uv](https://github.com/astral-sh/uv)
- Docker (optionnel, pour l’image)
- Données `data/processed/` pour drift/training (non versionnées)

```powershell
cd "c:\Users\Mathieu\Desktop\Formation\Projet 7"
uv sync
```

---

## API (scoring)

Le runtime **par défaut est ONNX**. S’il manque `models/champion_lgbm_optuna.onnx` ou `champion_lgbm_cat_maps.json`, l’API **échoue au démarrage** (plus de bascule silencieuse vers LightGBM).  
Fallback historique uniquement si tu forces : `$env:SCORING_RUNTIME="lgbm"`.

```powershell
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Docs Swagger : http://127.0.0.1:8000/docs  
- Health : `GET /health`  
- Info modèle : `GET /model/info` (seuil 0.52, `scoring_backend=onnx`)  
- Predict : `POST /predict` avec le body de `reports/api_sample_client.json`

Règles de validation utiles :
- features manquantes / mauvais types / hors plage → **422**
- `CODE_GENDER` ∈ **{F, M}** uniquement

---

## Logs de production (JSONL + BDD)

Chaque appel écrit :

1. `logs/predictions.jsonl` — une ligne JSON par événement  
2. `logs/predictions.db` — **SQLite** (table `predictions`) pour persistance / requêtes

Le dossier `logs/` est gitignoré. Chemin BDD surchargeable : `PREDICTION_DB`.

---

## Tests

```powershell
uv run pytest tests/test_api.py -q
```

---

## Docker

```powershell
docker build -t credit-scoring-api .
docker run --rm -p 8001:8000 credit-scoring-api
curl http://127.0.0.1:8001/health
```

---

## CI/CD

Fichier : `.github/workflows/ci.yml`  
Sur push/PR (`mlops2`, `main`) : **pytest → docker build → smoke → artifact image** (déploiement simulé).

Actions : https://github.com/Mathieurgrd/AIE_project7/actions

---

## Drift

```powershell
uv run python -m src.run_drift_analysis --simulate-n 500 --inject-drift
```

- Script : `src/run_drift_analysis.py`  
- Notebook : `notebooks/04_drift_analysis.ipynb`  
- Rapports : `reports/drift/`

---

## Optimisation ONNX

```powershell
uv run python -m src.run_optimize_inference
```

Rapport : `reports/optimization/optimization_report.md`  
(~52 ms pandas → ~0.25 ms ONNX, AUC inchangée, 0 flip @ seuil 0.52)

---

## Champion métier (Partie 1)

- LightGBM Optuna, seuil\* **0.52**, coût `10×FN + 1×FP`  
- Tracking / Registry MLflow (local, non versionné)
