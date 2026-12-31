# Maintenance prédictive (AI4I 2020) — projet MLOps étudiant

Dataset **simulé**. Cible : `Machine failure`.

## Version de modèle validée (semaine 4, Personne B)

- **Nom :** `ai4i_machine_failure_xgb`
- **Alias à servir :** `validated`
- **URI :** `models:/ai4i_machine_failure_xgb@validated`
- **Seuil métier :** tag MLflow `decision_threshold` (0.60 avec COST_FN=10, COST_FP=1)
- Détails et chiffres : voir `DECISIONS.md`

```bash
python -m src.modeling.register_model   # entraîne (train) + enregistre
python -m src.modeling.predict          # charge l'alias validated, 5 lignes d'exemple
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API & Docker (semaine 5, Personne B)

- Guide complet et contrat d’API : [`docs/api_usage.md`](docs/api_usage.md)
- `src/api/main.py` (Personne A) reste à implémenter pour servir HTTP.

```bash
docker build -t ai4i-maintenance-api:latest .
docker run --rm -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  ai4i-maintenance-api:latest
```

## Tests, CI/CD & réentraînement contrôlé (semaine 6, Personne B)

- Workflow CI : `.github/workflows/ci.yml` (`pytest` + vérification `docker build`)
- Réentraînement avec critères d’acceptation : `scripts/retrain.py`

```bash
python -m pytest tests/ -v
python -m scripts.retrain --no-promote   # vérifie les critères sans déplacer @validated
```
