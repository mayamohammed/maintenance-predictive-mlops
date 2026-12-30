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
