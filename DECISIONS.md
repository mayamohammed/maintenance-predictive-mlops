# Décisions du projet (à tenir à jour, A et B)

Les chiffres ci-dessous viennent du code versionné, pas d’une intuition.
Le dataset AI4I 2020 est **simulé** : on ne prétend pas à un résultat industriel.

## Semaine 3 — Coût métier et seuil (Personne B)

### Hypothèse de coûts (à valider avec A)

- `COST_FN = 10` : rater une panne (machine qui casse sans alerte).
- `COST_FP = 1` : fausse alerte (inspection / arrêt inutile).

**Pourquoi 10:1 ?** C’est une *hypothèse pédagogique*, pas un tarif d’usine.
L’idée est que le manque à gagner / le dégât d’une panne non détectée est
nettement plus élevé qu’une alerte de trop. Si A a une autre grille
(ex. 5:1 ou 20:1), on relance `python -m src.modeling.threshold` après
avoir changé les constantes : le seuil optimal bougera.

Le seuil **n’est jamais** choisi sur le test. Il est choisi sur des
probabilités out-of-fold (StratifiedKFold, 5 folds) du **train**, puis
évalué **une seule fois** sur le test à 0.5 et au seuil retenu.

### Résultats (run `python -m src.modeling.threshold`, seed 42)

- `scale_pos_weight` (train) = 28.520
- Seuil retenu sur OOF **train** : **0.60** (coût 702, vs 715 à 0.50)
- Test (évaluation unique, pas de tuning) :

| seuil | coût | precision | recall | F1 | FP | FN | TP |
|------:|-----:|----------:|-------:|---:|---:|---:|---:|
| 0.50  | 167  | 0.598     | 0.809  | 0.688 | 37 | 13 | 55 |
| 0.60  | 169  | 0.651     | 0.794  | 0.715 | 29 | 14 | 54 |

Le test est **légèrement moins cher à 0.50** (167 vs 169). On **garde 0.60**
parce que le test n’a pas le droit de changer le choix (règle 2). L’écart
(+1 FN, −8 FP) montre que 10:1 n’est pas assez pénalisant pour compenser
les fausses alertes déjà nombreuses du XGBoost pondéré.

### Lecture de la table OOF (train)

Baisser le seuil : recall ↑, precision ↓, FP (fausses alertes) ↑, FN ↓.
Ici le minimum de coût n’est **pas** un seuil bas : `scale_pos_weight`
pousse déjà le modèle à alerter souvent ; à 0.05 on a 795 FP pour 23 FN
(coût 1025). Un FN plus cher (ex. 50:1) baisserait le seuil — à discuter
avec A.

## Semaine 4 — Model Registry (Personne B)

`train.py` (Personne A) n’était pas encore rempli : l’enregistrement est dans
`src/modeling/register_model.py` pour fusionner plus tard **sans** écraser
le tracking d’A.

| Choix | Valeur | Pourquoi |
|---|---|---|
| Nom du modèle | `ai4i_machine_failure_xgb` | Un nom lisible, une famille de modèles |
| Alias | `validated` | C’est la version qu’on a le droit de servir (pas « la dernière brute ») |
| Artefact | Pipeline sklearn (preprocessor + XGBoost) | Même objet à l’entraînement et en prédiction |
| `skops_trusted_types` | XGBClassifier, Booster | MLflow 3 refuse de serialiser XGBoost sans liste explicite |
| Signature MLflow | colonnes sûres `FEATURES` → `failure_probability` | XGBoost refuse les crochets ; pas de TWF/HDF/… |
| Seuil | tag `decision_threshold` (0.60 avec COST 10:1) | sklearn.predict() forcerait 0.5 ; on applique le seuil dans `predict.py` |

Commandes :

```bash
python -m src.modeling.register_model
python -m src.modeling.predict
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

La **version validée** est l’alias `validated`. Premier enregistrement :
**v1** (`run_id` `668ee6f892194d4981438f02c24181fc`, seuil 0.60).
On charge `models:/ai4i_machine_failure_xgb@validated`.
Chaque nouvel enregistrement crée v2, v3, … : on ne change l’alias
`validated` que si A et B acceptent la nouvelle version.

Limite : tracking **SQLite local** (`mlflow.db`), pas un serveur MLflow d’entreprise.
MLflow 3.19 refuse le FileStore `./mlruns` par défaut ; SQLite est dans la
bibliothèque standard Python, donc **aucune nouvelle dépendance pip**.
