"""Sélection du seuil de décision par coût métier (semaine 3, partie B).

Le modèle sort une *probabilité* de panne, pas un oui/non. Par défaut on
décide « panne » si p >= 0.5. En maintenance, rater une vraie panne (faux
négatif, FN) coûte en général plus cher qu'une fausse alerte (faux positif,
FP) : on peut donc abaisser le seuil pour attraper plus de pannes.

Règle 2 du planning : le seuil est choisi sur des probabilités *hors-fold*
du TRAIN uniquement. Le jeu de test n'est touché qu'une fois, à la fin,
pour rapporter les métriques — jamais pour régler le seuil.

Lancer :  python -m src.modeling.threshold
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, RAW_DATA_PATH
from src.data.preprocess import build_pipeline, prepare_xy, split_data
from src.modeling.evaluate import compute_metrics

# Hypothèse métier à valider avec A (voir DECISIONS.md) :
# rater une panne coûte 10 fois plus qu'une inspection inutile.
COST_FN = 10.0
COST_FP = 1.0

# Grille fixe, assez fine pour l'oral, assez simple pour rester reproductible.
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def total_cost(y_true, y_proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP) -> float:
    """Coût = cost_fn * FN + cost_fp * FP (les TN/TP n'ont pas de coût ici)."""
    metrics = compute_metrics(y_true, y_proba, threshold=float(threshold))
    return float(cost_fn) * metrics["fn"] + float(cost_fp) * metrics["fp"]


def choose_threshold(
    y_true,
    y_proba,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> tuple[float, pd.DataFrame]:
    """Parcourt la grille et retient le seuil de coût total minimal.

    En cas d'égalité, on garde le *plus petit* seuil (plus de pannes
    détectées), cohérent avec un FN plus cher qu'un FP.
    """
    rows = []
    for t in THRESHOLD_GRID:
        m = compute_metrics(y_true, y_proba, threshold=float(t))
        cost = float(cost_fn) * m["fn"] + float(cost_fp) * m["fp"]
        rows.append(
            {
                "threshold": float(t),
                "cost": cost,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fn": m["fn"],
                "fp": m["fp"],
                "tp": m["tp"],
                "tn": m["tn"],
            }
        )
    table = pd.DataFrame(rows)
    best_idx = table["cost"].idxmin()
    best_threshold = float(table.loc[best_idx, "threshold"])
    return best_threshold, table


def _make_xgb(scale_pos_weight: float) -> XGBClassifier:
    """Mêmes hyperparamètres que xgb_experiment.py (comparaison honnête)."""
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
    )


def run(df: pd.DataFrame) -> dict:
    """Choisit le seuil sur le train (OOF), évalue une fois sur le test."""
    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Pondération calculée sur y_train seulement (jamais le test, jamais tout X).
    ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    pipe_for_cv = build_pipeline(_make_xgb(float(ratio)))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # Probabilités « honnêtes » : chaque ligne du train est prédite par un
    # modèle qui ne l'a pas vue. Sinon on sous-estimerait le coût (sur-apprentissage).
    oof_proba = cross_val_predict(
        pipe_for_cv,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    best_threshold, cost_table = choose_threshold(
        y_train, oof_proba, cost_fn=COST_FN, cost_fp=COST_FP
    )

    pipe = build_pipeline(_make_xgb(float(ratio)))
    pipe.fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]

    comparison = pd.DataFrame(
        [
            {"jeu": "test", **compute_metrics(y_test, test_proba, threshold=0.5)},
            {
                "jeu": "test",
                **compute_metrics(y_test, test_proba, threshold=best_threshold),
            },
        ]
    )
    comparison.insert(
        1,
        "cost",
        [
            total_cost(y_test, test_proba, 0.5, COST_FN, COST_FP),
            total_cost(y_test, test_proba, best_threshold, COST_FN, COST_FP),
        ],
    )
    return {
        "best_threshold": best_threshold,
        "cost_table": cost_table,
        "comparison": comparison,
        "scale_pos_weight": float(ratio),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        # Pour MLflow (semaine 4) : le pipeline déjà fit sur le train, plus un
        # extrait X pour la signature d'entrée (noms sûrs, sans leakage).
        "pipe": pipe,
        "X_train": X_train,
    }


if __name__ == "__main__":
    result = run(pd.read_csv(RAW_DATA_PATH))
    print("=== Table de coût (probabilités OOF sur le TRAIN) ===")
    print(result["cost_table"].round(3).to_string(index=False))
    print()
    print(
        f"Seuil choisi (min coût, COST_FN={COST_FN}, COST_FP={COST_FP}) : "
        f"{result['best_threshold']:.2f}"
    )
    print(f"scale_pos_weight (train) : {result['scale_pos_weight']:.3f}")
    print()
    print("=== Comparaison sur le TEST (une seule évaluation, pas de tuning) ===")
    print(result["comparison"].round(3).to_string(index=False))
