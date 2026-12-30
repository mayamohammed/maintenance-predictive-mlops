"""Chargement du modèle enregistré et prédiction (semaine 4, partie B).

On n'utilise PAS pipeline.predict() : sklearn / XGBoost appliqueraient le
seuil 0.5. On prend predict_proba puis on applique le seuil métier lu
dans les tags MLflow (celui choisi sur le train OOF).

Lancer un exemple :
  python -m src.modeling.predict
"""
from __future__ import annotations

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import FEATURES, RAW_DATA_PATH, RENAME_MAP
from src.modeling.register_model import (
    REGISTERED_MODEL_NAME,
    THRESHOLD_TAG,
    VALIDATED_ALIAS,
    default_tracking_uri,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie que toutes les FEATURES sont là (après rename sûr).

    Les colonnes de leakage / identifiants sont ignorées : on ne garde
    que FEATURES. S'il en manque une, on lève une erreur claire.
    """
    df = df.rename(columns=RENAME_MAP)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes pour la prédiction : {missing}")
    return df[FEATURES].copy()


def predict_failure(model, X: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Classe (selon le seuil métier) + probabilité de panne."""
    X = validate_features(X)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= float(threshold)).astype(int)
    return pd.DataFrame(
        {
            "machine_failure_pred": pred,
            "failure_probability": proba,
        },
        index=X.index,
    )


def load_registered_model(
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = VALIDATED_ALIAS,
    version: str | None = None,
    tracking_uri: str | None = None,
):
    """Charge le pipeline sklearn + le seuil stocké sur la version MLflow.

    Returns
    -------
    model, threshold, meta
    """
    tracking_uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    if version is None:
        mv = client.get_model_version_by_alias(model_name, alias)
        model_uri = f"models:/{model_name}@{alias}"
    else:
        mv = client.get_model_version(model_name, str(version))
        model_uri = f"models:/{model_name}/{version}"

    if THRESHOLD_TAG not in mv.tags:
        raise ValueError(
            f"Tag '{THRESHOLD_TAG}' absent de {model_name} v{mv.version}. "
            "Ré-enregistrer avec src.modeling.register_model."
        )
    threshold = float(mv.tags[THRESHOLD_TAG])
    model = mlflow.sklearn.load_model(model_uri)
    meta = {
        "model_name": model_name,
        "version": str(mv.version),
        "alias": alias if version is None else None,
        "threshold": threshold,
        "model_uri": model_uri,
    }
    return model, threshold, meta


if __name__ == "__main__":
    model, threshold, meta = load_registered_model()
    raw = pd.read_csv(RAW_DATA_PATH).head(5)
    out = predict_failure(model, raw, threshold)
    print("Modèle :", meta)
    print(out.to_string(index=False))
