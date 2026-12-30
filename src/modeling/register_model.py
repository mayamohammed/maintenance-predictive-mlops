"""Enregistrement MLflow du pipeline retenu (semaine 4, partie B).

Fichier séparé de train.py (Personne A) pour pouvoir fusionner plus tard.
On n'entraîne pas un nouveau modèle : on réutilise threshold.run()
(XGBoost + scale_pos_weight + seuil choisi sur le train OOF).

Lancer :  python -m src.modeling.register_model
UI     :  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

from src.config import FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH, ROOT
from src.modeling.threshold import COST_FN, COST_FP, run

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

REGISTERED_MODEL_NAME = "ai4i_machine_failure_xgb"
EXPERIMENT_NAME = "ai4i_predictive_maintenance"
VALIDATED_ALIAS = "validated"
THRESHOLD_TAG = "decision_threshold"


def default_tracking_uri() -> str:
    """SQLite local (MLflow 3 n'accepte plus le FileStore sans option).

    A et B peuvent pointer ailleurs via MLFLOW_TRACKING_URI.
    """
    return os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(ROOT / 'mlflow.db').resolve()}",
    )


def log_and_register(
    pipe,
    X_example: pd.DataFrame,
    threshold: float,
    params: dict,
    metrics: dict,
    tracking_uri: str | None = None,
    model_name: str = REGISTERED_MODEL_NAME,
) -> dict:
    """Log le pipeline sklearn + signature, puis l'inscrit au Model Registry.

    Le seuil n'est PAS dans le pickle sklearn (predict() utiliserait 0.5).
    On le stocke en paramètre de run ET en tag de version de modèle, pour que
    predict.py l'applique explicitement sur predict_proba.
    """
    tracking_uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    sample = X_example[FEATURES].iloc[:5].copy()
    # MLflow : les entiers ne représentent pas les NA ; on déclare les num en float.
    sample[NUMERIC_FEATURES] = sample[NUMERIC_FEATURES].astype("float64")
    signature = infer_signature(
        sample,
        pd.DataFrame(
            {"failure_probability": pipe.predict_proba(sample)[:, 1]}
        ),
    )

    with mlflow.start_run(run_name="xgb_cost_threshold") as run_:
        mlflow.log_param("decision_threshold", float(threshold))
        for key, value in params.items():
            mlflow.log_param(key, value)
        for key, value in metrics.items():
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            mlflow.log_metric(key, float(value))

        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            input_example=sample,
            registered_model_name=model_name,
            # MLflow 3 / skops : XGBoost n'est pas dans la liste "trusted" par défaut.
            skops_trusted_types=[
                "xgboost.sklearn.XGBClassifier",
                "xgboost.core.Booster",
            ],
        )

        client = MlflowClient(tracking_uri=tracking_uri)
        version = str(model_info.registered_model_version)
        client.set_model_version_tag(
            model_name, version, THRESHOLD_TAG, str(float(threshold))
        )
        client.set_registered_model_alias(model_name, VALIDATED_ALIAS, version)

        return {
            "tracking_uri": tracking_uri,
            "run_id": run_.info.run_id,
            "model_name": model_name,
            "version": version,
            "alias": VALIDATED_ALIAS,
            "threshold": float(threshold),
            "model_uri": f"models:/{model_name}@{VALIDATED_ALIAS}",
        }


def register(df: pd.DataFrame, tracking_uri: str | None = None) -> dict:
    """Entraîne (train only) + enregistre la version validée."""
    result = run(df)
    chosen = result["comparison"]
    chosen = chosen[chosen["threshold"] == result["best_threshold"]].iloc[0]
    info = log_and_register(
        pipe=result["pipe"],
        X_example=result["X_train"],
        threshold=result["best_threshold"],
        params={
            "cost_fn": COST_FN,
            "cost_fp": COST_FP,
            "scale_pos_weight": result["scale_pos_weight"],
            "model": "XGBClassifier",
        },
        metrics={
            "test_precision": chosen["precision"],
            "test_recall": chosen["recall"],
            "test_f1": chosen["f1"],
            "test_pr_auc": chosen["pr_auc"],
            "test_roc_auc": chosen["roc_auc"],
            "test_cost": chosen["cost"],
        },
        tracking_uri=tracking_uri,
    )
    info["best_threshold"] = result["best_threshold"]
    return info


if __name__ == "__main__":
    info = register(pd.read_csv(RAW_DATA_PATH))
    print("Modèle enregistré :")
    for key, value in info.items():
        print(f"  {key}: {value}")
    print()
    print("Pour l'UI : mlflow ui --backend-store-uri sqlite:///mlflow.db")
    print(f"Version validée : {info['model_name']} v{info['version']} (alias @{info['alias']})")
