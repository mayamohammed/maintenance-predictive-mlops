"""Controlled retraining with explicit acceptance criteria (Week 6, Person B).

Workflow (strictly follows planning rules 2, 4, 5, 6):
1. Load & validate raw data using Person A's load_data() and validate_data().
2. Train a candidate XGBoost pipeline and pick its threshold on TRAIN OOF only
   (reusing src.modeling.threshold.run).
3. Evaluate the current @validated model (if any) on the SAME held-out test set.
4. Check explicit acceptance criteria (absolute floors + no regression vs current).
5. Always log the candidate version in MLflow for traceability.
   Move the @validated alias ONLY if every criterion passes (and not --no-promote).

Usage:
  python -m scripts.retrain
  python -m scripts.retrain --no-promote
  python -m scripts.retrain --data-path data/raw/ai4i2020.csv --fail-on-reject
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

from src.config import FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH
from src.data.load_data import load_data
from src.data.preprocess import prepare_xy, split_data
from src.data.validate_data import validate_data
from src.modeling.evaluate import compute_metrics
from src.modeling.predict import load_registered_model
from src.modeling.register_model import (
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    THRESHOLD_TAG,
    VALIDATED_ALIAS,
    default_tracking_uri,
)
from src.modeling.threshold import COST_FN, COST_FP, run, total_cost

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# Explicit acceptance criteria (documented in DECISIONS.md; tune with Person A).
MIN_PR_AUC = 0.50          # Absolute floor (dataset failure rate is ~3.4%).
MIN_RECALL = 0.70          # Must catch at least 70% of real failures.
MAX_PR_AUC_DROP = 0.02     # Max tolerated drop vs current @validated model.
MAX_RECALL_DROP = 0.05     # Max tolerated recall drop vs current @validated model.
MAX_COST_INCREASE_PCT = 0.05  # Max tolerated business cost increase (+5%).


def check_acceptance_criteria(
    candidate: dict,
    current: dict | None = None,
) -> tuple[bool, list[str]]:
    """Return (accepted, checks) comparing candidate metrics against rules.

    Expected keys in candidate (and current if provided):
    `pr_auc`, `recall`, `cost`.
    """
    checks: list[str] = []
    accepted = True

    if candidate["pr_auc"] >= MIN_PR_AUC:
        checks.append(f"PASS: pr_auc {candidate['pr_auc']:.3f} >= {MIN_PR_AUC:.3f}")
    else:
        accepted = False
        checks.append(f"FAIL: pr_auc {candidate['pr_auc']:.3f} < {MIN_PR_AUC:.3f}")

    if candidate["recall"] >= MIN_RECALL:
        checks.append(f"PASS: recall {candidate['recall']:.3f} >= {MIN_RECALL:.3f}")
    else:
        accepted = False
        checks.append(f"FAIL: recall {candidate['recall']:.3f} < {MIN_RECALL:.3f}")

    if current is None:
        checks.append("INFO: no existing @validated model — checked absolute floors only")
        return accepted, checks

    min_allowed_pr_auc = current["pr_auc"] - MAX_PR_AUC_DROP
    if candidate["pr_auc"] >= min_allowed_pr_auc:
        checks.append(
            f"PASS: pr_auc {candidate['pr_auc']:.3f} >= "
            f"{min_allowed_pr_auc:.3f} (current {current['pr_auc']:.3f} - {MAX_PR_AUC_DROP:.2f})"
        )
    else:
        accepted = False
        checks.append(
            f"FAIL: pr_auc {candidate['pr_auc']:.3f} < "
            f"{min_allowed_pr_auc:.3f} (current {current['pr_auc']:.3f} - {MAX_PR_AUC_DROP:.2f})"
        )

    min_allowed_recall = current["recall"] - MAX_RECALL_DROP
    if candidate["recall"] >= min_allowed_recall:
        checks.append(
            f"PASS: recall {candidate['recall']:.3f} >= "
            f"{min_allowed_recall:.3f} (current {current['recall']:.3f} - {MAX_RECALL_DROP:.2f})"
        )
    else:
        accepted = False
        checks.append(
            f"FAIL: recall {candidate['recall']:.3f} < "
            f"{min_allowed_recall:.3f} (current {current['recall']:.3f} - {MAX_RECALL_DROP:.2f})"
        )

    max_allowed_cost = current["cost"] * (1.0 + MAX_COST_INCREASE_PCT)
    if candidate["cost"] <= max_allowed_cost:
        checks.append(
            f"PASS: cost {candidate['cost']:.1f} <= "
            f"{max_allowed_cost:.1f} (current {current['cost']:.1f} + {MAX_COST_INCREASE_PCT:.0%})"
        )
    else:
        accepted = False
        checks.append(
            f"FAIL: cost {candidate['cost']:.1f} > "
            f"{max_allowed_cost:.1f} (current {current['cost']:.1f} + {MAX_COST_INCREASE_PCT:.0%})"
        )

    return accepted, checks


def _evaluate_current_model(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    tracking_uri: str,
) -> tuple[dict | None, dict | None]:
    """Load and evaluate the current @validated model, if one exists."""
    try:
        model, threshold, meta = load_registered_model(
            model_name=model_name,
            alias=VALIDATED_ALIAS,
            tracking_uri=tracking_uri,
        )
    except MlflowException:
        return None, None

    proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, proba, threshold=threshold)
    metrics["cost"] = total_cost(y_test, proba, threshold, COST_FN, COST_FP)
    return metrics, meta


def _log_candidate_and_maybe_promote(
    pipe,
    X_example: pd.DataFrame,
    threshold: float,
    candidate_metrics: dict,
    scale_pos_weight: float,
    accepted: bool,
    checks: list[str],
    promote: bool,
    tracking_uri: str,
    model_name: str,
) -> dict:
    """Log candidate as a new MLflow version; promote @validated ONLY if allowed."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    sample = X_example[FEATURES].iloc[:5].copy()
    sample[NUMERIC_FEATURES] = sample[NUMERIC_FEATURES].astype("float64")
    signature = infer_signature(
        sample,
        pd.DataFrame({"failure_probability": pipe.predict_proba(sample)[:, 1]}),
    )

    with mlflow.start_run(run_name="retrain_candidate") as run_:
        mlflow.log_param("decision_threshold", float(threshold))
        mlflow.log_param("cost_fn", COST_FN)
        mlflow.log_param("cost_fp", COST_FP)
        mlflow.log_param("scale_pos_weight", float(scale_pos_weight))
        mlflow.log_param("model", "XGBClassifier")
        mlflow.log_param("retrain_accepted", accepted)

        for key in ("precision", "recall", "f1", "pr_auc", "roc_auc", "cost"):
            value = candidate_metrics[key]
            if value is not None and not pd.isna(value):
                mlflow.log_metric(f"test_{key}", float(value))

        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            input_example=sample,
            registered_model_name=model_name,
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
        client.set_model_version_tag(
            model_name, version, "retrain_accepted", str(accepted).lower()
        )
        client.set_model_version_tag(
            model_name, version, "retrain_summary", " | ".join(checks)[:250]
        )

        promoted = False
        if accepted and promote:
            client.set_registered_model_alias(model_name, VALIDATED_ALIAS, version)
            promoted = True

        return {
            "run_id": run_.info.run_id,
            "model_name": model_name,
            "version": version,
            "promoted": promoted,
            "threshold": float(threshold),
            "accepted": accepted,
            "checks": checks,
        }


def retrain(
    data_path: Path = RAW_DATA_PATH,
    tracking_uri: str | None = None,
    model_name: str = REGISTERED_MODEL_NAME,
    promote: bool = True,
) -> dict:
    """Run full controlled retraining pipeline and return decision summary."""
    tracking_uri = tracking_uri or default_tracking_uri()

    # Reuse Person A's data loading and quality validation.
    df = load_data(Path(data_path))
    validate_data(df)

    # Same deterministic split used by threshold.run() (via RANDOM_STATE & stratify).
    X, y = prepare_xy(df)
    _, X_test, _, y_test = split_data(X, y)

    current_metrics, current_meta = _evaluate_current_model(
        X_test, y_test, model_name=model_name, tracking_uri=tracking_uri
    )

    result = run(df)
    chosen = result["comparison"]
    chosen = chosen[chosen["threshold"] == result["best_threshold"]].iloc[0]
    candidate_metrics = {
        "precision": float(chosen["precision"]),
        "recall": float(chosen["recall"]),
        "f1": float(chosen["f1"]),
        "pr_auc": float(chosen["pr_auc"]),
        "roc_auc": float(chosen["roc_auc"]),
        "cost": float(chosen["cost"]),
    }

    accepted, checks = check_acceptance_criteria(candidate_metrics, current_metrics)

    reg_info = _log_candidate_and_maybe_promote(
        pipe=result["pipe"],
        X_example=result["X_train"],
        threshold=result["best_threshold"],
        candidate_metrics=candidate_metrics,
        scale_pos_weight=result["scale_pos_weight"],
        accepted=accepted,
        checks=checks,
        promote=promote,
        tracking_uri=tracking_uri,
        model_name=model_name,
    )

    return {
        **reg_info,
        "candidate_metrics": candidate_metrics,
        "current_metrics": current_metrics,
        "current_meta": current_meta,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled XGBoost retraining with MLflow acceptance criteria."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to AI4I CSV dataset (default: data/raw/ai4i2020.csv).",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Log candidate and run checks, but never move the @validated alias.",
    )
    parser.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="Exit with status code 1 if the candidate is rejected.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = retrain(
        data_path=args.data_path,
        tracking_uri=args.tracking_uri,
        promote=not args.no_promote,
    )
    print("=== Controlled Retraining Summary ===")
    print(f"Candidate: {summary['model_name']} v{summary['version']} (threshold={summary['threshold']:.2f})")
    if summary["current_meta"]:
        print(f"Compared against: v{summary['current_meta']['version']} (@{VALIDATED_ALIAS})")
    else:
        print(f"Compared against: none (no @{VALIDATED_ALIAS} model yet)")
    for line in summary["checks"]:
        print(f"  {line}")
    verdict = "ACCEPTED" if summary["accepted"] else "REJECTED"
    print(f"Verdict: {verdict} | Promoted @{VALIDATED_ALIAS}: {summary['promoted']}")
    if args.fail_on_reject and not summary["accepted"]:
        raise SystemExit(1)
