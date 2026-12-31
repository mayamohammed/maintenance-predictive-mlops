"""Unit tests for controlled retraining acceptance criteria (Week 6, Person B)."""
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from scripts.retrain import (
    _log_candidate_and_maybe_promote,
    check_acceptance_criteria,
)
from src.data.preprocess import build_pipeline, prepare_xy
from src.modeling.register_model import VALIDATED_ALIAS


def test_accepts_first_model_above_floors():
    accepted, checks = check_acceptance_criteria(
        candidate={"pr_auc": 0.72, "recall": 0.80, "cost": 160.0},
        current=None,
    )
    assert accepted is True
    assert any("no existing" in c for c in checks)


def test_rejects_first_model_below_floors():
    accepted, checks = check_acceptance_criteria(
        candidate={"pr_auc": 0.30, "recall": 0.50, "cost": 400.0},
        current=None,
    )
    assert accepted is False
    assert sum(c.startswith("FAIL:") for c in checks) == 2


def test_accepts_candidate_without_regression():
    current = {"pr_auc": 0.75, "recall": 0.80, "cost": 169.0}
    candidate = {"pr_auc": 0.74, "recall": 0.78, "cost": 175.0}
    accepted, checks = check_acceptance_criteria(candidate, current)
    assert accepted is True
    assert not any(c.startswith("FAIL:") for c in checks)


def test_rejects_candidate_on_pr_auc_drop():
    current = {"pr_auc": 0.75, "recall": 0.80, "cost": 169.0}
    candidate = {"pr_auc": 0.70, "recall": 0.80, "cost": 169.0}
    accepted, checks = check_acceptance_criteria(candidate, current)
    assert accepted is False
    assert any(c.startswith("FAIL: pr_auc") for c in checks)


def test_rejects_candidate_on_cost_increase():
    current = {"pr_auc": 0.75, "recall": 0.80, "cost": 100.0}
    candidate = {"pr_auc": 0.75, "recall": 0.80, "cost": 120.0}
    accepted, checks = check_acceptance_criteria(candidate, current)
    assert accepted is False
    assert any(c.startswith("FAIL: cost") for c in checks)


def test_rejected_candidate_does_not_move_validated_alias(tmp_path):
    rng = np.random.default_rng(1)
    n = 60
    raw = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": np.r_[np.ones(12, dtype=int), np.zeros(n - 12, dtype=int)],
        }
    )
    X, y = prepare_xy(raw)
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    model_name = "test_retrain_model"
    metrics = {
        "precision": 0.65,
        "recall": 0.80,
        "f1": 0.72,
        "pr_auc": 0.75,
        "roc_auc": 0.90,
        "cost": 160.0,
    }

    # v1 accepted and promoted
    v1 = _log_candidate_and_maybe_promote(
        pipe=pipe,
        X_example=X,
        threshold=0.60,
        candidate_metrics=metrics,
        scale_pos_weight=4.0,
        accepted=True,
        checks=["PASS: baseline"],
        promote=True,
        tracking_uri=uri,
        model_name=model_name,
    )
    assert v1["promoted"] is True

    # v2 rejected -> must NOT move @validated away from v1
    v2 = _log_candidate_and_maybe_promote(
        pipe=pipe,
        X_example=X,
        threshold=0.60,
        candidate_metrics={**metrics, "recall": 0.40},
        scale_pos_weight=4.0,
        accepted=False,
        checks=["FAIL: recall"],
        promote=True,
        tracking_uri=uri,
        model_name=model_name,
    )
    assert v2["promoted"] is False
    assert v2["version"] != v1["version"]

    client = MlflowClient(tracking_uri=uri)
    mv = client.get_model_version_by_alias(model_name, VALIDATED_ALIAS)
    assert str(mv.version) == str(v1["version"])
