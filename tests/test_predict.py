"""Registry MLflow + prédiction (dossier temporaire, pas le mlruns du projet)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import FEATURES
from src.data.preprocess import build_pipeline, prepare_xy
from src.modeling.predict import load_registered_model, predict_failure, validate_features
from src.modeling.register_model import THRESHOLD_TAG, log_and_register


@pytest.fixture
def tiny_xy():
    rng = np.random.default_rng(0)
    n = 80
    raw = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": np.r_[np.ones(16, dtype=int), np.zeros(n - 16, dtype=int)],
            "TWF": 0,
            "HDF": 0,
            "PWF": 0,
            "OSF": 0,
            "RNF": 0,
            "UDI": range(n),
            "Product ID": [f"M{i}" for i in range(n)],
        }
    )
    return prepare_xy(raw)


def test_validate_features_rejects_missing_column(tiny_xy):
    X, _ = tiny_xy
    with pytest.raises(ValueError, match="manquantes"):
        validate_features(X.drop(columns=["torque_nm"]))


def test_validate_features_keeps_only_safe_names(tiny_xy):
    X, _ = tiny_xy
    out = validate_features(X)
    assert list(out.columns) == FEATURES


def test_load_registered_model_and_predict(tmp_path, tiny_xy):
    X, y = tiny_xy
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)
    threshold = 0.6
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    info = log_and_register(
        pipe=pipe,
        X_example=X,
        threshold=threshold,
        params={"model": "LogisticRegression"},
        metrics={"test_recall": 0.5},
        tracking_uri=tracking_uri,
        model_name="test_ai4i_model",
    )
    assert info["version"]
    assert THRESHOLD_TAG  # tag name used when loading

    model, loaded_t, meta = load_registered_model(
        model_name="test_ai4i_model",
        tracking_uri=tracking_uri,
    )
    assert loaded_t == pytest.approx(threshold)
    assert str(meta["version"]) == str(info["version"])

    sample = X.iloc[:3]
    preds = predict_failure(model, sample, loaded_t)
    assert list(preds.columns) == ["machine_failure_pred", "failure_probability"]
    assert len(preds) == 3
    assert ((preds["failure_probability"] >= 0) & (preds["failure_probability"] <= 1)).all()
    assert set(preds["machine_failure_pred"].unique()) <= {0, 1}
    # le seuil métier, pas 0.5 : classe = 1 ssi proba >= 0.6
    np.testing.assert_array_equal(
        preds["machine_failure_pred"].to_numpy(),
        (preds["failure_probability"] >= threshold).astype(int).to_numpy(),
    )
