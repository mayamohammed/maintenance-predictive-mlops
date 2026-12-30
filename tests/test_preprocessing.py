import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, LEAKAGE_COLUMNS, ID_COLUMNS, TARGET
from src.data.preprocess import build_preprocessor, prepare_xy


@pytest.fixture
def raw_df():
    rng = np.random.default_rng(0)
    n = 100
    return pd.DataFrame(
        {
            "UDI": range(n),
            "Product ID": [f"M{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": rng.integers(0, 2, n),
            "TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0,
        }
    )


def test_no_leakage_or_id_columns_in_X(raw_df):
    X, _ = prepare_xy(raw_df)
    assert list(X.columns) == FEATURES
    for col in LEAKAGE_COLUMNS + ID_COLUMNS:
        assert col not in X.columns
    assert TARGET not in X.columns


def test_missing_column_raises(raw_df):
    with pytest.raises(ValueError):
        prepare_xy(raw_df.drop(columns=["Torque [Nm]"]))


def test_preprocessor_fits_on_train_only(raw_df):
    X, _ = prepare_xy(raw_df)
    X_train, X_test = X.iloc[:80], X.iloc[80:]
    pre = build_preprocessor().fit(X_train)
    scaler = pre.named_transformers_["num"]
    # la moyenne apprise est celle du train, pas celle de tout le jeu
    np.testing.assert_allclose(scaler.mean_, X_train[scaler.feature_names_in_].mean())
    assert pre.transform(X_test).shape[0] == 20


def test_unseen_category_does_not_crash(raw_df):
    X, _ = prepare_xy(raw_df)
    pre = build_preprocessor().fit(X)
    X_new = X.iloc[:1].copy()
    X_new["type"] = "Z"
    assert pre.transform(X_new).shape[0] == 1


# ---- tests de bout en bout (pipeline complet) ----
from sklearn.linear_model import LogisticRegression

from src.data.preprocess import build_pipeline, split_data
from src.modeling.evaluate import compute_metrics


@pytest.fixture
def imbalanced_df(raw_df):
    rng = np.random.default_rng(1)
    raw_df["Machine failure"] = (rng.random(len(raw_df)) < 0.1).astype(int)
    raw_df.loc[:9, "Machine failure"] = 1  # garantit des positifs
    return raw_df


def test_split_is_stratified(imbalanced_df):
    X, y = prepare_xy(imbalanced_df)
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03
    assert len(X_tr) + len(X_te) == len(X)


def test_pipeline_end_to_end(imbalanced_df):
    X, y = prepare_xy(imbalanced_df)
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=500))
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    assert proba.shape == (len(X_te),)
    assert ((proba >= 0) & (proba <= 1)).all()
    m = compute_metrics(y_te, proba)
    assert {"precision", "recall", "f1", "pr_auc", "roc_auc"} <= m.keys()
    