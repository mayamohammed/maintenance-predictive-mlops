"""Préparation des données : sélection de X/y et pipeline de preprocessing.

Règle d'or : le preprocessor est un objet NON ENTRAÎNÉ. Il est appris
(fit) uniquement sur le train, à l'intérieur d'un Pipeline, jamais sur
tout le jeu de données -> pas de fuite d'information du test vers le train.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RENAME_MAP,
    TARGET,
    TEST_SIZE,
)


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Renomme les colonnes, ne garde que les features utiles et la cible.

    Les colonnes TWF/HDF/PWF/OSF/RNF et les identifiants sont exclus
    simplement parce qu'ils ne figurent pas dans FEATURES.
    """
    df = df.rename(columns=RENAME_MAP)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Retourne un preprocessor non entraîné (à mettre dans un Pipeline)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def split_data(X: pd.DataFrame, y: pd.Series):
    """Split train/test STRATIFIÉ : le taux de pannes est le même dans les deux."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def build_pipeline(model) -> Pipeline:
    """Pipeline complet : preprocessing + modèle.

    En appelant pipeline.fit(X_train, y_train), le scaler et l'encoder sont
    appris sur le train uniquement. Le même objet sera sauvegardé (MLflow)
    et utilisé par l'API : on évite tout écart entre entraînement et production.
    """
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])