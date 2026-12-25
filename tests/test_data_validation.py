import pandas as pd
import pytest

from src.data.validate_data import validate_data


@pytest.fixture
def valid_df():
    """Prépare un petit dataset valide pour les tests."""
    return pd.DataFrame(
        {
            "Type": ["L"],
            "Air temperature [K]": [298.1],
            "Process temperature [K]": [308.6],
            "Rotational speed [rpm]": [1551],
            "Torque [Nm]": [42.8],
            "Tool wear [min]": [0],
            "Machine failure": [0],
        }
    )


def test_accepts_valid_dataframe(valid_df):
    """Un dataset correct ne doit pas déclencher d'erreur."""
    assert validate_data(valid_df) is None


def test_rejects_empty_dataframe(valid_df):
    """Un dataset sans lignes doit être rejeté."""
    empty_df = valid_df.iloc[0:0]

    with pytest.raises(ValueError, match="at least one row"):
        validate_data(empty_df)


def test_rejects_missing_column(valid_df):
    """Une colonne nécessaire absente doit être signalée."""
    df_without_torque = valid_df.drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError, match="missing required columns"):
        validate_data(df_without_torque)


def test_rejects_missing_values(valid_df):
    """Une valeur vide dans une colonne nécessaire doit être signalée."""
    df_with_missing_value = valid_df.copy()
    df_with_missing_value.loc[0, "Tool wear [min]"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_data(df_with_missing_value)


def test_rejects_invalid_machine_failure_value(valid_df):
    """La cible doit contenir seulement 0 ou 1."""
    df_with_invalid_target = valid_df.copy()
    df_with_invalid_target.loc[0, "Machine failure"] = 2

    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_data(df_with_invalid_target)