import pandas as pd


REQUIRED_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
)


def validate_data(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        raise ValueError("Le DataFrame est vide.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing_columns)}.")

    if df[list(REQUIRED_COLUMNS)].isnull().values.any():
        raise ValueError("Le DataFrame contient des valeurs manquantes.")

    if not df["Machine failure"].isin([0, 1]).all():
        raise ValueError("La cible Machine failure doit contenir uniquement 0 ou 1.")