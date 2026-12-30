"""Constantes partagées par tout le projet (A et B s'accordent ici)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Noms d'origine -> noms "sûrs" (sans crochets, que XGBoost/MLflow n'aiment pas)
RENAME_MAP = {
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
}

TARGET = "machine_failure"
CATEGORICAL_FEATURES = ["type"]
NUMERIC_FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rot_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Colonnes à ne JAMAIS utiliser comme entrées
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # causes de la défaillance
ID_COLUMNS = ["UDI", "Product ID"]                      # identifiants