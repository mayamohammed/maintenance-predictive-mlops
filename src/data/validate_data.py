import pandas as pd


REQUIRED_COLUMNS = {
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
}


def validate_data(data: pd.DataFrame) -> None:
    if data is None:
        raise ValueError("Dataset must contain at least one row.")

    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    if data.empty:
        raise ValueError("Dataset must contain at least one row.")

    missing_values = data[list(REQUIRED_COLUMNS)].columns[
        data[list(REQUIRED_COLUMNS)].isna().any()
    ].tolist()
    if missing_values:
        raise ValueError(
            f"Dataset contains missing values in required columns: "
            f"{', '.join(missing_values)}"
        )

    if not data["Machine failure"].isin([0, 1]).all():
        raise ValueError("'Machine failure' must contain only 0 or 1.")