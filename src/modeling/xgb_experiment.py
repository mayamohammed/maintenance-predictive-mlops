"""Expérience XGBoost (semaine 3, partie B) : gérer le déséquilibre.

Lancer :  python -m src.modeling.xgb_experiment
"""
import pandas as pd
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, RAW_DATA_PATH
from src.data.preprocess import build_pipeline, prepare_xy, split_data
from src.modeling.evaluate import compute_metrics


def run(df: pd.DataFrame) -> pd.DataFrame:
    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Stratégie : pondérer la classe rare = (nb négatifs) / (nb positifs) du TRAIN
    ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    strategies = {
        "xgb_sans_ponderation": 1.0,
        "xgb_scale_pos_weight": float(ratio),
    }
    rows = []
    for name, spw in strategies.items():
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
        )
        pipe = build_pipeline(model).fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({"strategie": name, **compute_metrics(y_test, proba)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = run(pd.read_csv(RAW_DATA_PATH))
    print(results.round(3).to_string(index=False))