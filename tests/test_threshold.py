"""Tests unitaires du coût métier et du choix de seuil (pas le dataset réel)."""
import numpy as np

from src.modeling.threshold import choose_threshold, total_cost


def test_total_cost_counts_fn_and_fp():
    # y_true : panne, panne, OK, OK
    # proba  : 0.9  , 0.1  , 0.8, 0.2
    # seuil 0.5 -> pred : 1, 0, 1, 0  => FN=1, FP=1, TP=1, TN=1
    y_true = np.array([1, 1, 0, 0])
    y_proba = np.array([0.9, 0.1, 0.8, 0.2])
    assert total_cost(y_true, y_proba, threshold=0.5, cost_fn=10.0, cost_fp=1.0) == 11.0
    assert total_cost(y_true, y_proba, threshold=0.5, cost_fn=1.0, cost_fp=1.0) == 2.0


def test_higher_fn_cost_gives_threshold_less_or_equal():
    # Un positif « difficile » à 0.25 : si FN est peu cher on le rate
    # (seuil haut) ; s'il est très cher on baisse le seuil pour l'attraper.
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_proba = np.array(
        [0.95, 0.70, 0.45, 0.25, 0.40, 0.30, 0.20, 0.15, 0.10, 0.08, 0.05, 0.02]
    )
    t_low_fn, _ = choose_threshold(y_true, y_proba, cost_fn=1.0, cost_fp=1.0)
    t_high_fn, _ = choose_threshold(y_true, y_proba, cost_fn=20.0, cost_fp=1.0)
    assert t_high_fn <= t_low_fn
