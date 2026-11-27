"""Tests unitaires du pipeline."""
from pathlib import Path

import model_pipeline as mp


def test_csv_present():
    assert Path("Churn_Modelling.csv").exists()


def test_prepare_data_shapes():
    x_train, x_test, y_train, y_test = mp.prepare_data()
    assert x_train.shape[1] == 11
    assert len(x_train) == 8000
    assert len(x_test) == 2000
