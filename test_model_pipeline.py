import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import model_pipeline as ml


@pytest.fixture
def data(tmp_path):
    csv = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "Surname": ["A"] * 10,
            "Geography": ["TN"] * 10,
            "Gender": ["Female", "Male"] * 5,
            "RowNumber": range(10),
            "CustomerId": range(10),
            "Age": range(20, 30),
            "Exited": [0, 1] * 5,
        }
    ).to_csv(csv, index=False)
    return csv


@pytest.fixture
def model():
    return DummyClassifier(strategy="constant", constant=1).fit([[0], [1]], [0, 1])


def test_prepare(data, tmp_path):
    train, test, y_train, y_test = ml.prepare_data(data, tmp_path / "s")
    assert train.shape == (8, 2) and test.shape == (2, 2)
    assert len(y_train) == 8 and len(y_test) == 2
    assert np.allclose(train.mean(axis=0), 0)
    assert (tmp_path / "s").is_file()


def test_prepare_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ml.prepare_data(tmp_path / "absent")


def test_train():
    fitted = ml.train_model([[0], [1]], [0, 1])
    assert fitted.classes_.tolist() == [0, 1]


def test_train_empty():
    with pytest.raises(ValueError):
        ml.train_model([], [])


def test_evaluate(model):
    assert ml.evaluate_model(model, [[0], [1]], [1, 0]) == 0.5


def test_evaluate_mismatch(model):
    with pytest.raises(ValueError):
        ml.evaluate_model(model, [[0]], [1, 0])


def test_save(model, tmp_path):
    path = tmp_path / "model"
    ml.save_model(model, path)
    assert path.is_file()


def test_save_missing_directory(model, tmp_path):
    with pytest.raises(FileNotFoundError):
        ml.save_model(model, tmp_path / "absent" / "model")


def test_load(model, tmp_path):
    path = tmp_path / "model"
    ml.save_model(model, path)
    assert ml.load_model(path).predict([[0]]).tolist() == [1]


def test_load_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ml.load_model(tmp_path / "absent")


def test_predict(model, tmp_path):
    path = tmp_path / "model"
    ml.save_model(model, path)
    assert ml.predict([[0], [1]], path).tolist() == [1, 1]


def test_predict_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ml.predict([[1]], tmp_path / "absent")


def test_prepare_reuses_scaler(data, tmp_path):
    path = tmp_path / "s"
    ml.prepare_data(data, path)
    previous = path.read_bytes()
    frame = pd.read_csv(data)
    frame["Age"] += 100
    frame.to_csv(data, index=False)
    x, _, _, _ = ml.prepare_data(data, path, fit_scaler=False)
    assert x[:, 1].mean() > 1 and path.read_bytes() == previous
