from __future__ import annotations

import pandas as pd

from learning_w_coi.data import build_preprocessor, encode_classification_targets, load_dataset, transform_features


class MockResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        return None


def test_load_credit_approval_uses_cache(monkeypatch, tmp_path):
    sample = "\n".join(
        [
            "b,30.83,0,u,g,w,v,1.25,t,t,1,f,g,202,0,+",
            "a,58.67,4.46,u,g,q,h,3.04,t,t,6,f,g,43,560,-",
        ]
    )
    calls = {"count": 0}

    def fake_get(url, timeout):
        calls["count"] += 1
        assert "credit-screening/crx.data" in url
        assert timeout == 60
        return MockResponse(sample)

    monkeypatch.setattr("learning_w_coi.data.loaders.requests.get", fake_get)
    bundle = load_dataset(name="credit_approval", cache_dir=tmp_path)
    assert bundle.X.shape == (2, 15)
    assert bundle.target_name == "A16"
    assert list(bundle.y.astype(str)) == ["+", "-"]

    bundle_again = load_dataset(name="credit_approval", cache_dir=tmp_path)
    assert bundle_again.X.shape == (2, 15)
    assert calls["count"] == 1


def test_load_adult_mocked(monkeypatch, tmp_path):
    sample = "\n".join(
        [
            "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K",
            "50, Self-emp-not-inc, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial, Husband, White, Male, 0, 0, 13, United-States, >50K",
        ]
    )

    def fake_get(url, timeout):
        assert "adult/adult.data" in url
        assert timeout == 60
        return MockResponse(sample)

    monkeypatch.setattr("learning_w_coi.data.loaders.requests.get", fake_get)
    bundle = load_dataset(name="adult", cache_dir=tmp_path)
    assert bundle.X.shape == (2, 14)
    assert bundle.target_name == "income"
    assert set(bundle.y.astype(str)) == {"<=50K", ">50K"}


def test_load_prosper_from_cache(tmp_path):
    frame = pd.DataFrame(
        {
            "LoanOriginalAmount": [5000, 7000, 9000, 11000],
            "EmploymentStatus": ["Employed", "Self-employed", "Employed", "Other"],
            "ListingKey": ["a", "b", "c", "d"],
            "ProsperRating (Alpha)": ["A", "B", "C", "D"],
            "ProsperScore": [1.0, None, 4.0, 11.0],
        }
    )
    frame.to_csv(tmp_path / "prosperLoanData.csv", index=False)

    bundle = load_dataset(name="prosper", cache_dir=tmp_path)
    assert bundle.X.shape == (3, 2)
    assert "ListingKey" not in bundle.X.columns
    assert "ProsperRating (Alpha)" not in bundle.X.columns
    assert bundle.target_name == "ProsperScore"
    assert list(bundle.y.astype(str)) == ["1", "4", "11"]
    assert bundle.metadata["class_labels"] == ["1", "4", "11"]


def test_load_bar_pass_prediction_from_cache(tmp_path):
    frame = pd.DataFrame(
        {
            "ID": [101, 102, 103, 104],
            "lsat": [155.0, 160.0, 150.0, 170.0],
            "ugpa": [3.1, 3.5, 2.9, 3.8],
            "race1": ["white", "black", "hisp", "asian"],
            "bar": ["PASS", "FAIL", "PASS", "PASS"],
            "bar_passed": [1, 0, 1, 1],
            "bar1": ["PASS", "FAIL", "PASS", "PASS"],
            "bar2": [None, "FAIL", None, None],
            "dnn_bar_pass_prediction": [0.9, 0.2, 0.8, 0.95],
            "pass_bar": [1, 0, 1, 1],
        }
    )
    frame.to_csv(tmp_path / "bar_pass_prediction.csv", index=False)

    bundle = load_dataset(name="bar_pass_prediction", cache_dir=tmp_path)
    assert bundle.X.shape == (4, 3)
    assert bundle.target_name == "pass_bar"
    assert list(bundle.y.astype(str)) == ["1", "0", "1", "1"]
    assert "ID" not in bundle.X.columns
    assert "bar" not in bundle.X.columns
    assert "bar_passed" not in bundle.X.columns
    assert "bar1" not in bundle.X.columns
    assert "bar2" not in bundle.X.columns
    assert "dnn_bar_pass_prediction" not in bundle.X.columns
    assert bundle.metadata["class_labels"] == ["0", "1"]


def test_local_loader_and_preprocessor(tmp_path):
    frame = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "income_band": ["low", "high", "high", "low"],
            "city": ["a", "b", "a", None],
            "label": ["yes", "no", "yes", "no"],
        }
    )
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)

    bundle = load_dataset(path=str(path), target="label")
    preprocessor = build_preprocessor(bundle.X)
    X_train, X_test = transform_features(preprocessor, bundle.X.iloc[:3], bundle.X.iloc[3:])
    _, y_train, y_test = encode_classification_targets(bundle.y.iloc[:3], bundle.y.iloc[3:])

    assert X_train.shape[0] == 3
    assert X_test.shape[0] == 1
    assert X_train.shape[1] >= 3
    assert list(y_train) == [1, 0, 1]
    assert list(y_test) == [0]
