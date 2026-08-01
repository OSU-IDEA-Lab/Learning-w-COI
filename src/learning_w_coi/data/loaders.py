from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from learning_w_coi.data.types import DatasetBundle

ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

CREDIT_COLUMNS = [f"A{i}" for i in range(1, 17)]
GERMAN_CREDIT_COLUMNS = [f"A{i}" for i in range(1, 21)] + ["class"]
PROSPER_TARGET = "ProsperScore"
PROSPER_EXCLUDED_FEATURES = [
    "ListingKey",
    "ListingNumber",
    "ListingCreationDate",
    "CreditGrade",
    "LoanStatus",
    "ClosedDate",
    "DateCreditPulled",
    "FirstRecordedCreditLine",
    "GroupKey",
    "LoanKey",
    "LoanNumber",
    "LoanOriginationDate",
    "LoanOriginationQuarter",
    "MemberKey",
    "ProsperRating (numeric)",
    "ProsperRating (Alpha)",
]
BAR_PASS_TARGET = "pass_bar"
BAR_PASS_EXCLUDED_FEATURES = [
    "ID",
    "bar",
    "bar_passed",
    "bar1",
    "bar1_yr",
    "bar2",
    "bar2_yr",
    "dnn_bar_pass_prediction",
]

BUILTIN_DATASETS = {
    "credit_approval": {
        "loader": "_load_credit_approval",
        "task": "classification",
        "source": "uci",
    },
    "adult": {
        "loader": "_load_adult",
        "task": "classification",
        "source": "uci",
    },
    "german_credit": {
        "loader": "_load_german_credit",
        "task": "classification",
        "source": "uci",
    },
    "prosper": {
        "loader": "_load_prosper",
        "task": "classification",
        "source": "local_cache",
    },
    "bar_pass_prediction": {
        "loader": "_load_bar_pass_prediction",
        "task": "classification",
        "source": "local_cache",
    },
}


def _ensure_cache_dir(cache_dir: str | Path) -> Path:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def _download_text(url: str, destination: Path, timeout: int = 60) -> str:
    if destination.exists():
        return destination.read_text()

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    text = response.text
    destination.write_text(text)
    return text


def _normalize_bundle(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    name: str,
    target_name: str,
    source: str,
    task: str = "classification",
    source_path: str | None = None,
    extra_metadata: dict[str, object] | None = None,
) -> DatasetBundle:
    X = X.copy()
    X.columns = [str(column) for column in X.columns]
    y = y.copy().rename(target_name)
    y.index = X.index
    metadata: dict[str, object] = {
        "name": name,
        "source": source,
    }
    if source_path is not None:
        metadata["source_path"] = source_path
    if extra_metadata:
        metadata.update(extra_metadata)

    return DatasetBundle(
        X=X,
        y=y,
        task=task,
        feature_names=list(X.columns),
        target_name=target_name,
        metadata=metadata,
    )


def _load_credit_approval(cache_dir: str | Path) -> DatasetBundle:
    cache_path = _ensure_cache_dir(cache_dir)
    data_path = cache_path / "credit_approval_crx.data"
    text = _download_text(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data",
        data_path,
    )
    frame = pd.read_csv(
        StringIO(text),
        header=None,
        names=CREDIT_COLUMNS,
        na_values=["?"],
    )
    return _normalize_bundle(
        frame.drop(columns=["A16"]),
        frame["A16"].astype(str),
        name="credit_approval",
        target_name="A16",
        source="uci",
        source_path=str(data_path),
        extra_metadata={"uci_url": "https://archive.ics.uci.edu/dataset/27"},
    )


def _load_adult(cache_dir: str | Path) -> DatasetBundle:
    cache_path = _ensure_cache_dir(cache_dir)
    data_path = cache_path / "adult.data"
    text = _download_text(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        data_path,
    )
    frame = pd.read_csv(
        StringIO(text),
        header=None,
        names=ADULT_COLUMNS,
        skipinitialspace=True,
        na_values=["?"],
    )
    frame = frame.dropna(how="all")
    return _normalize_bundle(
        frame.drop(columns=["income"]),
        frame["income"].astype(str),
        name="adult",
        target_name="income",
        source="uci",
        source_path=str(data_path),
        extra_metadata={"uci_url": "https://www.archive.ics.uci.edu/ml/datasets/Adult"},
    )


def _load_german_credit(cache_dir: str | Path) -> DatasetBundle:
    cache_path = _ensure_cache_dir(cache_dir)
    data_path = cache_path / "german.data"
    text = _download_text(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
        data_path,
    )
    frame = pd.read_csv(
        StringIO(text),
        sep=r"\s+",
        header=None,
        names=GERMAN_CREDIT_COLUMNS,
    )
    y = frame["class"].astype(int).astype(str)
    return _normalize_bundle(
        frame.drop(columns=["class"]),
        y,
        name="german_credit",
        target_name="class",
        source="uci",
        source_path=str(data_path),
        extra_metadata={
            "uci_url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
            "class_labels": ["1", "2"],
            "class_description": {"1": "good credit risk", "2": "bad credit risk"},
        },
    )


def _load_prosper(cache_dir: str | Path) -> DatasetBundle:
    cache_path = _ensure_cache_dir(cache_dir)
    data_path = cache_path / "prosperLoanData.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Prosper dataset not found at {data_path}. "
            "Place prosperLoanData.csv in the cache directory or pass it as a local dataset."
        )

    frame = pd.read_csv(data_path)
    if PROSPER_TARGET not in frame.columns:
        raise ValueError(f"Prosper target column {PROSPER_TARGET!r} was not found in {data_path}.")

    frame = frame.dropna(subset=[PROSPER_TARGET]).copy()
    y = frame[PROSPER_TARGET].astype(int).astype(str)
    drop_columns = [PROSPER_TARGET] + [column for column in PROSPER_EXCLUDED_FEATURES if column in frame.columns]
    X = frame.drop(columns=drop_columns).copy()
    return _normalize_bundle(
        X,
        y,
        name="prosper",
        target_name=PROSPER_TARGET,
        source="local_cache",
        source_path=str(data_path),
        extra_metadata={
            "class_labels": sorted(y.unique(), key=int),
            "excluded_features": [column for column in PROSPER_EXCLUDED_FEATURES if column in frame.columns],
        },
    )


def _load_bar_pass_prediction(cache_dir: str | Path) -> DatasetBundle:
    cache_path = _ensure_cache_dir(cache_dir)
    data_path = cache_path / "bar_pass_prediction.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Bar pass prediction dataset not found at {data_path}. "
            "Place bar_pass_prediction.csv in the cache directory or pass it as a local dataset."
        )

    frame = pd.read_csv(data_path)
    if BAR_PASS_TARGET not in frame.columns:
        raise ValueError(f"Bar pass target column {BAR_PASS_TARGET!r} was not found in {data_path}.")

    frame = frame.dropna(subset=[BAR_PASS_TARGET]).copy()
    y = frame[BAR_PASS_TARGET].astype(int).astype(str)
    excluded_features = [column for column in BAR_PASS_EXCLUDED_FEATURES if column in frame.columns]
    drop_columns = [BAR_PASS_TARGET] + excluded_features
    X = frame.drop(columns=drop_columns).copy()
    return _normalize_bundle(
        X,
        y,
        name="bar_pass_prediction",
        target_name=BAR_PASS_TARGET,
        source="local_cache",
        source_path=str(data_path),
        extra_metadata={
            "class_labels": sorted(y.unique(), key=int),
            "excluded_features": excluded_features,
        },
    )


def _read_local_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported local dataset format: {path.suffix}")


def _load_local_dataset(
    path: str | Path,
    *,
    target: str | None,
    task: str,
) -> DatasetBundle:
    if task != "classification":
        raise ValueError("V1 local dataset loading currently supports classification only.")
    if target is None:
        raise ValueError("A target column is required when loading a local dataset.")

    source_path = Path(path)
    frame = _read_local_frame(source_path)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} was not found in {source_path}.")

    y = frame[target].copy()
    X = frame.drop(columns=[target]).copy()
    return _normalize_bundle(
        X,
        y,
        name=source_path.stem,
        target_name=target,
        source="local",
        task=task,
        source_path=str(source_path),
    )


def load_dataset(
    name: str | None = None,
    path: str | None = None,
    target: str | None = None,
    task: str = "classification",
    cache_dir: str | Path = "data/raw",
) -> DatasetBundle:
    """Load a built-in or local dataset into a normalized tabular bundle."""
    if (name is None) == (path is None):
        raise ValueError("Provide exactly one of `name` or `path`.")

    if name is not None:
        key = name.lower()
        if key not in BUILTIN_DATASETS:
            raise ValueError(
                f"Unknown dataset {name!r}. Available built-ins: {sorted(BUILTIN_DATASETS)}"
            )
        if task != BUILTIN_DATASETS[key]["task"]:
            raise ValueError(f"Dataset {name!r} only supports task={BUILTIN_DATASETS[key]['task']!r}.")
        loader_name = str(BUILTIN_DATASETS[key]["loader"])
        loader = globals()[loader_name]
        return loader(cache_dir)

    return _load_local_dataset(path, target=target, task=task)
