from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from sklearn.datasets import load_breast_cancer, load_wine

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
    "breast_cancer": {
        "loader": "_load_breast_cancer",
        "task": "classification",
        "source": "sklearn",
    },
    "wine": {
        "loader": "_load_wine",
        "task": "classification",
        "source": "sklearn",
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


def _load_breast_cancer(cache_dir: str | Path) -> DatasetBundle:
    del cache_dir
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()
    class_labels = [str(name) for name in dataset.target_names]
    return _normalize_bundle(
        X,
        y,
        name="breast_cancer",
        target_name="target",
        source="sklearn",
        extra_metadata={"class_labels": class_labels},
    )


def _load_wine(cache_dir: str | Path) -> DatasetBundle:
    del cache_dir
    dataset = load_wine(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()
    class_labels = [str(name) for name in dataset.target_names]
    return _normalize_bundle(
        X,
        y,
        name="wine",
        target_name="target",
        source="sklearn",
        extra_metadata={"class_labels": class_labels},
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
