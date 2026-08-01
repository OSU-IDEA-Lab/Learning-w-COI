from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(features: pd.DataFrame, *, feature_mode: str = "all") -> ColumnTransformer:
    if feature_mode not in {"all", "numeric"}:
        raise ValueError("feature_mode must be 'all' or 'numeric'.")
    numeric_columns = list(features.select_dtypes(include=["number", "bool"]).columns)
    categorical_columns = [] if feature_mode == "numeric" else [
        column for column in features.columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _make_one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError("At least one feature column is required to build a preprocessor.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def transform_features(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    train_array = preprocessor.fit_transform(X_train)
    test_array = preprocessor.transform(X_test)
    return np.asarray(train_array, dtype=float), np.asarray(test_array, dtype=float)


def encode_classification_targets(
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[LabelEncoder, np.ndarray, np.ndarray]:
    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train.astype(str))
    y_test_encoded = encoder.transform(y_test.astype(str))
    return encoder, y_train_encoded.astype(int), y_test_encoded.astype(int)
