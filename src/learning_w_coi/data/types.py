from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str | None = None
    target: str | None = None
    task: str = "classification"


@dataclass
class DatasetBundle:
    X: pd.DataFrame
    y: pd.Series
    task: str
    feature_names: list[str]
    target_name: str
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def dataset_name(self) -> str:
        value = self.metadata.get("name", self.target_name)
        return str(value)

    @property
    def source_path(self) -> Path | None:
        path = self.metadata.get("source_path")
        if path is None:
            return None
        return Path(path)
