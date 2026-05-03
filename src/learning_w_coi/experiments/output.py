from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def make_run_id(label: str | None = None, *, timestamp: datetime | None = None) -> str:
    timestamp = timestamp or datetime.now()
    stem = timestamp.strftime("%Y%m%d_%H%M%S")
    if label:
        safe_label = "".join(
            char if char.isalnum() or char in {"-", "_", "."} else "_"
            for char in label.strip().replace(" ", "_")
        ).strip("_")
        if safe_label:
            return f"{stem}__{safe_label}"
    return stem


def config_to_jsonable(config: object) -> dict[str, Any]:
    if not is_dataclass(config):
        raise TypeError("config must be a dataclass instance.")
    return _jsonable(asdict(config))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def git_commit_sha(cwd: str | Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def prepare_run_output_dir(
    output_dir: str | Path,
    *,
    experiment_type: str,
    run_id: str | None = None,
) -> Path:
    root = Path(output_dir)
    if run_id is None:
        run_id = make_run_id(experiment_type)
    run_dir = root / experiment_type / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_run_metadata(
    run_dir: str | Path,
    *,
    experiment_type: str,
    config: object,
    data_files: list[Path],
    plot_files: list[Path] | None = None,
    artifact_files: list[Path] | None = None,
    external_artifact_files: list[Path] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Path]:
    run_path = Path(run_dir)
    config_path = run_path / "config.json"
    manifest_path = run_path / "manifest.json"

    config_payload = config_to_jsonable(config)
    config_path.write_text(json.dumps(config_payload, indent=2, sort_keys=True) + "\n")

    manifest: dict[str, Any] = {
        "experiment_type": experiment_type,
        "run_id": run_path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_sha(Path.cwd()),
        "config_file": config_path.name,
        "data_files": [str(path.relative_to(run_path)) for path in data_files],
        "plot_files": [str(path.relative_to(run_path)) for path in (plot_files or [])],
        "artifact_files": [str(path.relative_to(run_path)) for path in (artifact_files or [])],
        "external_artifact_files": [str(path) for path in (external_artifact_files or [])],
    }
    if extra:
        manifest.update(_jsonable(extra))

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"config_file": config_path, "manifest_file": manifest_path}


def write_prior_bank_artifacts(
    run_dir: str | Path,
    artifacts: list[dict[str, Any]],
) -> list[Path]:
    run_path = Path(run_dir)
    written: list[Path] = []
    for artifact in artifacts:
        weights = np.asarray(artifact["weights"], dtype=float)
        dataset = _safe_path_part(str(artifact["dataset"]))
        model = _safe_path_part(str(artifact["model"]))
        representation = _safe_path_part(str(artifact.get("representation", "full")))
        run_index = int(artifact["run"])
        pca_dim = int(artifact.get("pca_dim", 0))
        suffix = f"run_{run_index:03d}_{representation}"
        if representation == "pca":
            suffix += f"_pca_{pca_dim}"
        artifact_dir = run_path / "prior_banks" / dataset / model
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / f"{suffix}.npz"
        metadata = {key: value for key, value in artifact.items() if key != "weights"}
        np.savez_compressed(
            path,
            weights=weights,
            metadata=np.array(json.dumps(_jsonable(metadata), sort_keys=True)),
        )
        written.append(path)
    return written


def _safe_path_part(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)
    return cleaned.strip("._") or "value"
