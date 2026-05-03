# ============================================================
# Empirical factorized-prior experiment
#
# Phase 1:
#   For each dataset/model/PCA dimension, train many bootstrap models and save
#   their learned parameter vectors as an empirical prior bank.
#
# Phase 2:
#   Load a prior bank, sample a bias vector b, project all weights to
#   s_j = b_hat^T w_j, solve the exact finite-prior scalar DP, and lift the
#   scalar report by revealing z exactly.
# ============================================================

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import Tuple, Optional, Dict, List

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# 1. Local dataset loaders
# ============================================================

def load_uci_credit_approval_from_path(path: str):
    """
    Load UCI Credit Approval from a local crx.data file.

    Expected format:
        15 feature columns + 1 target column.
    Missing values are usually '?'.
    Target labels are usually '+' and '-'.

    Example:
        X_raw, y_raw = load_uci_credit_approval_from_path("./data/crx.data")
    """
    columns = [f"A{i}" for i in range(1, 16)] + ["target"]

    df = pd.read_csv(
        path,
        header=None,
        names=columns,
        na_values="?",
    )

    X = df.drop(columns=["target"])
    y = df["target"]

    return X, y


def load_dataset_from_path(path: str, target_col=-1, header="infer"):
    """
    Generic CSV loader.

    Args:
        path: local CSV path.
        target_col: target column name or integer index. Default is last column.
        header: 'infer' if CSV has header, None if no header.

    Returns:
        X, y as pandas objects.
    """
    df = pd.read_csv(path, header=header, na_values="?")

    if isinstance(target_col, int):
        y = df.iloc[:, target_col]
        X = df.drop(df.columns[target_col], axis=1)
    else:
        y = df[target_col]
        X = df.drop(columns=[target_col])

    return X, y


# ============================================================
# 2. Generic preprocessing
# ============================================================

def preprocess_X_y(X, y):
    """
    Convert mixed numeric/categorical features into a numeric matrix.

    Handles:
        - pandas or numpy input
        - '?' missing markers
        - numeric imputation by median
        - categorical imputation by most frequent
        - one-hot encoding
        - binary/multiclass label encoding

    Returns:
        X_numeric: np.ndarray
        y_numeric: np.ndarray
        feature_names: np.ndarray
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    X = X.copy().replace("?", np.nan)

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    elif isinstance(y, np.ndarray) and y.ndim > 1:
        y = y.ravel()

    y = pd.Series(y).astype(str)
    label_encoder = LabelEncoder()
    y_numeric = label_encoder.fit_transform(y)

    numeric_cols = []
    categorical_cols = []

    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        original_nonmissing = X[col].notna().sum()
        converted_nonmissing = converted.notna().sum()

        if original_nonmissing > 0 and converted_nonmissing / original_nonmissing > 0.9:
            X[col] = converted
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    transformers = []

    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_cols,
            )
        )

    if categorical_cols:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", encoder),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        raise ValueError("No usable feature columns found.")

    preprocessor = ColumnTransformer(transformers=transformers)
    X_numeric = preprocessor.fit_transform(X).astype(float)

    feature_names = []

    if numeric_cols:
        feature_names.extend([str(c) for c in numeric_cols])

    if categorical_cols:
        cat_pipeline = preprocessor.named_transformers_["cat"]
        onehot = cat_pipeline.named_steps["onehot"]
        feature_names.extend(list(onehot.get_feature_names_out(categorical_cols)))

    return X_numeric, y_numeric, np.array(feature_names)


# ============================================================
# 3. Model helpers
# ============================================================

def bootstrap_indices_with_all_classes(
    y: np.ndarray,
    rng: np.random.Generator,
    size: int,
    max_tries: int = 100,
):
    """
    Bootstrap sample indices while avoiding one-class samples.
    """
    n = len(y)
    classes = np.unique(y)

    for _ in range(max_tries):
        idx = rng.choice(n, size=size, replace=True)
        if len(np.unique(y[idx])) == len(classes):
            return idx

    raise RuntimeError("Could not sample a bootstrap dataset containing all classes.")


def train_model_get_weight(
    X_train,
    y_train,
    model_type: str,
    random_state: int,
    svm_C: float = 1.0,
    hidden_width: int = 32,
    mlp_max_iter: int = 1000,
):
    """
    Train model in fixed PCA space and return flattened parameter vector.

    model_type:
        "svm" : LinearSVC coefficient vector
        "mlp" : flattened two-hidden-layer neural network parameters
    """
    model_type = model_type.lower()

    if model_type == "svm":
        model = LinearSVC(
            C=svm_C,
            dual=False,
            max_iter=20000,
            random_state=random_state,
        )
        model.fit(X_train, y_train)

        # Binary case: coef_ shape is (1, d).
        # Multiclass case: flatten all one-vs-rest coefficients.
        w = model.coef_.ravel().astype(float)

    elif model_type == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(hidden_width, hidden_width),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=mlp_max_iter,
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=20,
        )
        model.fit(X_train, y_train)

        params = []
        for A in model.coefs_:
            params.append(A.ravel())
        for c in model.intercepts_:
            params.append(c.ravel())

        w = np.concatenate(params).astype(float)

    else:
        raise ValueError("model_type must be 'svm' or 'mlp'.")

    return model, w


# ============================================================
# 4. Build empirical prior banks over learned weights
# ============================================================

def build_weight_prior_bank(
    X_numeric: np.ndarray,
    y: np.ndarray,
    dataset_name: str,
    model_type: str,
    pca_dim: int,
    n_prior_samples: int = 100,
    train_fraction: float = 0.8,
    seed: int = 123,
    svm_C: float = 1.0,
    hidden_width: int = 32,
    mlp_max_iter: int = 1000,
):
    """
    Build empirical prior over learner-optimal weights.

    Important:
        Scaler and PCA are fit once per original dataset/PCA dimension.
        This keeps all trained weights in the same coordinate system.
    """
    rng = np.random.default_rng(seed)

    X_numeric = np.asarray(X_numeric, dtype=float)
    y = np.asarray(y)

    n, raw_dim = X_numeric.shape
    max_pca_dim = min(n, raw_dim)

    if pca_dim < 1 or pca_dim > max_pca_dim:
        raise ValueError(f"pca_dim={pca_dim}; must be in [1, {max_pca_dim}].")

    # Fixed coordinate system.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_numeric)

    pca = PCA(n_components=pca_dim, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)

    weights = []
    train_accs = []
    train_times = []

    sample_size = max(2, int(train_fraction * n))

    t0_total = time.perf_counter()

    for j in range(n_prior_samples):
        idx = bootstrap_indices_with_all_classes(y, rng, size=sample_size)

        X_train = X_pca[idx]
        y_train = y[idx]

        t0_train = time.perf_counter()
        model, w = train_model_get_weight(
            X_train=X_train,
            y_train=y_train,
            model_type=model_type,
            random_state=seed + j,
            svm_C=svm_C,
            hidden_width=hidden_width,
            mlp_max_iter=mlp_max_iter,
        )
        train_time = time.perf_counter() - t0_train

        y_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, y_pred)

        weights.append(w)
        train_accs.append(train_acc)
        train_times.append(train_time)

    build_time = time.perf_counter() - t0_total

    W = np.vstack(weights)

    metadata = {
        "dataset_name": dataset_name,
        "model_type": model_type,
        "pca_dim": int(pca_dim),
        "param_dim": int(W.shape[1]),
        "raw_dim": int(raw_dim),
        "n_samples_original": int(n),
        "n_prior_samples": int(n_prior_samples),
        "train_fraction": float(train_fraction),
        "seed": int(seed),
        "svm_C": float(svm_C),
        "hidden_width": int(hidden_width),
        "mlp_max_iter": int(mlp_max_iter),
        "build_time_seconds": float(build_time),
        "mean_train_time_seconds": float(np.mean(train_times)),
        "std_train_time_seconds": float(np.std(train_times)),
        "mean_train_accuracy": float(np.mean(train_accs)),
        "std_train_accuracy": float(np.std(train_accs)),
    }

    return {
        "weights": W,
        "train_accs": np.array(train_accs),
        "train_times": np.array(train_times),
        "metadata": metadata,
    }


def save_weight_prior_bank(bank: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    meta = bank["metadata"]

    filename = (
        f"{meta['dataset_name']}"
        f"__{meta['model_type']}"
        f"__pca{meta['pca_dim']}"
        f"__m{meta['n_prior_samples']}.npz"
    )

    path = os.path.join(out_dir, filename)

    np.savez_compressed(
        path,
        weights=bank["weights"],
        train_accs=bank["train_accs"],
        train_times=bank["train_times"],
        metadata=json.dumps(meta),
    )

    return path


def load_weight_prior_bank(path: str):
    obj = np.load(path, allow_pickle=True)

    return {
        "weights": obj["weights"],
        "train_accs": obj["train_accs"],
        "train_times": obj["train_times"],
        "metadata": json.loads(str(obj["metadata"])),
    }


def build_and_save_prior_banks(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_dir: str,
    pca_dims: List[int],
    model_types=("svm", "mlp"),
    n_prior_samples: int = 100,
    train_fraction: float = 0.8,
    seed: int = 123,
    svm_C: float = 1.0,
    hidden_width: int = 32,
    mlp_max_iter: int = 1000,
):
    """
    datasets:
        {
            "uci_credit": (X_numeric, y),
            "other_dataset": (X_numeric, y),
        }
    """
    saved_paths = []

    for dataset_name, (X_numeric, y) in datasets.items():
        for pca_dim in pca_dims:
            for model_type in model_types:
                print(f"Building prior bank: dataset={dataset_name}, model={model_type}, PCA={pca_dim}")

                bank = build_weight_prior_bank(
                    X_numeric=X_numeric,
                    y=y,
                    dataset_name=dataset_name,
                    model_type=model_type,
                    pca_dim=pca_dim,
                    n_prior_samples=n_prior_samples,
                    train_fraction=train_fraction,
                    seed=seed,
                    svm_C=svm_C,
                    hidden_width=hidden_width,
                    mlp_max_iter=mlp_max_iter,
                )

                path = save_weight_prior_bank(bank, out_dir)
                saved_paths.append(path)

                print(f"Saved prior bank: {path}")

    return saved_paths


# ============================================================
# 5. Finite-prior scalar DP in conflict coordinate s
# ============================================================

def aggregate_support(values, probs=None, decimals: int = 12):
    """
    Aggregate duplicate support values after rounding.
    """
    values = np.asarray(values, dtype=float)

    if probs is None:
        probs = np.ones(len(values), dtype=float) / len(values)
    else:
        probs = np.asarray(probs, dtype=float)
        probs = probs / probs.sum()

    rounded = np.round(values, decimals=decimals)

    unique_vals, inverse = np.unique(rounded, return_inverse=True)

    new_probs = np.zeros(len(unique_vals), dtype=float)
    for idx, p in zip(inverse, probs):
        new_probs[idx] += p

    order = np.argsort(unique_vals)

    return unique_vals[order], new_probs[order] / new_probs.sum()


def finite_prior_block_stats(s_values, probs):
    """
    Precompute block mass, posterior mean, posterior second moment, and
    variance objective contribution for all contiguous blocks [i,j].
    """
    s_values = np.asarray(s_values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()

    m = len(s_values)

    P = np.zeros(m + 1)
    S = np.zeros(m + 1)
    Q = np.zeros(m + 1)

    P[1:] = np.cumsum(probs)
    S[1:] = np.cumsum(probs * s_values)
    Q[1:] = np.cumsum(probs * s_values**2)

    mass = np.zeros((m, m))
    mean = np.zeros((m, m))
    second = np.zeros((m, m))
    cost = np.zeros((m, m))

    for i in range(m):
        for j in range(i, m):
            p = P[j + 1] - P[i]
            mu = (S[j + 1] - S[i]) / p
            sec = (Q[j + 1] - Q[i]) / p

            mass[i, j] = p
            mean[i, j] = mu
            second[i, j] = sec
            cost[i, j] = p * max(sec - mu**2, 0.0)

    return mass, mean, second, cost


def solve_finite_scalar_prior_dp(
    s_values,
    probs=None,
    beta: float = 0.0,
    tol: float = 1e-10,
):
    """
    Exact user-optimal finite-prior scalar equilibrium.

    Support is sorted into:
        s^(1) < ... < s^(m)

    Feasible adjacent blocks [h, i-1] and [i, j] satisfy:
        s[i-1] <= (mean_left + mean_right)/2 - beta <= s[i]

    Objective:
        minimize sum over blocks p(R) * Var[s | R].
    """
    if beta < 0:
        raise ValueError("beta must be nonnegative.")

    s_values, probs = aggregate_support(s_values, probs)
    m = len(s_values)

    if m == 0:
        raise ValueError("Empty support.")

    if m == 1:
        return {
            "s_values": s_values,
            "probs": probs,
            "blocks": [(0, 0)],
            "posterior_means": np.array([s_values[0]]),
            "objective": 0.0,
            "n_intervals": 1,
        }

    mass, mean, second, cost = finite_prior_block_stats(s_values, probs)

    # dp[i,j] = best objective for a partition ending with final block [i,j]
    dp = np.full((m, m), np.inf)
    parent = np.full((m, m), -1, dtype=int)

    # A single first block [0,j] is always feasible as a partial partition.
    for j in range(m):
        dp[0, j] = cost[0, j]

    # Add blocks [i,j], where previous block is [h,i-1].
    for i in range(1, m):
        for j in range(i, m):
            best_val = np.inf
            best_h = -1

            for h in range(0, i):
                cutoff = 0.5 * (mean[h, i - 1] + mean[i, j]) - beta

                feasible = (
                    s_values[i - 1] <= cutoff + tol
                    and cutoff <= s_values[i] + tol
                )

                if not feasible:
                    continue

                val = dp[h, i - 1] + cost[i, j]

                if val < best_val:
                    best_val = val
                    best_h = h

            dp[i, j] = best_val
            parent[i, j] = best_h

    # Choose best feasible full partition ending at m-1.
    best_i = int(np.argmin(dp[:, m - 1]))
    best_obj = float(dp[best_i, m - 1])

    # Babbling is always feasible.
    if not np.isfinite(best_obj):
        best_i = 0
        best_obj = float(cost[0, m - 1])

    # Reconstruct partition.
    blocks = []
    i, j = best_i, m - 1

    while True:
        blocks.append((i, j))

        if i == 0:
            break

        h = parent[i, j]
        j = i - 1
        i = h

    blocks.reverse()

    posterior_means = np.array([mean[i, j] for (i, j) in blocks])

    return {
        "s_values": s_values,
        "probs": probs,
        "blocks": blocks,
        "posterior_means": posterior_means,
        "objective": best_obj,
        "n_intervals": len(blocks),
    }


# ============================================================
# 6. Factorized report from saved empirical weight bank
# ============================================================

def sample_random_bias(
    rng: np.random.Generator,
    dim: int,
    bias_norm: float,
):
    v = rng.normal(size=dim)
    v_norm = np.linalg.norm(v)

    if v_norm == 0:
        v[0] = 1.0
        v_norm = 1.0

    return bias_norm * v / v_norm


def build_empirical_s_prior_from_weight_bank(W, b):
    """
    Project saved learned weights W onto the bias direction.

    W shape:
        (m, param_dim)

    Returns:
        empirical finite prior over s.
    """
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    beta = np.linalg.norm(b)
    if beta <= 0:
        raise ValueError("Bias vector b must be nonzero.")

    b_hat = b / beta
    s_values = W @ b_hat
    probs = np.ones(len(s_values)) / len(s_values)

    return s_values, probs, b_hat, beta


def finite_factorized_report_from_bank(
    W,
    private_index: int,
    b,
    tol: float = 1e-10,
):
    """
    Given:
        W: empirical prior bank of learned weights
        private_index: realized private dataset index
        b: bias vector in same parameter space

    Computes:
        finite empirical prior over s,
        exact finite scalar DP,
        lifted multidimensional report revealing z exactly.
    """
    W = np.asarray(W, dtype=float)

    if private_index < 0 or private_index >= len(W):
        raise ValueError("private_index out of range.")

    s_values_raw, probs_raw, b_hat, beta = build_empirical_s_prior_from_weight_bank(W, b)

    scalar_solution = solve_finite_scalar_prior_dp(
        s_values=s_values_raw,
        probs=probs_raw,
        beta=beta,
        tol=tol,
    )

    w_real = W[private_index]
    s_real = float(np.dot(b_hat, w_real))
    z_real = w_real - s_real * b_hat

    # Locate realized s in aggregated support.
    s_support = scalar_solution["s_values"]
    support_idx = int(np.argmin(np.abs(s_support - np.round(s_real, 12))))

    report_block_idx = None
    report_block = None

    for r, (i, j) in enumerate(scalar_solution["blocks"]):
        if i <= support_idx <= j:
            report_block_idx = r
            report_block = (i, j)
            break

    if report_block_idx is None:
        raise RuntimeError("Could not locate realized s in any report block.")

    posterior_s_mean = float(scalar_solution["posterior_means"][report_block_idx])
    posterior_w_mean = posterior_s_mean * b_hat + z_real

    return {
        "private_index": private_index,
        "beta": float(beta),
        "s_real": float(s_real),
        "z_real": z_real,
        "b_hat": b_hat,
        "s_support": s_support,
        "probs": scalar_solution["probs"],
        "blocks": scalar_solution["blocks"],
        "report_block_idx": int(report_block_idx),
        "report_block": report_block,
        "posterior_s_mean": posterior_s_mean,
        "posterior_w_mean": posterior_w_mean,
        "n_intervals": int(scalar_solution["n_intervals"]),
        "objective": float(scalar_solution["objective"]),
    }


# ============================================================
# 7. Reporting-runtime experiment using saved banks
# ============================================================

def run_reporting_experiment_on_bank(
    bank_path: str,
    k_runs: int = 20,
    bias_scale: float = 0.05,
    seed: int = 123,
    tol: float = 1e-10,
):
    """
    Measures only the reporting algorithm time after the prior bank is built.

    For each run:
        sample private index,
        sample random bias,
        project W to empirical s prior,
        solve exact finite-prior DP,
        return lifted report.
    """
    bank = load_weight_prior_bank(bank_path)
    W = bank["weights"]
    meta = bank["metadata"]

    rng = np.random.default_rng(seed)

    param_dim = W.shape[1]
    mean_w_norm = float(np.mean(np.linalg.norm(W, axis=1)))
    bias_norm = bias_scale * max(mean_w_norm, 1e-12)

    rows = []

    for run in range(k_runs):
        private_index = int(rng.integers(0, len(W)))

        b = sample_random_bias(
            rng=rng,
            dim=param_dim,
            bias_norm=bias_norm,
        )

        t0 = time.perf_counter()
        report = finite_factorized_report_from_bank(
            W=W,
            private_index=private_index,
            b=b,
            tol=tol,
        )
        report_time = time.perf_counter() - t0

        rows.append(
            {
                "bank_path": bank_path,
                "dataset_name": meta["dataset_name"],
                "model_type": meta["model_type"],
                "pca_dim": meta["pca_dim"],
                "param_dim": meta["param_dim"],
                "n_prior_samples": meta["n_prior_samples"],
                "run": run,
                "private_index": private_index,
                "bias_norm": bias_norm,
                "beta": report["beta"],
                "s_real": report["s_real"],
                "n_intervals": report["n_intervals"],
                "objective": report["objective"],
                "report_block_idx": report["report_block_idx"],
                "report_time": report_time,
            }
        )

    return pd.DataFrame(rows)


def run_reporting_experiments_on_banks(
    bank_paths: List[str],
    k_runs: int = 20,
    bias_scale: float = 0.05,
    seed: int = 123,
    tol: float = 1e-10,
):
    all_rows = []

    for idx, path in enumerate(bank_paths):
        print(f"Running reporting experiment on {path}")

        df = run_reporting_experiment_on_bank(
            bank_path=path,
            k_runs=k_runs,
            bias_scale=bias_scale,
            seed=seed + idx * 1000,
            tol=tol,
        )

        all_rows.append(df)

    return pd.concat(all_rows, ignore_index=True)


def summarize_reporting_results(df: pd.DataFrame):
    summary = (
        df.groupby(["dataset_name", "model_type", "pca_dim", "param_dim", "n_prior_samples"])
        .agg(
            report_time_mean=("report_time", "mean"),
            report_time_std=("report_time", "std"),
            intervals_mean=("n_intervals", "mean"),
            intervals_std=("n_intervals", "std"),
            beta_mean=("beta", "mean"),
            objective_mean=("objective", "mean"),
        )
        .reset_index()
    )

    return summary


def plot_reporting_runtime(summary: pd.DataFrame, dataset_name: Optional[str] = None):
    """
    Plot report runtime vs PCA dimension, separated by model type.
    """
    data = summary.copy()

    if dataset_name is not None:
        data = data[data["dataset_name"] == dataset_name]

    plt.figure(figsize=(7, 4.5))

    for model_type, group in data.groupby("model_type"):
        group = group.sort_values("pca_dim")

        plt.errorbar(
            group["pca_dim"],
            group["report_time_mean"],
            yerr=group["report_time_std"],
            marker="o",
            capsize=4,
            linewidth=2,
            label=model_type,
        )

    plt.xlabel("PCA input dimension")
    plt.ylabel("Report computation time (seconds)")
    plt.title("Factorized finite-prior report runtime")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 8. Example usage
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Load one dataset: UCI Credit Approval from local path.
    # Change this path to your local crx.data location.
    # --------------------------------------------------------
    credit_path = "./data/crx.data"

    X_raw, y_raw = load_uci_credit_approval_from_path(credit_path)
    X_credit, y_credit, credit_feature_names = preprocess_X_y(X_raw, y_raw)

    datasets = {
        "uci_credit": (X_credit, y_credit),
    }

    # --------------------------------------------------------
    # Phase 1: build and save empirical prior banks.
    # --------------------------------------------------------
    saved_paths = build_and_save_prior_banks(
        datasets=datasets,
        out_dir="./saved_priors",
        pca_dims=[2, 4, 8, 16, 32],
        model_types=("svm", "mlp"),
        n_prior_samples=100,
        train_fraction=0.8,
        seed=123,
        svm_C=1.0,
        hidden_width=32,
        mlp_max_iter=1000,
    )

    # --------------------------------------------------------
    # Phase 2: reporting runtime using saved banks.
    # --------------------------------------------------------
    df_report = run_reporting_experiments_on_banks(
        bank_paths=saved_paths,
        k_runs=20,
        bias_scale=0.05,
        seed=999,
        tol=1e-10,
    )

    summary = summarize_reporting_results(df_report)

    print("\nRaw reporting results:")
    print(df_report.head())

    print("\nSummary:")
    print(summary)

    # Save results.
    os.makedirs("./results", exist_ok=True)
    df_report.to_csv("./results/reporting_raw.csv", index=False)
    summary.to_csv("./results/reporting_summary.csv", index=False)

    # Plot.
    plot_reporting_runtime(summary, dataset_name="uci_credit")