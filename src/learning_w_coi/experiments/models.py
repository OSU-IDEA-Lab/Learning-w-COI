from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learning_w_coi.experiments.types import WeightExtractor


class LinearSVCWeightExtractor(WeightExtractor):
    name = "linear_svm"

    def __init__(
        self,
        *,
        c: float | None = None,
        max_iter: int | None = None,
        random_state: int | None = 0,
    ):
        kwargs: dict[str, object] = {}
        if c is not None:
            kwargs["C"] = c
        if max_iter is not None:
            kwargs["max_iter"] = max_iter
        if random_state is not None:
            kwargs["random_state"] = random_state
        self.model = LinearSVC(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        coef = np.asarray(weights, dtype=float).reshape(self.model.coef_.shape)
        scores = np.asarray(X, dtype=float) @ coef.T + np.asarray(self.model.intercept_, dtype=float)
        if coef.shape[0] == 1:
            return np.where(scores.reshape(-1) >= 0.0, self.model.classes_[1], self.model.classes_[0])
        return self.model.classes_[np.argmax(scores, axis=1)]

    def extract_weights(self) -> np.ndarray:
        coef = np.asarray(self.model.coef_, dtype=float)
        return coef.reshape(-1)


class SklearnMLPWeightExtractor(WeightExtractor):
    name = "sklearn_mlp"

    def __init__(self, *, random_state: int | None = 0):
        kwargs: dict[str, object] = {}
        if random_state is not None:
            kwargs["random_state"] = random_state
        self.model = MLPClassifier(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_with_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        coefs, intercepts = self._unpack_weights(weights)
        activations = np.asarray(X, dtype=float)
        for coef, intercept in zip(coefs[:-1], intercepts[:-1]):
            activations = self._hidden_activation(activations @ coef + intercept)
        scores = activations @ coefs[-1] + intercepts[-1]
        if scores.shape[1] == 1:
            return self.model.classes_[(scores.reshape(-1) > 0.0).astype(int)]
        return self.model.classes_[np.argmax(scores, axis=1)]

    def extract_weights(self) -> np.ndarray:
        parts = []
        for coef, intercept in zip(self.model.coefs_, self.model.intercepts_):
            parts.append(np.asarray(coef, dtype=float).reshape(-1))
            parts.append(np.asarray(intercept, dtype=float).reshape(-1))
        return np.concatenate(parts)

    def _unpack_weights(self, weights: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        flat = np.asarray(weights, dtype=float).reshape(-1)
        offset = 0
        coefs: list[np.ndarray] = []
        intercepts: list[np.ndarray] = []
        for coef_template, intercept_template in zip(self.model.coefs_, self.model.intercepts_):
            coef_size = int(np.prod(coef_template.shape))
            intercept_size = int(np.prod(intercept_template.shape))
            coef = flat[offset : offset + coef_size].reshape(coef_template.shape)
            offset += coef_size
            intercept = flat[offset : offset + intercept_size].reshape(intercept_template.shape)
            offset += intercept_size
            coefs.append(coef)
            intercepts.append(intercept)
        if offset != len(flat):
            raise ValueError(f"Expected {offset} MLP parameters, got {len(flat)}.")
        return coefs, intercepts

    def _hidden_activation(self, values: np.ndarray) -> np.ndarray:
        if self.model.activation == "identity":
            return values
        if self.model.activation == "logistic":
            return 1.0 / (1.0 + np.exp(-values))
        if self.model.activation == "tanh":
            return np.tanh(values)
        if self.model.activation == "relu":
            return np.maximum(values, 0.0)
        raise ValueError(f"Unsupported MLP activation: {self.model.activation}")


class TwoLayerMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.network(X)


class TorchMLPWeightExtractor(WeightExtractor):
    name = "torch_mlp"

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 32,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        max_epochs: int = 100,
        validation_fraction: float = 0.1,
        early_stopping_patience: int = 10,
        random_state: int = 0,
    ):
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.early_stopping_patience = early_stopping_patience
        self.random_state = random_state
        self.model = TwoLayerMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        if len(np.unique(y)) > 1 and len(y) > 10:
            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=self.validation_fraction,
                stratify=y,
                random_state=self.random_state,
            )
        else:
            X_train = X
            y_train = y
            X_val = X
            y_val = y

        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(self.batch_size, len(train_dataset)),
            shuffle=True,
        )

        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = nn.CrossEntropyLoss()

        best_state = deepcopy(self.model.state_dict())
        best_val_loss = float("inf")
        epochs_without_improvement = 0

        for _ in range(self.max_epochs):
            self.model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_val_tensor)
                val_loss = float(loss_fn(val_logits, y_val_tensor).item())

            if val_loss + 1e-8 < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.early_stopping_patience:
                break

        self.model.load_state_dict(best_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32))
            return torch.argmax(logits, dim=1).cpu().numpy()

    def predict_with_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        model = deepcopy(self.model)
        vector = torch.tensor(np.asarray(weights, dtype=float), dtype=torch.float32)
        nn.utils.vector_to_parameters(vector, model.parameters())
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32))
            return torch.argmax(logits, dim=1).cpu().numpy()

    def extract_weights(self) -> np.ndarray:
        with torch.no_grad():
            vector = nn.utils.parameters_to_vector(self.model.parameters())
        return vector.detach().cpu().numpy().astype(float)
