from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learning_w_coi.experiments.types import WeightExtractor


class LinearSVCWeightExtractor(WeightExtractor):
    name = "linear_svm"

    def __init__(self, *, c: float = 1.0, max_iter: int = 20000, random_state: int = 0):
        self.model = LinearSVC(
            C=c,
            dual=False,
            max_iter=max_iter,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def extract_weights(self) -> np.ndarray:
        coef = np.asarray(self.model.coef_, dtype=float)
        return coef.reshape(-1)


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

    def extract_weights(self) -> np.ndarray:
        with torch.no_grad():
            vector = nn.utils.parameters_to_vector(self.model.parameters())
        return vector.detach().cpu().numpy().astype(float)
