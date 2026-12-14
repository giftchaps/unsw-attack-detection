"""The three models: a majority-class floor, logistic regression, and a small neural network."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from . import config as C


class MajorityClass:
    """Always predicts the most common training class. Every real model has to beat this."""

    def fit(self, X, y):
        self.cls = int(np.bincount(y).argmax())
        return self

    def predict_proba(self, X):
        p = np.zeros((len(X), len(C.CLASSES)), dtype=np.float32)
        p[:, self.cls] = 1.0
        return p


def train_logreg(X, y, weights, seed: int = C.SEED) -> LogisticRegression:
    model = LogisticRegression(
        C=1.0,                    # L2 regularization strength (inverse)
        class_weight={i: float(w) for i, w in enumerate(weights)},
        max_iter=1000,
        random_state=seed,
    )
    return model.fit(X, y)


def train_rf(X, y, weights, seed: int = C.SEED) -> RandomForestClassifier:
    """Random forest: many decision trees, each trained on a bootstrap sample with random feature
    subsets; the forest averages their votes. Same class weights as the other models."""
    model = RandomForestClassifier(
        n_estimators=C.RF_TREES,
        min_samples_leaf=C.RF_MIN_LEAF,
        max_features="sqrt",
        class_weight={i: float(w) for i, w in enumerate(weights)},
        n_jobs=-1,
        random_state=seed,
    )
    return model.fit(X, y)


class MLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int = len(C.CLASSES)):
        super().__init__()
        h1, h2 = C.MLP_HIDDEN
        self.net = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(), nn.Dropout(C.MLP_DROPOUT),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(C.MLP_DROPOUT),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class TorchClassifier:
    """Wraps the network so it has the same predict_proba() as the scikit-learn models."""

    def __init__(self, n_features: int):
        self.n_features = n_features
        self.net = MLP(n_features)

    def predict_proba(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 8192):
                logits = self.net(torch.as_tensor(X[i:i + 8192], dtype=torch.float32))
                out.append(torch.softmax(logits, dim=1).numpy())
        return np.vstack(out) if out else np.zeros((0, len(C.CLASSES)), dtype=np.float32)

    def save(self, path):
        torch.save({"n_features": self.n_features, "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "TorchClassifier":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(blob["n_features"])
        model.net.load_state_dict(blob["state"])
        model.net.eval()
        return model


def train_mlp(X, y, X_val, y_val, weights, max_epochs=C.MLP_MAX_EPOCHS, on_epoch=None, seed: int = C.SEED):
    """Mini-batch training with Adam and class-weighted cross-entropy.
    Keeps the weights from the epoch with the best validation macro-F1 (early stopping).
    Returns the model and a per-epoch history for the dashboard's training screen."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TorchClassifier(X.shape[1])
    opt = torch.optim.Adam(model.net.parameters(), lr=C.MLP_LR)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32))
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    Xv, yv = torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)

    history, best_f1, best_state, stale = [], -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.net.train()
        order = rng.permutation(len(X))
        total = 0.0
        for i in range(0, len(order), C.MLP_BATCH):
            idx = order[i:i + C.MLP_BATCH]
            opt.zero_grad()
            loss = loss_fn(model.net(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        model.net.eval()
        with torch.no_grad():
            val_logits = model.net(Xv)
            val_loss = loss_fn(val_logits, yv).item()
        val_pred = val_logits.argmax(1).numpy()
        val_f1 = f1_score(y_val, val_pred, average="macro", labels=range(len(C.CLASSES)), zero_division=0)
        row = {
            "epoch": epoch,
            "train_loss": total / len(X),
            "val_loss": val_loss,
            "val_macro_f1": float(val_f1),
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        if on_epoch:
            on_epoch(row)

        if val_f1 > best_f1 + 1e-4:
            best_f1, stale = val_f1, 0
            best_state = {k: v.clone() for k, v in model.net.state_dict().items()}
        else:
            stale += 1
            if stale >= C.MLP_PATIENCE:
                break

    model.net.load_state_dict(best_state)
    model.net.eval()
    best_epoch = max(history, key=lambda r: r["val_macro_f1"])["epoch"]
    return model, history, best_epoch
