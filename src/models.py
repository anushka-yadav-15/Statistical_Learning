"""
Models module: all classifiers for the model panel.
Includes UniDL4BioPep CNN baseline and classical comparators.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Any, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


ESM_FEAT_PREFIX = "esm"


def get_feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c.startswith(ESM_FEAT_PREFIX)]


class UniDL4BioPepCNNModule(nn.Module):
    """1D-CNN backbone for peptide classification from ESM-2 embeddings."""
    def __init__(self, in_features: int = 320):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, in_features) -> (batch_size, 1, in_features)
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


class UniDL4BioPepCNN(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn compatible wrapper for the UniDL4BioPep CNN classifier.
    """
    def __init__(self, in_features: int = 320, epochs: int = 20, batch_size: int = 32, lr: float = 0.001, seed: int = 42):
        self.in_features = in_features
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.in_features = X.shape[1]
        self.model_ = UniDL4BioPepCNNModule(in_features=self.in_features)

        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        self.model_.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model_(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model_(X_tensor)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return probs.argmax(axis=1)


def get_model(model_name: str, seed: int = 42) -> Any:
    """
    Factory method to return an sklearn-compatible classifier by name.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)

        models = {
            "cnn": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", UniDL4BioPepCNN(epochs=20, lr=0.001, seed=seed))
            ]),
            "unidl4biopep_cnn": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", UniDL4BioPepCNN(epochs=20, lr=0.001, seed=seed))
            ]),
            "logistic_l1": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000, random_state=seed, C=0.1))
            ]),
            "logistic_l2": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed, C=0.1))
            ]),
            "logistic_elasticnet": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(penalty="elasticnet", solver="saga", max_iter=500, l1_ratio=0.5, tol=1e-3, random_state=seed, C=0.1))
            ]),
            "linear_svm": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(max_iter=2000, random_state=seed, C=1.0))
            ]),
            "rbf_svm": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=seed, C=1.0))
            ]),
            "random_forest": RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1
            ),
            "majority_baseline": None,  # handled separately
        }
        if XGBOOST_AVAILABLE:
            models["xgboost"] = XGBClassifier(
                n_estimators=100, max_depth=5, random_state=seed, eval_metric="logloss",
                verbosity=0, n_jobs=2
            )

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name]


def train_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_name: str,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Train model on train_df, return predictions and probabilities on test_df.

    Returns:
        y_pred: binary predictions
        y_prob: probabilities for positive class (or None if unavailable)
    """
    feat_cols = get_feature_columns(train_df)
    X_train = train_df[feat_cols].values
    y_train = train_df["label"].values.astype(int)
    X_test = test_df[feat_cols].values

    if model_name == "majority_baseline":
        majority_class = int(np.bincount(y_train).argmax())
        y_pred = np.full(len(X_test), majority_class, dtype=int)
        prob = float(np.mean(y_train == 1))
        y_prob = np.full(len(X_test), prob, dtype=float)
        return y_pred, y_prob

    model = get_model(model_name, seed=seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Get probabilities
        y_prob = None
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            y_prob = 1.0 / (1.0 + np.exp(-scores))  # sigmoid calibrator

    return y_pred, y_prob


AVAILABLE_MODELS = [
    "cnn", "logistic_l1", "logistic_l2", "logistic_elasticnet",
    "linear_svm", "rbf_svm", "random_forest", "xgboost", "majority_baseline"
]
