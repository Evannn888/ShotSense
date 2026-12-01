"""Small source-only action-cost model; no pixels or targets at inference."""
import numpy as np
import torch
from torch import nn

FEATURES = 51
ACTIONS = 9
MARGIN = .005


def training_stats(features):
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != FEATURES or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite training features')
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.
    return mean, scale


class ActionModel(nn.Module):
    def __init__(self, mean, scale, initial_delta):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        if self.mean.shape != (FEATURES,) or self.scale.shape != (FEATURES,) or not bool((self.scale > 0).all()):
            raise ValueError('Invalid training normalization')
        self.head = nn.Sequential(nn.Linear(FEATURES, 32), nn.ReLU(), nn.Linear(32, ACTIONS - 1))
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.as_tensor(initial_delta, dtype=torch.float32))

    def forward(self, features):
        z = ((features - self.mean) / self.scale).clamp(-5, 5)
        return self.head(z)


def choose_actions(predicted_delta, legal):
    values = np.asarray(predicted_delta, dtype=np.float64)
    allowed = np.asarray(legal)
    if (values.ndim != 2 or values.shape[1] != ACTIONS - 1
            or allowed.dtype != np.bool_ or allowed.shape != (len(values), ACTIONS)
            or not allowed[:, 0].all() or not np.isfinite(values).all()):
        raise ValueError('Invalid finite action costs or legal mask')
    predicted = np.concatenate([np.zeros((len(values), 1)), np.clip(values, -1, 1)], axis=1)
    selected = np.argmin(np.where(allowed, predicted, np.inf), axis=1)
    gain = -predicted[np.arange(len(values)), selected]
    selected[gain <= MARGIN] = 0
    return selected


def ridge_predict(train_x, train_delta, query_x, mean, scale):
    def design(x):
        z = np.clip((np.asarray(x, dtype=np.float64) - mean) / scale, -5, 5)
        return np.concatenate([np.ones((len(z), 1)), z], axis=1)
    x, q = design(train_x), design(query_x)
    penalty = np.eye(x.shape[1]); penalty[0, 0] = 0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ train_delta)
    return q @ weights, weights
