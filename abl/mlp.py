"""A multilayer perceptron in PyTorch that behaves like scikit-learn's ``MLPClassifier``.

It is a real scikit-learn estimator (``fit`` / ``predict`` / ``predict_proba`` / ``score``), so the handout's
tools - ``cross_val_score``, ``make_pipeline(StandardScaler(), ...)`` and ``permutation_importance`` - work
with it unchanged. Training follows ``MLPClassifier``'s defaults so the two can be compared:

* ReLU hidden layers, one sigmoid output unit, binary cross-entropy;
* Glorot-uniform initialisation for weights and biases;
* Adam (lr = ``learning_rate_init``), mini-batches of ``min(200, n)``, shuffled every epoch;
* L2 penalty ``alpha / 2 * sum(W**2) / batch_size`` on the weights (not the biases);
* stop when the training loss has not improved by ``tol`` for ``n_iter_no_change`` epochs, or at ``max_iter``.

``drop_layer`` is the switch used by the ablation tasks: it removes one hidden layer *by position* while the
others keep their size, so "remove the first layer" and "remove the second layer" are explicit.
"""
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted


def make_mlp(n_in: int, hidden: Sequence[int], n_out: int = 1) -> nn.Sequential:
    """Linear -> ReLU for every hidden size, then a linear output layer (logits)."""
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear):  # scikit-learn's init: U(-b, b), b = sqrt(6 / (fan_in + fan_out))
            b = np.sqrt(6.0 / (m.in_features + m.out_features))
            nn.init.uniform_(m.weight, -b, b)
            nn.init.uniform_(m.bias, -b, b)
    return net


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP classifier in PyTorch with a scikit-learn interface.

    Args:
        hidden_layer_sizes: neurons per hidden layer, e.g. (32, 16).
        alpha: L2 penalty (same meaning as in ``MLPClassifier``).
        learning_rate_init: Adam learning rate.
        max_iter: maximum number of epochs.
        random_state: seed for weights and batch order.
        drop_layer: index of a hidden layer to remove (ablation switch), or None.
        tol, n_iter_no_change, batch_size: stopping rule and batch size, as in ``MLPClassifier``.
    """

    def __init__(self, hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=1000,
                 random_state=0, drop_layer: Optional[int] = None, tol=1e-4, n_iter_no_change=10,
                 batch_size=200):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.drop_layer = drop_layer
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.batch_size = batch_size

    # ------------------------------------------------------------------ helpers
    def effective_layers(self):
        layers = list(self.hidden_layer_sizes)
        if self.drop_layer is not None:
            del layers[self.drop_layer]
        return tuple(layers)

    def n_parameters(self, n_features: int) -> int:
        net = make_mlp(n_features, self.effective_layers())
        return sum(p.numel() for p in net.parameters())

    # ------------------------------------------------------------------ sklearn API
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = unique_labels(y)
        if len(self.classes_) != 2:
            raise ValueError("TorchMLPClassifier is a binary classifier")
        t = torch.from_numpy((np.asarray(y) == self.classes_[1]).astype(np.float32))
        x = torch.from_numpy(X)
        n = len(x)
        self.n_features_in_ = X.shape[1]

        g = torch.Generator().manual_seed(int(self.random_state))
        torch.manual_seed(int(self.random_state))
        self.net_ = make_mlp(X.shape[1], self.effective_layers())
        weights = [m.weight for m in self.net_ if isinstance(m, nn.Linear)]
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate_init)
        bce = nn.BCEWithLogitsLoss()
        bs = min(self.batch_size, n)

        best, stall, self.loss_curve_ = np.inf, 0, []
        self.net_.train()
        for epoch in range(self.max_iter):
            perm = torch.randperm(n, generator=g)
            total = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                logits = self.net_(x[idx]).squeeze(1)
                loss = bce(logits, t[idx])
                if self.alpha:
                    loss = loss + 0.5 * self.alpha * sum((w ** 2).sum() for w in weights) / len(idx)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            epoch_loss = total / n
            self.loss_curve_.append(epoch_loss)
            if epoch_loss > best - self.tol:     # scikit-learn's "no improvement" rule
                stall += 1
            else:
                stall = 0
            best = min(best, epoch_loss)
            if stall > self.n_iter_no_change:
                break
        self.n_iter_ = epoch + 1
        self.net_.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        check_is_fitted(self, "net_")
        p = torch.sigmoid(self.net_(torch.as_tensor(np.asarray(X, dtype=np.float32))).squeeze(1)).numpy()
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
