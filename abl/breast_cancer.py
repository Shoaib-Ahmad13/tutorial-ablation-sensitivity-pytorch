"""Data, model builder and evaluator for the handout experiments (Breast Cancer, 5-fold CV)."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .mlp import TorchMLPClassifier

DATA = load_breast_cancer()
X, y = DATA.data, DATA.target
NAMES = list(DATA.feature_names)
GROUPS = {
    "mean": [i for i, n in enumerate(NAMES) if n.startswith("mean")],
    "error": [i for i, n in enumerate(NAMES) if "error" in n],
    "worst": [i for i, n in enumerate(NAMES) if n.startswith("worst")],
}

# 5-fold stratified cross-validation, same folds for every experiment (as in the handout)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def build(scale=True, layers=(32, 16), alpha=1e-3, lr=1e-3, seed=0, drop_layer=None):
    """The handout's build(), with the PyTorch MLP and an extra switch to remove a hidden layer by position."""
    mlp = TorchMLPClassifier(hidden_layer_sizes=layers, alpha=alpha, learning_rate_init=lr,
                             max_iter=1000, random_state=seed, drop_layer=drop_layer)
    return make_pipeline(StandardScaler(), mlp) if scale else mlp


def cv_scores(model, X_=None):
    """Accuracy (%) of each of the 5 folds."""
    return cross_val_score(model, X if X_ is None else X_, y, cv=CV, scoring="accuracy") * 100


def evaluate(model, X_=None):
    """Mean and standard deviation of the 5-fold accuracy, in %."""
    s = cv_scores(model, X_)
    return s.mean(), s.std()


def drop(cols):
    return np.delete(X, cols, axis=1)
