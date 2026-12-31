"""Fast checks (no private data needed): python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abl.mlp import TorchMLPClassifier, make_mlp  # noqa: E402
from abl.segmentation import UNet, make_loss, scores, split_3way, to_gray  # noqa: E402


def test_mlp_layers_and_drop_layer():
    m = TorchMLPClassifier(hidden_layer_sizes=(32, 16))
    assert m.effective_layers() == (32, 16)
    assert TorchMLPClassifier(drop_layer=0).effective_layers() == (16,)    # remove the FIRST hidden layer
    assert TorchMLPClassifier(drop_layer=1).effective_layers() == (32,)    # remove the SECOND hidden layer
    # 30 inputs: 30*32+32 + 32*16+16 + 16*1+1
    assert m.n_parameters(30) == 30 * 32 + 32 + 32 * 16 + 16 + 16 + 1


def test_mlp_learns_and_is_sklearn_compatible():
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    clf = TorchMLPClassifier(hidden_layer_sizes=(8,), learning_rate_init=1e-2, max_iter=300)
    assert cross_val_score(clone(clf), X, y, cv=3).mean() > 0.9
    p = clf.fit(X, y).predict_proba(X)
    assert p.shape == (200, 2) and np.allclose(p.sum(1), 1)


def test_mlp_is_reproducible():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4)); y = (X[:, 0] > 0).astype(int)
    a = TorchMLPClassifier((8,), max_iter=50, random_state=3).fit(X, y).predict_proba(X)
    b = TorchMLPClassifier((8,), max_iter=50, random_state=3).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)


@pytest.mark.parametrize("skip", [True, False])
def test_unet_shapes_with_and_without_skips(skip):
    m = UNet(base_filters=8, depth=3, skip=skip)
    assert m(torch.rand(2, 3, 64, 64)).shape == (2, 1, 64, 64)


def test_removing_skips_removes_parameters():
    assert sum(p.numel() for p in UNet(8, skip=False).parameters()) < sum(p.numel() for p in UNet(8).parameters())


def test_split_is_tutorial10_split():
    tr, va, te = split_3way(64)
    assert len(set(tr) | set(va) | set(te)) == 64 and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert split_3way(64) == (tr, va, te)          # deterministic


def test_gray_and_metrics():
    x = torch.rand(2, 3, 16, 16)
    g = to_gray(x)
    assert g.shape == x.shape and torch.allclose(g[:, 0], g[:, 2])
    m = (torch.rand(2, 1, 16, 16) > 0.5).float()
    assert abs(scores(m, m)["iou"] - 1) < 1e-6
    assert make_loss("bce_dice")(torch.zeros(2, 1, 16, 16), m) > make_loss("bce")(torch.zeros(2, 1, 16, 16), m)
