"""Task 3: my case study from Tutorial 10, a U-Net that segments a blue marker in my own photos.

The model, data split, augmentation and loss are those of Tutorial 10's final model. Every component that the
ablation study removes has a switch:

    skip        - the encoder-to-decoder skip connections (the defining part of U-Net)
    batch_norm  - BatchNorm after every convolution
    loss        - "bce_dice" (full) or "bce" (no Dice term)
    augment     - random flips and brightness changes during training
    colour      - RGB input, or the same photo in grayscale (removes colour information)

Training: Adam, 40 epochs, batch 8, the epoch with the best validation IoU is kept, and the score is the IoU
on the held-out test photos (never used for training or for choosing the epoch).
"""
import copy
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================================ data
def load_folder(root, img_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """images (N,3,H,W) in 0..1 and masks (N,1,H,W) in {0,1} from root/images and root/masks."""
    root = Path(root)
    if not (root / "images").is_dir() or not (root / "masks").is_dir():
        raise FileNotFoundError(f"Expected '{root / 'images'}' and '{root / 'masks'}'. "
                                "Use the same data/my_dataset folder as Tutorial 10.")
    masks = {p.stem: p for p in (root / "masks").iterdir() if p.suffix.lower() in IMG_EXT}
    xs, ys = [], []
    for p in sorted((root / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT or p.stem not in masks:
            continue
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        m = Image.open(masks[p.stem]).convert("L").resize((img_size, img_size), Image.NEAREST)
        xs.append(torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1))
        ys.append(torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None])
    if not xs:
        raise FileNotFoundError(f"No image/mask pairs found in {root}")
    return torch.stack(xs), torch.stack(ys)


def split_3way(n: int, val_ratio=0.1, test_ratio=0.2, seed=42):
    """Exactly Tutorial 10's train/validation/test split (same seed gives the same test photos)."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_test, n_val = max(1, round(n * test_ratio)), max(1, round(n * val_ratio))
    return sorted(idx[n_test + n_val:]), sorted(idx[n_test:n_test + n_val]), sorted(idx[:n_test])


def to_gray(x: torch.Tensor) -> torch.Tensor:
    """Luminance, repeated on 3 channels so the network shape does not change."""
    g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return g.repeat(1, 3, 1, 1)


def augment_batch(x, y, rng: random.Random):
    """Tutorial 10's augmentation, per image: horizontal/vertical flip, brightness x0.8-1.2."""
    x, y = x.clone(), y.clone()
    for i in range(len(x)):
        if rng.random() < 0.5:
            x[i], y[i] = x[i].flip(-1), y[i].flip(-1)
        if rng.random() < 0.5:
            x[i], y[i] = x[i].flip(-2), y[i].flip(-2)
        x[i] = (x[i] * rng.uniform(0.8, 1.2)).clamp(0, 1)
    return x, y


# ============================================================================ model
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout, bn=True):
        layers = []
        for i in range(2):
            layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=not bn)]
            layers += [nn.BatchNorm2d(cout)] if bn else []
            layers += [nn.ReLU(inplace=True)]
        super().__init__(*layers)


class UNet(nn.Module):
    """Tutorial 10's U-Net with an extra switch: skip=False removes every skip connection, so the decoder
    only sees the upsampled bottleneck features (a plain encoder-decoder)."""

    def __init__(self, base_filters=32, depth=3, batch_norm=True, skip=True):
        super().__init__()
        f = [base_filters * 2 ** i for i in range(depth + 1)]
        self.depth, self.skip = depth, skip
        self.enc = nn.ModuleList(DoubleConv(3 if i == 0 else f[i - 1], f[i], batch_norm) for i in range(depth))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(f[depth - 1], f[depth], batch_norm)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec = nn.ModuleList(DoubleConv(f[i + 1] + (f[i] if skip else 0), f[i], batch_norm)
                                 for i in range(depth - 1, -1, -1))
        self.head = nn.Conv2d(f[0], 1, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for d, s in zip(self.dec, reversed(skips)):
            x = self.up(x)
            x = d(torch.cat([x, s], 1) if self.skip else x)
        return self.head(x)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================================ loss and metrics
def soft_dice_loss(logits, t, smooth=1.0):
    p = torch.sigmoid(logits)
    inter = (p * t).sum((1, 2, 3))
    return (1 - (2 * inter + smooth) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + smooth)).mean()


def make_loss(name):
    bce = nn.BCEWithLogitsLoss()
    if name == "bce":
        return bce
    if name == "bce_dice":
        return lambda lg, t: bce(lg, t) + soft_dice_loss(lg, t)
    raise ValueError(name)


@torch.no_grad()
def predict_probs(model, x, bs=16):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + bs])) for i in range(0, len(x), bs)])


def scores(probs, masks, threshold=0.5):
    """Pooled pixel IoU, Dice, precision and recall over a set of images (same as Tutorial 10)."""
    p = (probs > threshold).float()
    tp, fp, fn = (p * masks).sum().item(), (p * (1 - masks)).sum().item(), ((1 - p) * masks).sum().item()
    eps = 1e-7
    return {"iou": tp / (tp + fp + fn + eps), "dice": 2 * tp / (2 * tp + fp + fn + eps),
            "precision": tp / (tp + fp + eps), "recall": tp / (tp + fn + eps)}


# ============================================================================ one experiment
@dataclass
class Config:
    skip: bool = True
    batch_norm: bool = True
    loss: str = "bce_dice"
    augment: bool = True
    colour: bool = True
    base_filters: int = 32
    depth: int = 3
    img_size: int = 128
    lr: float = 1e-3
    epochs: int = 40
    batch_size: int = 8
    seed: int = 0          # training seed (weights, batch order, augmentation); the data split is fixed


def train_eval(cfg: Config, data_dir, cache: Optional[dict] = None, keep_model: bool = False, verbose=False):
    """Train one configuration and return its test scores (+ the model if keep_model)."""
    cache = {} if cache is None else cache
    if cfg.img_size not in cache:
        cache[cfg.img_size] = load_folder(data_dir, cfg.img_size)
    X, Y = cache[cfg.img_size]
    if not cfg.colour:
        X = to_gray(X)
    tr, va, te = split_3way(len(X))

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    model = UNet(cfg.base_filters, cfg.depth, cfg.batch_norm, cfg.skip)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = make_loss(cfg.loss)
    Xtr, Ytr = X[tr], Y[tr]
    best, best_state, best_epoch, curve = -1.0, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = Xtr[idx], Ytr[idx]
            if cfg.augment:
                xb, yb = augment_batch(xb, yb, rng)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        v = scores(predict_probs(model, X[va]), Y[va])["iou"]
        curve.append(v)
        if v > best:
            best, best_state, best_epoch = v, copy.deepcopy(model.state_dict()), epoch
        if verbose:
            print(f"    epoch {epoch:2d} val IoU {v:.3f}", flush=True)
    model.load_state_dict(best_state)
    probs = predict_probs(model, X[te])
    out = {**asdict(cfg), **{f"test_{k}": v for k, v in scores(probs, Y[te]).items()},
           "best_val_iou": best, "best_epoch": best_epoch, "val_curve": curve,
           "params": n_params(model), "train_s": time.perf_counter() - t0}
    if keep_model:
        return out, model, (X[te], Y[te])
    return out
