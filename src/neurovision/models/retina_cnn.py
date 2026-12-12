"""
Model 2 — Retina-only deep learning classifier.

Design choices are all driven by one fact: Bissig (n=28 patients) and
ROSE-1 (n=39 patients) are TINY by deep-learning standards. Every choice
below trades a bit of raw capacity for resistance to overfitting:

  - A shallow custom CNN by default (not a 25M-parameter ResNet-50) —
    torchvision's ResNet18 is offered as an option, but with pretrained=
    False by default, since (a) this sandbox's network policy blocks
    torchvision's weight-download host, and (b) ImageNet-pretrained
    features are a debatable fit for grayscale medical volumes anyway;
    make this an explicit, documented choice for you and your mentor,
    not a silent default.
  - Heavy dropout + weight decay
  - Single-channel (grayscale) input — OCT/OCTA are not RGB
  - A `predict_proba` interface matching clinical_baseline.py so
    evaluation/metrics.py and stats/delong.py treat every model the same
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from neurovision.config import RANDOM_SEED


class SmallRetinaCNN(nn.Module):
    """A deliberately small CNN for single-channel retinal images."""

    def __init__(
        self,
        image_size: int = 128,
        input_height: int | None = None,
        input_width: int | None = None,
        dropout: float = 0.5,
    ):
        """
        image_size: original square-input behavior, unchanged — ignored
        if input_height/input_width are given instead.
        input_height/input_width: alternative to image_size for
        genuinely rectangular input (e.g. an aspect-preserving Bissig
        resize like 22x696, see data/oct_reader.py's
        compute_aspect_preserving_shape). Must be given together — either
        both or neither, never just one, since a single dimension alone
        can't determine fc1's flattened size.
        """
        super().__init__()
        if (input_height is None) != (input_width is None):
            raise ValueError(
                "input_height and input_width must be given together (both or "
                f"neither), got input_height={input_height!r}, input_width={input_width!r}."
            )
        height = input_height if input_height is not None else image_size
        width = input_width if input_width is not None else image_size

        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        # Three MaxPool2d(2) halvings in a row == floor-dividing by 8 in
        # one step (a standard integer-floor-division identity), exactly
        # matching the actual pooled tensor size for ANY height/width, not
        # just ones that happen to be square or powers of 2 — no
        # approximation risk from generalizing this to two dimensions.
        reduced_h = height // 8
        reduced_w = width // 8
        self.fc1 = nn.Linear(64 * reduced_h * reduced_w, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x).squeeze(-1)  # raw logits


@dataclass
class RetinaCnnResult:
    model: SmallRetinaCNN
    train_losses: list[float]

    def predict_proba(self, images: np.ndarray, device: str = "cpu", batch_size: int = 16) -> np.ndarray:
        self.model.eval()
        x = torch.from_numpy(images).float().unsqueeze(1).to(device)  # (N,1,H,W)
        probs = []
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                logits = self.model(x[i : i + batch_size])
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs)


def train_retina_cnn(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    image_size: int = 128,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 8,
    device: str = "cpu",
    seed: int = RANDOM_SEED,
) -> RetinaCnnResult:
    """
    Train the small CNN on 2D grayscale images (N, H, W) with binary labels.
    For OCT volumes, flatten to per-slice examples first via
    preprocessing.slices_to_2d_dataset and split by PATIENT, never by
    slice — see data/splits.py.

    image_size: kept as a parameter for backward compatibility with
    existing callers, but NOT used to build the model — the model's
    actual input height/width is read directly from
    train_images.shape[1:3] (the real array shape) instead. This closes a
    real footgun: previously, a caller passing genuinely rectangular
    images (H != W, e.g. an aspect-preserving Bissig resize) but
    forgetting to also update image_size would silently build a
    SQUARE-shaped SmallRetinaCNN whose fc1 size doesn't match the actual
    flattened feature map — either crashing with a cryptic matmul shape
    error deep in the first forward pass, or worse, going undetected if
    the mismatched sizes happened to coincide. Deriving shape from the
    array itself makes that class of bug impossible rather than merely
    documented against.
    """
    torch.manual_seed(seed)
    input_height, input_width = train_images.shape[1], train_images.shape[2]
    model = SmallRetinaCNN(input_height=input_height, input_width=input_width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    x = torch.from_numpy(train_images).float().unsqueeze(1)
    y = torch.from_numpy(train_labels).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)

    losses = []
    model.train()
    for _epoch in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        losses.append(epoch_loss / len(train_images))

    return RetinaCnnResult(model=model, train_losses=losses)
