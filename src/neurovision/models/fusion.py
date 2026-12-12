"""
Model 4/5 — Multimodal fusion (clinical + retina, optionally + APOE).

STATUS (be honest about this every time you touch this file): no
currently-accessible dataset links a retinal image to a longitudinal
Alzheimer's outcome for the SAME patient. Bissig/ROSE-1 give real
images without longitudinal clinical follow-up; ADNI gives real
longitudinal clinical follow-up without retinal images. This file is
therefore ENGINEERING-VALIDATED on `data.synthetic.synthetic_linked_multimodal_cohort`,
not scientifically validated on any real result.

The moment UK Biobank / AlzEye access is granted, the only change needed
is in pipeline/train_fusion_model.py: swap the synthetic loader for a
real one that returns the same (clinical_df, images) shape. Nothing in
this file changes. That is the entire point of building it now.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurovision.config import RANDOM_SEED


class ImageEncoder(nn.Module):
    """Small conv encoder producing a fixed-size embedding per image."""

    def __init__(self, image_size: int = 64, embedding_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        reduced = image_size // 4
        self.fc = nn.Linear(16 * reduced * reduced, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return F.relu(self.fc(x))


class ClinicalEncoder(nn.Module):
    """Small MLP producing a fixed-size embedding per clinical feature vector."""

    def __init__(self, n_clinical_features: int, embedding_dim: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(n_clinical_features, 32)
        self.fc2 = nn.Linear(32, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))


class FusionModel(nn.Module):
    """
    Concatenation fusion of image + clinical embeddings -> risk score.

    `fusion_mode="concat"` (default) is the simplest, most defensible
    choice for a small dataset. `fusion_mode="attention"` is included as
    an option per the original blueprint (Section 10, Model 4) but should
    only be preferred once you have enough real linked data that the
    extra attention-fusion parameters won't just overfit.
    """

    def __init__(
        self,
        n_clinical_features: int,
        image_size: int = 64,
        image_embedding_dim: int = 32,
        clinical_embedding_dim: int = 16,
        fusion_mode: str = "concat",
        dropout: float = 0.4,
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.image_encoder = ImageEncoder(image_size, image_embedding_dim)
        self.clinical_encoder = ClinicalEncoder(n_clinical_features, clinical_embedding_dim)

        if fusion_mode == "attention":
            # clinical is projected to image_embedding_dim BEFORE concatenation,
            # so the attention layer's input width is 2x image_embedding_dim.
            self.clinical_proj = nn.Linear(clinical_embedding_dim, image_embedding_dim)
            self.attn = nn.Linear(image_embedding_dim * 2, 2)
            fused_dim = image_embedding_dim  # weighted sum of matching-dim embeddings
        else:
            fused_dim = image_embedding_dim + clinical_embedding_dim

        self.dropout = nn.Dropout(dropout)
        self.risk_head = nn.Linear(fused_dim, 1)

    def forward(self, image: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        img_emb = self.image_encoder(image)
        clin_emb = self.clinical_encoder(clinical)

        if self.fusion_mode == "attention":
            clin_proj = self.clinical_proj(clin_emb)
            weights = torch.softmax(self.attn(torch.cat([img_emb, clin_proj], dim=1)), dim=1)
            fused = weights[:, 0:1] * img_emb + weights[:, 1:2] * clin_proj
        else:
            fused = torch.cat([img_emb, clin_emb], dim=1)

        fused = self.dropout(fused)
        return self.risk_head(fused).squeeze(-1)  # raw logits (risk score)


@dataclass
class FusionResult:
    model: FusionModel
    train_losses: list[float]

    def predict_risk(self, images: np.ndarray, clinical: np.ndarray, device: str = "cpu") -> np.ndarray:
        self.model.eval()
        img_t = torch.from_numpy(images).float().unsqueeze(1).to(device)
        clin_t = torch.from_numpy(clinical).float().to(device)
        with torch.no_grad():
            logits = self.model(img_t, clin_t)
        return torch.sigmoid(logits).cpu().numpy()


def train_fusion_model(
    images: np.ndarray,
    clinical: np.ndarray,
    labels: np.ndarray,
    image_size: int = 64,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 16,
    fusion_mode: str = "concat",
    device: str = "cpu",
    seed: int = RANDOM_SEED,
) -> FusionResult:
    torch.manual_seed(seed)
    model = FusionModel(
        n_clinical_features=clinical.shape[1],
        image_size=image_size,
        fusion_mode=fusion_mode,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    img_t = torch.from_numpy(images).float().unsqueeze(1)
    clin_t = torch.from_numpy(clinical).float()
    y_t = torch.from_numpy(labels).float()

    n = len(labels)
    losses = []
    model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb_img, xb_clin, yb = img_t[idx].to(device), clin_t[idx].to(device), y_t[idx].to(device)
            optimizer.zero_grad()
            logits = model(xb_img, xb_clin)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        losses.append(epoch_loss / n)

    return FusionResult(model=model, train_losses=losses)
