"""
MobileNetV3-Small backbone for retina classification, as an alternative
to the custom SmallRetinaCNN — motivated by SmallRetinaCNN's documented
run-to-run training instability on the real ~25-patient Bissig DIFF
cohort (see Findings Log, Finding 4).

Design decisions, and why:

1. Grayscale -> 3-channel via replication, not first-conv-layer surgery.
   MobileNetV3-Small's pretrained weights are for 3-channel ImageNet
   input. Replicating the single grayscale channel three times is the
   standard, simplest way to reuse a pretrained RGB network on grayscale
   medical images (rather than modifying the first conv layer's weight
   tensor, which is more surgery than this comparison needs and harder to
   explain/defend).

2. ImageNet normalization is applied inside forward(), not left to the
   caller. This project's own image convention is grayscale float32 in
   [0, 1] (see data/preprocessing.py, oct_reader.py) — but a pretrained
   ImageNet backbone expects its specific (mean, std) normalization to
   behave as trained. Baking this in means every caller gets it for free
   and can't forget it.

3. Backbone frozen by default. MobileNetV3-Small has ~2.5M parameters;
   the real Bissig cohort has ~25 patients. Fine-tuning the whole network
   would almost certainly overfit. Frozen-backbone + trainable-classifier
   is the standard, defensible small-N transfer-learning setup.
   unfreeze_last_n_blocks exists as an explicit, opt-in escape hatch if a
   later comparison wants to test partial fine-tuning, not a default.

4. SQUARE input only for the first real comparison against the existing
   custom CNN, deliberately. MobileNetV3-Small technically accepts
   arbitrary (even rectangular) resolutions (verified below), but it was
   pretrained on roughly-square natural images — feeding it Bissig's
   extreme ~31.7:1 aspect-preserving shape would introduce a SECOND
   changed variable (architecture AND input distortion) in the same
   comparison, the exact confound this project already learned to avoid
   with the custom CNN's own aspect-ratio investigation (Finding 10).
   Compare architectures first, on the same square input already used for
   every existing real result; test aspect ratio x architecture jointly
   only as a clearly-labeled follow-up, if this first comparison is
   promising enough to warrant it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from neurovision.config import RANDOM_SEED


class MobileNetV3SmallRetina(nn.Module):
    """Single-risk-score retina classifier on a MobileNetV3-Small backbone.
    Input: (N, 1, H, W) grayscale float32 in [0, 1] — same convention as
    SmallRetinaCNN, so this is a drop-in architecture swap, not a new
    data-pipeline requirement."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
        dropout: float = 0.3,
    ):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)

        # Replace the ENTIRE classifier (not just its final layer). The
        # original ImageNet head is Linear(576,1024)->Hardswish->Dropout->
        # Linear(1024,1000) -- ~591K params in just the first layer alone.
        # Keeping that and swapping only the last layer leaves ~591K
        # trainable parameters for 28 real patients, which defeats the
        # entire point of using a frozen pretrained backbone: it would
        # still overfit just as badly as a from-scratch small CNN, only
        # with more parameters. Go straight from the backbone's real
        # pooled feature width (576, confirmed from the actual pretrained
        # classifier[0].in_features below, not assumed) to a single
        # output — a genuinely small head, matching the same size
        # discipline SmallRetinaCNN was built with.
        backbone_feature_dim = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone_feature_dim, 1),
        )

        # Registered as buffers (not plain attributes) so .to(device) moves
        # them automatically along with the rest of the model — a plain
        # tensor attribute would silently stay on CPU and crash on the
        # first GPU forward pass with a device-mismatch error.
        self.register_buffer("_mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1))

        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
            if unfreeze_last_n_blocks > 0:
                blocks = list(self.backbone.features.children())
                for block in blocks[-unfreeze_last_n_blocks:]:
                    for param in block.parameters():
                        param.requires_grad = True
        # classifier (the replaced head) is always trainable, frozen or not.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.repeat(1, 3, 1, 1)  # grayscale -> pseudo-RGB
        x = (x - self._mean) / self._std
        return self.backbone(x).squeeze(-1)  # raw logits

    def trainable_parameter_count(self) -> tuple[int, int]:
        """(trainable, total) — a quick, checkable sanity number, since
        'is the backbone actually frozen' should be verifiable, not just
        assumed from reading the freeze_backbone flag."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


@dataclass
class MobileNetRetinaResult:
    """Mirrors RetinaCnnResult's shape exactly (model, train_losses,
    predict_proba) so this drops into the exact same evaluation functions
    (mean_cv_auroc in run_real_data_permutation_test.py /
    run_aspect_ratio_comparison.py) with zero changes to those functions —
    only the training call changes."""
    model: MobileNetV3SmallRetina
    train_losses: list[float] = field(default_factory=list)

    def predict_proba(self, images: np.ndarray, device: str = "cpu") -> np.ndarray:
        self.model.eval()
        x = torch.from_numpy(images).float().unsqueeze(1).to(device)
        with torch.no_grad():
            logits = self.model(x)
        return torch.sigmoid(logits).cpu().numpy()


def train_mobilenet_retina(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 8,
    device: str = "cpu",
    seed: int = RANDOM_SEED,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_n_blocks: int = 0,
) -> MobileNetRetinaResult:
    """Same call signature shape as train_retina_cnn (retina_cnn.py) —
    same (N, H, W) image convention, same epochs/lr/batch_size/device/seed
    parameters — so swapping which training function a pipeline script
    calls is the only change needed to compare architectures."""
    torch.manual_seed(seed)
    model = MobileNetV3SmallRetina(
        pretrained=pretrained, freeze_backbone=freeze_backbone, unfreeze_last_n_blocks=unfreeze_last_n_blocks
    ).to(device)

    # Only pass trainable parameters to the optimizer — passing frozen
    # ones too is harmless (they'd just never get a gradient), but this
    # keeps the intent explicit and matches the trainable_parameter_count
    # check.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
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
            epoch_loss += loss.item() * xb.size(0)
        losses.append(epoch_loss / len(train_images))

    return MobileNetRetinaResult(model=model, train_losses=losses)
