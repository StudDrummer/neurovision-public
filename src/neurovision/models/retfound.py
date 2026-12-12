"""
Frozen feature extractor for the REAL RETFound OCT checkpoint
(YukunZhou/RETFound_mae_natureOCT on Hugging Face — gated, requires an
authenticated HF token with access granted).

CONFIRMED REAL CHECKPOINT STRUCTURE (2026-10-05, inspected directly via
`torch.load(..., weights_only=False)` on the real downloaded .pth, not
assumed from the model card alone): a standard MAE pretraining checkpoint
dict with keys {model, optimizer, epoch, scaler, args}. `args` confirms
model='mae_vit_large_patch16', input_size=224 — matching config.json's
{"architectures": ["ViT-Large"], "hidden_size": 1024, "num_attention_heads":
16, "num_hidden_layers": 24, "patch_size": 16, "image_size": 224,
"fine_tuned": false}. `args.resume` ('./mae_pretrain_vit_large_full.pth')
confirms this continues MAE pretraining from ImageNet-MAE weights onto OCT
images (MEH MIDAS), not a from-scratch OCT model — so ImageNet mean/std
normalization (the standard MAE/timm default) is used below, not an
OCT-specific statistic (none is given anywhere in the checkpoint or model
card).

model['model'] has 398 keys: 294 ENCODER keys (cls_token, pos_embed,
patch_embed.proj.{weight,bias}, blocks.0..23.*, norm.{weight,bias} — a
plain pre-norm ViT-Large/16 block: LN1->MHSA(16 heads, qkv-combined,
no layer-scale/gamma params present)->residual, LN2->MLP(fc1 1024->4096,
GELU, fc2 4096->1024)->residual) plus 104 DECODER keys (decoder_*,
mask_token) that only exist for MAE's reconstruction pretraining objective
and are dropped here — "fine_tuned": false in config.json confirms this
checkpoint has no classification head (no fc_norm/head.* keys either), so
there is nothing to fine-tune away; this file only ever uses the encoder.

FROZEN-EMBEDDING CONVENTION (an explicit choice, not something the
checkpoint encodes): embedding = the CLS token's hidden state after the
encoder's final shared LayerNorm (`norm`). This is the standard, default
plain-ViT frozen-feature convention (timm's VisionTransformer.
forward_features with global_pool=False) — chosen because this
pretraining-only checkpoint has no fc_norm weight, which is what RETFound's
own fine-tuning code (models_vit.py) adds ONLY when global_pool=True is
selected for a downstream classification head; absent that, there is no
checkpoint-encoded signal preferring mean-pooled-patch-tokens over CLS, so
the unambiguous plain-ViT default is used instead of guessing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EMBED_DIM = 1024
DEPTH = 24
NUM_HEADS = 16
PATCH_SIZE = 16
IMG_SIZE = 224
MLP_RATIO = 4

# Standard MAE/timm default (ImageNet) normalization — see module
# docstring: this checkpoint continues pretraining from ImageNet-MAE
# weights, and no OCT-specific mean/std is given anywhere in the
# checkpoint or model card, so the inherited default is used, not guessed
# from scratch.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_DECODER_KEY_PREFIXES = ("decoder_", "mask_token")


class SchemaError(RuntimeError):
    pass


class _Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    """Plain pre-norm ViT block — confirmed real structure (no layer-scale
    gamma parameters in the checkpoint's state dict)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _PatchEmbed(nn.Module):
    """Wraps the Conv2d in a `.proj` submodule to match the checkpoint's
    real key names (`patch_embed.proj.{weight,bias}`, confirmed via direct
    inspection — not a bare `patch_embed.{weight,bias}` Conv2d)."""

    def __init__(self, patch_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class RETFoundViT(nn.Module):
    """ViT-Large/16 encoder matching the real RETFound_mae_natureOCT
    checkpoint's confirmed state-dict keys exactly (see module docstring).
    forward() returns the (B, EMBED_DIM) frozen CLS-token embedding."""

    def __init__(
        self,
        img_size: int = IMG_SIZE,
        patch_size: int = PATCH_SIZE,
        embed_dim: int = EMBED_DIM,
        depth: int = DEPTH,
        num_heads: int = NUM_HEADS,
        mlp_ratio: int = MLP_RATIO,
    ):
        super().__init__()
        self.img_size = img_size
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = _PatchEmbed(patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([_Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, n_patches, embed_dim)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0]  # CLS token — see module docstring for why


def _load_raw_checkpoint(checkpoint_path: Path) -> dict:
    """Thin wrapper around torch.load so tests can monkeypatch this one
    function with a small fake state dict instead of needing the real
    3.7GB .pth file."""
    return torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)


def load_retfound_encoder(
    checkpoint_path: Path,
    device: str = "cpu",
    img_size: int = IMG_SIZE,
    patch_size: int = PATCH_SIZE,
    embed_dim: int = EMBED_DIM,
    depth: int = DEPTH,
    num_heads: int = NUM_HEADS,
    mlp_ratio: int = MLP_RATIO,
) -> RETFoundViT:
    """
    Load the real checkpoint's encoder weights (dropping decoder_*/
    mask_token — see module docstring) into a fresh RETFoundViT, frozen
    (requires_grad_(False), eval mode) and moved to `device`. Raises if the
    checkpoint's encoder keys don't match this module's architecture
    exactly (strict=True) — a silent partial load would mean every
    downstream embedding is wrong, not a recoverable situation.

    The img_size/patch_size/embed_dim/depth/num_heads/mlp_ratio arguments
    default to the real checkpoint's confirmed architecture and exist so
    tests can build this against a tiny fake checkpoint instead of the
    real 3.7GB file (a real-size instantiation is ~300M params, wasteful
    to construct repeatedly just to test the loading/dropping logic).
    """
    raw = _load_raw_checkpoint(checkpoint_path)
    if not isinstance(raw, dict) or "model" not in raw:
        raise SchemaError(
            f"{checkpoint_path}: expected a dict with a 'model' key (the real RETFound "
            f"MAE-pretraining checkpoint format), got {type(raw)} "
            f"{'with keys ' + str(list(raw.keys())) if isinstance(raw, dict) else ''}."
        )
    full_state_dict = raw["model"]
    encoder_state_dict = {k: v for k, v in full_state_dict.items() if not k.startswith(_DECODER_KEY_PREFIXES)}

    model = RETFoundViT(
        img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
        depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
    )
    missing, unexpected = model.load_state_dict(encoder_state_dict, strict=False)
    if missing or unexpected:
        raise SchemaError(
            f"{checkpoint_path}: encoder state dict does not match RETFoundViT's architecture "
            f"exactly — missing={missing}, unexpected={unexpected}. Do not trust embeddings from "
            f"a partially-loaded model; inspect the checkpoint's real keys before proceeding."
        )
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    return model


def extract_embeddings(
    model: RETFoundViT,
    images: np.ndarray,
    device: str = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """
    images: (N, H, W) grayscale float array in [0, 1], H=W=IMG_SIZE (the
    caller is responsible for the resize/pad rule — see
    data/retfound_preprocessing.py). Replicates to 3 channels (standard
    practice for an RGB-pretrained backbone on grayscale medical images —
    no OCT-specific 3-channel encoding exists) and applies ImageNet
    normalization (see module docstring). No fine-tuning: every forward
    pass runs under torch.no_grad() and the model's weights are frozen by
    load_retfound_encoder.

    Returns (N, EMBED_DIM) float32 embeddings.
    """
    img_size = model.img_size
    if images.ndim != 3 or images.shape[1] != img_size or images.shape[2] != img_size:
        raise SchemaError(f"expected images of shape (N, {img_size}, {img_size}), got {images.shape}.")

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)  # (B, 1, H, W) -> (B, 3, H, W)
            x = (x - mean) / std
            out = model(x)
            embeddings.append(out.cpu().numpy())
    return np.concatenate(embeddings, axis=0).astype(np.float32)
