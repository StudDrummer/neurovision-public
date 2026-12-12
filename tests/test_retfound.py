import numpy as np
import pytest
import torch

from neurovision.models import retfound
from neurovision.models.retfound import (
    RETFoundViT,
    SchemaError,
    extract_embeddings,
    load_retfound_encoder,
)

# Tiny architecture so tests don't pay the ~300M-param real-size cost.
TINY_KWARGS = dict(img_size=32, patch_size=16, embed_dim=8, depth=2, num_heads=2, mlp_ratio=2)


def _fake_checkpoint():
    """A tiny encoder's real state dict, plus junk decoder_*/mask_token
    keys that must be dropped — mirrors the real checkpoint's structure
    (confirmed real: 294 encoder keys + 104 decoder/mask_token keys)
    without needing the real 3.7GB file."""
    tiny_model = RETFoundViT(**TINY_KWARGS)
    encoder_sd = tiny_model.state_dict()
    full_sd = dict(encoder_sd)
    full_sd["decoder_pos_embed"] = torch.zeros(1, 5, 4)
    full_sd["decoder_blocks.0.norm1.weight"] = torch.zeros(4)
    full_sd["mask_token"] = torch.zeros(1, 1, 4)
    return {"model": full_sd, "optimizer": {}, "epoch": 800, "scaler": None, "args": object()}, tiny_model


def test_load_retfound_encoder_raises_on_non_dict_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: [1, 2, 3])
    with pytest.raises(SchemaError, match="expected a dict"):
        load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)


def test_load_retfound_encoder_raises_when_model_key_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: {"not_model": {}})
    with pytest.raises(SchemaError, match="expected a dict"):
        load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)


def test_load_retfound_encoder_drops_decoder_keys_and_loads_encoder_exactly(monkeypatch, tmp_path):
    fake_ckpt, tiny_model = _fake_checkpoint()
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: fake_ckpt)

    loaded = load_retfound_encoder(tmp_path / "fake.pth", device="cpu", **TINY_KWARGS)

    # Every real encoder parameter made it through unchanged (decoder junk
    # dropped without complaint, since it's never part of RETFoundViT).
    for (name, expected), (_, actual) in zip(tiny_model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(expected, actual), name


def test_load_retfound_encoder_raises_on_missing_encoder_key(monkeypatch, tmp_path):
    """If the real checkpoint's encoder is missing a key this architecture
    expects (e.g. a future RETFound release renames something), that must
    raise loudly rather than silently leave a parameter at its random
    initialization."""
    fake_ckpt, _ = _fake_checkpoint()
    del fake_ckpt["model"]["norm.weight"]
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: fake_ckpt)

    with pytest.raises(SchemaError, match="missing="):
        load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)


def test_load_retfound_encoder_freezes_and_sets_eval_mode(monkeypatch, tmp_path):
    fake_ckpt, _ = _fake_checkpoint()
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: fake_ckpt)

    model = load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())


def test_extract_embeddings_returns_expected_shape_and_is_deterministic(monkeypatch, tmp_path):
    fake_ckpt, _ = _fake_checkpoint()
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: fake_ckpt)
    model = load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)

    images = np.random.default_rng(0).random((5, 32, 32)).astype(np.float32)
    emb1 = extract_embeddings(model, images, device="cpu", batch_size=2)
    emb2 = extract_embeddings(model, images, device="cpu", batch_size=5)

    assert emb1.shape == (5, 8)  # (N, embed_dim)
    assert emb1.dtype == np.float32
    np.testing.assert_allclose(emb1, emb2, atol=1e-5)  # batch size must not change results


def test_extract_embeddings_rejects_wrong_image_size(monkeypatch, tmp_path):
    fake_ckpt, _ = _fake_checkpoint()
    monkeypatch.setattr(retfound, "_load_raw_checkpoint", lambda p: fake_ckpt)
    model = load_retfound_encoder(tmp_path / "fake.pth", **TINY_KWARGS)

    wrong_size_images = np.zeros((3, 224, 224), dtype=np.float32)
    with pytest.raises(SchemaError, match="expected images of shape"):
        extract_embeddings(model, wrong_size_images, device="cpu")
