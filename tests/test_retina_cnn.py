import numpy as np
import pytest
import torch

from neurovision.data.synthetic import synthetic_image_cohort
from neurovision.models.retina_cnn import SmallRetinaCNN, train_retina_cnn


def test_retina_cnn_trains_and_loss_decreases():
    images, labels, _ = synthetic_image_cohort(n_ad=20, n_hc=20, modality="octa", image_size=32, seed=1)
    result = train_retina_cnn(images, labels.astype(np.float32), image_size=32, epochs=10, batch_size=8)
    assert len(result.train_losses) == 10
    # loss should generally trend down over 10 epochs on this toy problem
    assert result.train_losses[-1] < result.train_losses[0]


def test_retina_cnn_predict_proba_shape_and_range():
    images, labels, _ = synthetic_image_cohort(n_ad=10, n_hc=10, modality="octa", image_size=32, seed=1)
    result = train_retina_cnn(images, labels.astype(np.float32), image_size=32, epochs=5, batch_size=4)
    probs = result.predict_proba(images)
    assert probs.shape == (20,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_small_retina_cnn_accepts_genuinely_rectangular_input():
    """Real aspect-preserving Bissig resize shape (from
    compute_aspect_preserving_shape), NOT square — forward pass must
    produce a correctly-shaped output rather than a flatten/fc1 size
    mismatch."""
    height, width = 22, 696  # real aspect-preserving shape at the 128x128 pixel budget
    model = SmallRetinaCNN(input_height=height, input_width=width)
    batch = torch.randn(4, 1, height, width)
    out = model(batch)
    assert out.shape == (4,)


def test_small_retina_cnn_requires_input_height_and_width_together():
    with pytest.raises(ValueError, match="must be given together"):
        SmallRetinaCNN(input_height=22)
    with pytest.raises(ValueError, match="must be given together"):
        SmallRetinaCNN(input_width=696)


def test_train_retina_cnn_trains_on_rectangular_images_ignoring_wrong_square_image_size():
    """The important regression test: image_size is a deliberately WRONG
    square value (999, matching neither the real height nor width) —
    train_retina_cnn must still work correctly because it reads the
    model's input shape from train_images.shape[1:3], not from
    image_size. Before this change, passing a mismatched image_size here
    would have built a square-shaped model whose fc1 doesn't match the
    actual flattened rectangular feature map."""
    rng = np.random.default_rng(0)
    n, height, width = 12, 16, 40  # genuinely rectangular, height != width
    images = rng.random((n, height, width)).astype(np.float32)
    labels = np.array([0, 1] * (n // 2), dtype=np.float32)

    result = train_retina_cnn(images, labels, image_size=999, epochs=2, batch_size=4)
    assert result.model.fc1.in_features == 64 * (height // 8) * (width // 8)

    probs = result.predict_proba(images)
    assert probs.shape == (n,)
    assert (probs >= 0).all() and (probs <= 1).all()
