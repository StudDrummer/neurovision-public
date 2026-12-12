import numpy as np
import torch

from neurovision.data.synthetic import synthetic_image_cohort
from neurovision.models.mobilenet_retina import MobileNetV3SmallRetina, train_mobilenet_retina


def test_mobilenet_retina_trains_and_loss_decreases():
    images, labels, _ = synthetic_image_cohort(n_ad=20, n_hc=20, modality="octa", image_size=32, seed=1)
    result = train_mobilenet_retina(
        images, labels.astype(np.float32), epochs=10, batch_size=8, pretrained=False
    )
    assert len(result.train_losses) == 10
    assert result.train_losses[-1] < result.train_losses[0]


def test_mobilenet_retina_predict_proba_shape_and_range():
    images, labels, _ = synthetic_image_cohort(n_ad=10, n_hc=10, modality="octa", image_size=32, seed=1)
    result = train_mobilenet_retina(
        images, labels.astype(np.float32), epochs=3, batch_size=4, pretrained=False
    )
    probs = result.predict_proba(images)
    assert probs.shape == (20,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_mobilenet_retina_accepts_grayscale_input_via_replication():
    """Forward pass takes (N, 1, H, W) grayscale, same convention as
    SmallRetinaCNN — verifies the repeat-to-3-channel + ImageNet
    normalization inside forward() doesn't crash or change output shape."""
    model = MobileNetV3SmallRetina(pretrained=False)
    batch = torch.rand(4, 1, 64, 64)
    out = model(batch)
    assert out.shape == (4,)


def test_mobilenet_retina_freeze_backbone_leaves_only_classifier_trainable():
    frozen = MobileNetV3SmallRetina(pretrained=False, freeze_backbone=True)
    trainable, total = frozen.trainable_parameter_count()
    classifier_params = sum(p.numel() for p in frozen.backbone.classifier.parameters())
    assert trainable == classifier_params
    assert trainable < total


def test_mobilenet_retina_unfreeze_last_n_blocks_increases_trainable_count():
    frozen = MobileNetV3SmallRetina(pretrained=False, freeze_backbone=True, unfreeze_last_n_blocks=0)
    partially_unfrozen = MobileNetV3SmallRetina(pretrained=False, freeze_backbone=True, unfreeze_last_n_blocks=2)
    frozen_trainable, _ = frozen.trainable_parameter_count()
    partial_trainable, _ = partially_unfrozen.trainable_parameter_count()
    assert partial_trainable > frozen_trainable
