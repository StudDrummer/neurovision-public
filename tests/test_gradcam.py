import numpy as np
import torch

from neurovision.data.synthetic import synthetic_image_cohort
from neurovision.explainability.gradcam import GradCAM, saliency_weighted_region_mask
from neurovision.models.retina_cnn import train_retina_cnn


def test_gradcam_produces_valid_saliency_map():
    images, labels, _ = synthetic_image_cohort(n_ad=10, n_hc=10, modality="octa", image_size=32, seed=1)
    result = train_retina_cnn(images, labels.astype(np.float32), image_size=32, epochs=5, batch_size=4)

    cam = GradCAM(result.model, target_layer_name="conv3")
    img_t = torch.from_numpy(images[0]).float().unsqueeze(0).unsqueeze(0)
    saliency = cam(img_t)
    cam.close()

    assert saliency.shape == (32, 32)
    assert saliency.min() >= 0.0 and saliency.max() <= 1.0


def test_saliency_weighted_region_mask_selects_top_fraction():
    saliency = np.linspace(0, 1, 100).reshape(10, 10)
    mask = saliency_weighted_region_mask(saliency, top_fraction=0.2)
    assert 0.15 <= mask.mean() <= 0.25
