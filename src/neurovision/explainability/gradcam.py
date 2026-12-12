"""
Grad-CAM (Selvaraju et al. 2017) for `models.retina_cnn.SmallRetinaCNN`.

Implemented manually with forward/backward hooks (no external XAI
dependency needed) so the exact mechanism is auditable line-by-line by
you, your mentor, and CodeRabbit — important for a project whose entire
"biological interpretation" section rests on this output being correct.

Pipeline position (Research Blueprint Part I, Section 9):
    retinal image -> AI prediction -> salient regions (THIS FILE)
    -> quantitative retinal measurements (models/retinal_features.py)
    -> statistical association (explainability/feature_association.py)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neurovision.models.retina_cnn import SmallRetinaCNN


class GradCAM:
    """Grad-CAM against a chosen convolutional layer of SmallRetinaCNN."""

    def __init__(self, model: SmallRetinaCNN, target_layer_name: str = "conv3"):
        self.model = model
        self.target_layer = getattr(model, target_layer_name)
        self._activations = None
        self._gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module, _input, output):
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def __call__(self, image: torch.Tensor) -> np.ndarray:
        """
        image: (1, 1, H, W) tensor, requires no grad set by caller (we
        handle it). Returns a (H, W) saliency map in [0, 1], upsampled to
        the input resolution.
        """
        self.model.zero_grad()
        image = image.clone().requires_grad_(True)
        logit = self.model(image)  # scalar-per-sample logit
        logit.backward(torch.ones_like(logit))

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # global-avg-pool gradients
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min < 1e-8:
            return np.zeros_like(cam)
        return (cam - cam_min) / (cam_max - cam_min)

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def saliency_weighted_region_mask(saliency: np.ndarray, top_fraction: float = 0.2) -> np.ndarray:
    """Boolean mask of the top `top_fraction` most-salient pixels."""
    threshold = np.quantile(saliency, 1 - top_fraction)
    return saliency >= threshold
