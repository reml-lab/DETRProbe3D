"""
ZoeDepth baseline wrapper.

Wraps HuggingFace ZoeDepth checkpoints and returns full-resolution depth maps.
ZoeDepth can output metric depth depending on the checkpoint (e.g., NYU/KITTI).

Supported examples:
  - Intel/zoedepth-nyu
  - Intel/zoedepth-kitti
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ZoeDepthPredictor:
    """Predict depth maps from RGB images using ZoeDepth models."""

    DEFAULT_MODEL = "Intel/zoedepth-kitti"

    def __init__(
        self,
        model_name: str = None,
        device: str = "cuda:0",
    ):
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = torch.device(device)
        self._processor = None
        self._model = None

    def load_model(self) -> None:
        """Load ZoeDepth model and processor from HuggingFace."""
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        print(f"\n[ZoeDepth] Loading {self.model_name}")
        print(f"  Device: {self.device}")

        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_name)
        self._model = self._model.to(self.device).eval()

        total_params = sum(p.numel() for p in self._model.parameters())
        print(f"  Parameters: {total_params:,}")

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run inference on one image and return a full-resolution depth map."""
        orig_h, orig_w = image_bgr.shape[:2]

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self._model(**inputs)
        depth = outputs.predicted_depth

        while depth.dim() < 4:
            depth = depth.unsqueeze(0)

        depth = F.interpolate(
            depth, size=(orig_h, orig_w), mode="bilinear", align_corners=False,
        )
        return depth.squeeze().cpu().numpy().astype(np.float32)

