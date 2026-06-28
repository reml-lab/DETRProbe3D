"""
Depth Anything V2 Metric model wrapper.

Wraps HuggingFace's Depth Anything V2 Metric-Outdoor model for extracting
absolute depth (in meters) at arbitrary pixel coordinates.

The metric-outdoor variant outputs metric depth directly, so no affine
alignment against ground truth is needed.

Available models (HuggingFace Transformers compatible, note the -hf suffix):
  - depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf
  - depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf
  - depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf
"""

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class DepthAnythingPredictor:
    """Predict metric depth from RGB images using Depth Anything V2.

    Usage::

        predictor = DepthAnythingPredictor(device="cuda:0")
        predictor.load_model()

        depth_map = predictor.predict(image_bgr)  # [H, W] in meters
        depth_at_points = predictor.predict_at_centers(image_bgr, centers)
    """

    DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"

    def __init__(
        self,
        model_name: str = None,
        device: str = "cuda:0",
    ):
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = torch.device(device)
        self._processor = None
        self._model = None
        self._manual_input_hw: Optional[Tuple[int, int]] = None

    def load_model(self) -> None:
        """Load model and processor from HuggingFace Hub."""
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        print(f"\n[DepthAnything] Loading {self.model_name}")
        print(f"  Device: {self.device}")

        processor_ok = True
        try:
            self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        except Exception:
            # Newer checkpoints may require custom processor code.
            try:
                self._processor = AutoImageProcessor.from_pretrained(
                    self.model_name, trust_remote_code=True,
                )
            except Exception as e:
                # Some checkpoints (e.g., custom depth releases) may not provide
                # a HuggingFace image processor config. We can still run inference
                # by feeding manually normalized pixel_values.
                processor_ok = False
                self._processor = None
                print("  [WARN] AutoImageProcessor load failed; enabling manual preprocess fallback.")
                print(f"         Reason: {type(e).__name__}: {e}")

        try:
            self._model = AutoModelForDepthEstimation.from_pretrained(self.model_name)
        except Exception:
            # Fallback for custom architectures (e.g., newly released checkpoints).
            self._model = AutoModelForDepthEstimation.from_pretrained(
                self.model_name, trust_remote_code=True,
            )
        self._model = self._model.to(self.device).eval()

        # Derive a stable input size for manual preprocessing (if needed).
        if not processor_ok:
            self._manual_input_hw = self._infer_manual_input_hw(default_hw=(518, 518))
            print(f"  Manual preprocess input (H,W): {self._manual_input_hw}")

        total_params = sum(p.numel() for p in self._model.parameters())
        print(f"  Parameters: {total_params:,}")

    def _infer_manual_input_hw(self, default_hw: Tuple[int, int]) -> Tuple[int, int]:
        """Infer a reasonable fixed input size from model config."""
        cfg = getattr(self._model, "config", None)
        if cfg is None:
            return default_hw

        def _as_int(v):
            try:
                return int(v)
            except Exception:
                return None

        candidate = None
        for key in ("image_size", "img_size", "input_size", "resolution"):
            if hasattr(cfg, key):
                candidate = getattr(cfg, key)
                if candidate is not None:
                    break

        if candidate is None:
            # Try nested vision config.
            vc = getattr(cfg, "vision_config", None)
            if vc is not None:
                for key in ("image_size", "img_size", "input_size", "resolution"):
                    if hasattr(vc, key):
                        candidate = getattr(vc, key)
                        if candidate is not None:
                            break

        if isinstance(candidate, dict):
            h = _as_int(candidate.get("height"))
            w = _as_int(candidate.get("width"))
            if h and w and h > 0 and w > 0:
                return (h, w)

        if isinstance(candidate, (list, tuple)) and len(candidate) >= 2:
            h = _as_int(candidate[0])
            w = _as_int(candidate[1])
            if h and w and h > 0 and w > 0:
                return (h, w)

        c = _as_int(candidate)
        if c and c > 0:
            return (c, c)

        return default_hw

    def _manual_preprocess(self, image_bgr: np.ndarray) -> dict:
        """Manual fallback preprocessing for checkpoints without HF processor."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)  # [1,3,H,W]

        in_h, in_w = self._manual_input_hw or (518, 518)
        x = F.interpolate(x, size=(in_h, in_w), mode="bilinear", align_corners=False)

        # ImageNet-style normalization (works well for most depth backbones).
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
        return {"pixel_values": x.to(self.device)}

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run inference on a single image.

        Args:
            image_bgr: Input image [H, W, 3] BGR uint8.

        Returns:
            Depth map [H, W] float32, in meters (at original resolution).
        """
        orig_h, orig_w = image_bgr.shape[:2]

        if self._processor is not None:
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            inputs = self._processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        else:
            inputs = self._manual_preprocess(image_bgr)

        outputs = self._model(**inputs)
        depth = getattr(outputs, "predicted_depth", None)
        if depth is None and isinstance(outputs, dict):
            depth = outputs.get("predicted_depth", None)
        if depth is None:
            depth = getattr(outputs, "depth", None)
        if depth is None and isinstance(outputs, dict):
            depth = outputs.get("depth", None)
        if depth is None:
            raise RuntimeError(
                "Depth model output does not contain 'predicted_depth' or 'depth'. "
                f"Model: {self.model_name}",
            )

        # Ensure 4D for interpolation
        while depth.dim() < 4:
            depth = depth.unsqueeze(0)

        depth = F.interpolate(
            depth, size=(orig_h, orig_w), mode="bilinear", align_corners=False,
        )
        return depth.squeeze().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_at_centers(
        self,
        image_bgr: np.ndarray,
        centers: np.ndarray,
    ) -> np.ndarray:
        """Predict depth at specific pixel coordinates.

        Args:
            image_bgr: Input image [H, W, 3] BGR uint8.
            centers: Pixel coordinates [N, 2] as (cx, cy) int.

        Returns:
            Depth values [N] float32 in meters.
        """
        depth_map = self.predict(image_bgr)
        depths = np.array([
            depth_map[int(cy), int(cx)]
            for cx, cy in centers
        ], dtype=np.float32)
        return depths
