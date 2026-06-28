"""
Abstract base class for DETR-family feature extractors.

All DETR variants share a common extraction interface:
  - Load a pretrained model
  - Run inference on an image
  - Return detected objects with query embeddings, bboxes, scores, classes

To add a new DETR variant, subclass DETRExtractor and implement the abstract methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


@dataclass
class ExtractionResult:
    """Standardized output from any DETR extractor.

    Attributes:
        embeddings: Query embeddings for detected objects, shape [N, D].
        boxes_xyxy: Bounding boxes in [x1, y1, x2, y2] pixel coords, shape [N, 4].
        norm_boxes: Normalized boxes [cx, cy, w, h] in [0,1], shape [N, 4].
        centers: Bounding box center points [cx, cy] in pixels, shape [N, 2].
        scores: Detection confidence scores, shape [N].
        classes: Predicted class IDs, shape [N].
        img_h: Original image height.
        img_w: Original image width.
    """

    embeddings: np.ndarray  # [N, D]
    boxes_xyxy: np.ndarray  # [N, 4]
    norm_boxes: np.ndarray  # [N, 4] normalized cxcywh
    centers: np.ndarray     # [N, 2]
    scores: np.ndarray      # [N]
    classes: np.ndarray     # [N]
    probs: Optional[np.ndarray] = None  # [N, C]
    hidden_states: Optional[Dict[str, np.ndarray]] = None  # name -> [N, D]
    img_h: int = 0
    img_w: int = 0

    def filter(
        self,
        target_class: Optional[int] = None,
        min_score: float = 0.0,
    ) -> "ExtractionResult":
        """Return a new ExtractionResult filtered by class and/or score.

        Args:
            target_class: Keep only detections of this class ID. None keeps all.
            min_score: Keep only detections with score > min_score.

        Returns:
            Filtered ExtractionResult (may have length 0).
        """
        mask = self.scores > min_score
        if target_class is not None:
            mask = mask & (self.classes == target_class)

        return ExtractionResult(
            embeddings=self.embeddings[mask],
            boxes_xyxy=self.boxes_xyxy[mask],
            norm_boxes=self.norm_boxes[mask],
            centers=self.centers[mask],
            scores=self.scores[mask],
            classes=self.classes[mask],
            probs=self.probs[mask] if self.probs is not None else None,
            hidden_states=(
                {k: v[mask] for k, v in self.hidden_states.items()}
                if self.hidden_states is not None
                else None
            ),
            img_h=self.img_h,
            img_w=self.img_w,
        )

    def __len__(self) -> int:
        return len(self.scores)


class DETRExtractor(ABC):
    """Abstract base class for DETR-family extractors.

    Subclasses must implement:
        - model_name (property)
        - embedding_dim (property)
        - load_model()
        - extract()
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = torch.device(device)

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier (e.g. 'rtdetr_v2_r50vd')."""
        ...

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the query embeddings (e.g. 256)."""
        ...

    @abstractmethod
    def load_model(self) -> None:
        """Load pretrained weights. After this call the model is ready for inference."""
        ...

    @abstractmethod
    @torch.no_grad()
    def extract(self, image_bgr: np.ndarray) -> ExtractionResult:
        """Run inference on a single BGR image and return standardized results.

        Args:
            image_bgr: Input image [H, W, 3] BGR uint8 (OpenCV convention).

        Returns:
            ExtractionResult with all query slots (unfiltered).
        """
        ...

    def cleanup(self) -> None:
        """Release resources (hooks, buffers). Override if needed."""
        pass
