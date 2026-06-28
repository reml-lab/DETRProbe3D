"""
HuggingFace-based DETR extractor.

Supports any DETR-family model available via HuggingFace Transformers:
  - RT-DETR v2:       PekingU/rtdetr_v2_r18vd, r34vd, r50vd, r101vd
  - RT-DETR v1:       PekingU/rtdetr_r18vd, r50vd, r101vd
  - Deformable DETR:  SenseTime/deformable-detr
  - Original DETR:    facebook/detr-resnet-50, facebook/detr-resnet-101

All supported models expose last_hidden_state (decoder query embeddings)
in their ForObjectDetection output, so no hooks are needed.
"""

from typing import Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from core.extractors.base import DETRExtractor, ExtractionResult

# -----------------------------------------------------------------------
# Registry of known model families and their HF classes
# -----------------------------------------------------------------------
# Each entry: (AutoModelClass_name, AutoProcessorClass_name)
# We import lazily to avoid hard dependency on every model type.

_MODEL_FAMILIES = {
    "rtdetr_v2":       ("RTDetrV2ForObjectDetection",       "RTDetrImageProcessor"),
    "rtdetr":          ("RTDetrForObjectDetection",          "RTDetrImageProcessor"),
    "deformable_detr": ("DeformableDetrForObjectDetection",  "DeformableDetrImageProcessor"),
    "detr":            ("DetrForObjectDetection",            "DetrImageProcessor"),
    "lw_detr":         ("LwDetrForObjectDetection",          "AutoImageProcessor"),
    "conditional_detr":("ConditionalDetrForObjectDetection",  "ConditionalDetrImageProcessor"),
}

# Shorthand aliases: model_id prefix -> family
_PREFIX_TO_FAMILY = {
    "PekingU/rtdetr_v2":    "rtdetr_v2",
    "PekingU/rtdetr_":      "rtdetr",
    "danelcsb/rtdetr_v2":   "rtdetr_v2",
    "SenseTime/deformable": "deformable_detr",
    "facebook/detr":        "detr",
    "AnnaZhang/lwdetr":     "lw_detr",
    "microsoft/conditional":"conditional_detr",
}


def _guess_family(model_id: str) -> str:
    """Guess model family from the HuggingFace model ID."""
    for prefix, family in _PREFIX_TO_FAMILY.items():
        if model_id.startswith(prefix):
            return family
    # Fallback heuristic: check if common keywords appear in model_id
    lower = model_id.lower()
    if "lwdetr" in lower or "lw_detr" in lower or "lw-detr" in lower:
        return "lw_detr"
    if "conditional" in lower and "detr" in lower:
        return "conditional_detr"
    if "deformable" in lower:
        return "deformable_detr"
    if "rtdetr" in lower or "rt-detr" in lower or "rt_detr" in lower:
        return "rtdetr_v2"
    if "detr" in lower:
        return "detr"
    return "detr"


class HFDETRExtractor(DETRExtractor):
    """Unified HuggingFace DETR extractor.

    Usage::

        ext = HFDETRExtractor("PekingU/rtdetr_v2_r50vd", device="cuda:0")
        ext.load_model()

        result = ext.extract(image_bgr)
        cars = result.filter(target_class=2, min_score=0.7)
        print(cars.embeddings.shape)  # [N, 256]

    Supports extracting query embeddings WITHOUT hooks by using the
    underlying RTDetrV2Model which outputs last_hidden_state.
    """

    def __init__(self, model_id: str, device: str = "cuda:0"):
        """
        Args:
            model_id: HuggingFace model identifier
                (e.g. "PekingU/rtdetr_v2_r50vd").
            device: PyTorch device string.
        """
        super().__init__(device)
        self.model_id = model_id
        self._family = _guess_family(model_id)
        self._model = None
        self._processor = None
        self._embedding_dim: Optional[int] = None

    # ---------------------------------------------------------------
    # Properties
    # ---------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return self.model_id.split("/")[-1] if "/" in self.model_id else self.model_id

    @property
    def embedding_dim(self) -> int:
        if self._embedding_dim is not None:
            return self._embedding_dim
        return 256  # default for RT-DETR

    # ---------------------------------------------------------------
    # Model loading
    # ---------------------------------------------------------------

    def load_model(self) -> None:
        """Load model and processor from HuggingFace Hub."""
        import transformers

        family = self._family
        model_cls_name, proc_cls_name = _MODEL_FAMILIES[family]

        model_cls = getattr(transformers, model_cls_name)
        proc_cls = getattr(transformers, proc_cls_name)

        print(f"\n[HFDETRExtractor] Loading {self.model_id}")
        print(f"  Family: {family}")
        print(f"  Model class: {model_cls_name}")
        print(f"  Device: {self.device}")

        self._processor = proc_cls.from_pretrained(self.model_id)
        self._model = model_cls.from_pretrained(self.model_id)
        self._model = self._model.to(self.device).eval()

        # Determine embedding dim from config
        config = self._model.config
        self._embedding_dim = getattr(config, "d_model", 256)

        # Build label -> id mapping for cross-model class lookup
        self._label2id = {}
        if hasattr(config, "label2id") and config.label2id:
            self._label2id = {k.lower(): v for k, v in config.label2id.items()}

        total_params = sum(p.numel() for p in self._model.parameters())
        print(f"  Parameters: {total_params:,}")
        print(f"  Embedding dim: {self._embedding_dim}")
        print(f"  Num queries: {getattr(config, 'num_queries', '?')}")
        print(f"  Num labels: {getattr(config, 'num_labels', '?')}")

    # ---------------------------------------------------------------
    # Class label utilities
    # ---------------------------------------------------------------

    def get_class_id(self, label: str) -> int:
        """Resolve a human-readable class name to its model-specific ID.

        Handles the fact that different DETR models use different class
        numbering (e.g. RT-DETR: car=2, Deformable DETR: car=3).

        Args:
            label: Class name (case-insensitive), e.g. "car", "person".

        Returns:
            Integer class ID for this model.

        Raises:
            KeyError: If the label is not found in the model's label map.
        """
        key = label.lower().strip()
        if key in self._label2id:
            return self._label2id[key]
        raise KeyError(
            f"Label '{label}' not found. Available: "
            f"{sorted(self._label2id.keys())[:20]}..."
        )

    # ---------------------------------------------------------------
    # Extraction
    # ---------------------------------------------------------------

    def _collect_decoder_hidden_states(
        self,
        outputs,
        expected_num_queries: int,
    ) -> Dict[str, np.ndarray]:
        """Collect per-decoder-layer query states when HF exposes them."""
        hidden = getattr(outputs, "decoder_hidden_states", None)
        if hidden is None:
            hidden = getattr(outputs, "hidden_states", None)
        if hidden is None:
            return {}

        states: Dict[str, np.ndarray] = {}
        for i, state in enumerate(hidden):
            if state is None or state.ndim != 3:
                continue
            # Expected shape: [B, Q, D]. Skip encoder or non-query states defensively.
            if (
                state.shape[0] < 1
                or state.shape[1] != expected_num_queries
                or state.shape[-1] != self.embedding_dim
            ):
                continue
            states[f"layer_{i:02d}"] = state[0].detach().cpu().numpy()
        return states

    @torch.no_grad()
    def extract(
        self,
        image_bgr: np.ndarray,
        return_hidden_states: bool = False,
    ) -> ExtractionResult:
        """Run inference and return embeddings + detections.

        All supported ForObjectDetection models output last_hidden_state
        alongside logits/pred_boxes, so a single forward pass suffices.

        Args:
            image_bgr: Input image [H, W, 3] BGR uint8.

        Returns:
            ExtractionResult with all query slots.
        """
        h, w = image_bgr.shape[:2]

        # Convert BGR -> RGB PIL for HF processor
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        # Preprocess
        inputs = self._processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Single forward pass: get embeddings + detections together.
        # output_hidden_states exposes decoder query states for layer-wise probes.
        forward_kwargs = {}
        if return_hidden_states:
            forward_kwargs["output_hidden_states"] = True
            forward_kwargs["return_dict"] = True
        outputs = self._model(**inputs, **forward_kwargs)

        # Query embeddings from decoder last_hidden_state: [B, Q, D]
        query_embeddings = outputs.last_hidden_state[0].cpu().numpy()  # [Q, D]
        hidden_states = None
        if return_hidden_states:
            hidden_states = self._collect_decoder_hidden_states(
                outputs,
                expected_num_queries=query_embeddings.shape[0],
            )
            hidden_states["final"] = query_embeddings

        # Detection logits and boxes
        logits = outputs.logits[0].cpu()   # [Q, num_labels]
        pred_boxes = outputs.pred_boxes[0].cpu().numpy()  # [Q, 4] normalized cxcywh
        

        # Some DETR variants use sigmoid focal-loss logits, while original DETR uses a softmax no-object class.
        # Determine probability computation method: 
        #   RT-DETR:       use_focal_loss=True  -> sigmoid
        #   Deformable:    focal_alpha exists   -> sigmoid (focal loss)
        #   Original DETR: neither              -> softmax, last dim = no-object
        config = self._model.config
        if getattr(config, "use_focal_loss", False):
            # RT-DETR family: explicit focal loss flag
            probs = torch.sigmoid(logits).numpy()
        elif hasattr(config, "focal_alpha"):
            # Deformable DETR: uses sigmoid focal loss
            probs = torch.sigmoid(logits).numpy()
        else:
            # Original DETR: softmax with no-object class at last position
            # logits shape [Q, num_classes+1], last col = no-object
            all_probs = torch.softmax(logits, dim=-1).numpy()
            probs = all_probs[:, :-1]  # drop no-object class

        scores = probs.max(axis=-1)   # [Q]
        classes = probs.argmax(axis=-1)  # [Q]

        # Convert normalized [cx, cy, bw, bh] -> pixel [x1, y1, x2, y2]
        cx = pred_boxes[:, 0] * w
        cy = pred_boxes[:, 1] * h
        bw = pred_boxes[:, 2] * w
        bh = pred_boxes[:, 3] * h

        x1 = np.clip(cx - bw / 2, 0, w).astype(int)
        y1 = np.clip(cy - bh / 2, 0, h).astype(int)
        x2 = np.clip(cx + bw / 2, 0, w).astype(int)
        y2 = np.clip(cy + bh / 2, 0, h).astype(int)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=-1)

        centers_x = np.clip(((x1 + x2) / 2).astype(int), 0, w - 1)
        centers_y = np.clip(((y1 + y2) / 2).astype(int), 0, h - 1)
        centers = np.stack([centers_x, centers_y], axis=-1)

        return ExtractionResult(
            embeddings=query_embeddings,
            boxes_xyxy=boxes_xyxy,
            norm_boxes=pred_boxes,
            centers=centers,
            scores=scores,
            classes=classes,
            probs=probs,
            hidden_states=hidden_states,
            img_h=h,
            img_w=w,
        )
