"""
detector.py - YOLO-based PPE detection module.

Loads the PPE-trained YOLO model and provides detection and tracking methods.
Class names are read from the model at runtime, never hard-coded by index.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class PPEDetector:
    """Wrapper around an Ultralytics YOLO model for PPE detection & tracking."""

    # Semantic groups - looked up by name, not index
    PERSON_CLASSES = {"person"}
    HELMET_PRESENT = {"hardhat"}
    HELMET_ABSENT = {"no-hardhat"}
    VEST_PRESENT = {"safety vest"}
    VEST_ABSENT = {"no-safety vest"}

    def __init__(
        self,
        model_path: str = "models/buildvision-hazards-v0.3.pt",
        confidence: float = 0.35,
        imgsz: int = 640,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_path: Path to the YOLO .pt weights file.
            confidence: Minimum detection confidence threshold.
            imgsz: Input image size for inference.
            device: Force a device ('cpu', 'cuda', 'cuda:0', etc.).
                    If None, auto-selects CUDA when available.
        """
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model weights not found at {model_file.resolve()}")

        self.model = YOLO(str(model_file))
        self.confidence = confidence
        self.imgsz = imgsz

        # Auto-select device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        logger.info("PPEDetector initialised – device=%s, conf=%.2f, imgsz=%d",
                     self.device, self.confidence, self.imgsz)

        # Build name→index and index→name maps from the model
        self.class_names: dict[int, str] = self.model.names  # {0: 'person', …}
        self.name_to_id: dict[str, int] = {v: k for k, v in self.class_names.items()}
        logger.info("Model classes: %s", self.class_names)

        # Pre-resolve class indices for fast lookup
        self._person_ids = {self.name_to_id[n] for n in self.PERSON_CLASSES if n in self.name_to_id}
        self._helmet_present_ids = {self.name_to_id[n] for n in self.HELMET_PRESENT if n in self.name_to_id}
        self._helmet_absent_ids = {self.name_to_id[n] for n in self.HELMET_ABSENT if n in self.name_to_id}
        self._vest_present_ids = {self.name_to_id[n] for n in self.VEST_PRESENT if n in self.name_to_id}
        self._vest_absent_ids = {self.name_to_id[n] for n in self.VEST_ABSENT if n in self.name_to_id}

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def detect(self, frame):
        """Run detection (no tracking) on a single frame.

        Returns:
            Ultralytics Results object (list of length 1).
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return results[0] if results else None

    def track(self, frame, persist: bool = True):
        """Run detection + ByteTrack tracking on a single frame.

        Args:
            frame: BGR numpy image.
            persist: Keep tracker state across calls.

        Returns:
            Ultralytics Results object with tracking IDs.
        """
        results = self.model.track(
            source=frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        return results[0] if results else None

    # ------------------------------------------------------------------ #
    # Parsing helpers
    # ------------------------------------------------------------------ #
    def parse_detections(self, result):
        """Parse a Results object into categorised detection lists.

        Returns:
            dict with keys 'persons', 'helmet_present', 'helmet_absent',
            'vest_present', 'vest_absent', each containing a list of dicts:
            {
                'bbox': (x1, y1, x2, y2),
                'conf': float,
                'cls': int,
                'class_name': str,
                'track_id': int or None,
            }
        """
        parsed = {
            "persons": [],
            "helmet_present": [],
            "helmet_absent": [],
            "vest_present": [],
            "vest_absent": [],
        }

        if result is None or result.boxes is None or len(result.boxes) == 0:
            return parsed

        boxes = result.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            track_id = None
            if boxes.id is not None:
                track_id = int(boxes.id[i].item())

            det = {
                "bbox": (x1, y1, x2, y2),
                "conf": conf,
                "cls": cls_id,
                "class_name": self.class_names.get(cls_id, "unknown"),
                "track_id": track_id,
            }

            if cls_id in self._person_ids:
                parsed["persons"].append(det)
            elif cls_id in self._helmet_present_ids:
                parsed["helmet_present"].append(det)
            elif cls_id in self._helmet_absent_ids:
                parsed["helmet_absent"].append(det)
            elif cls_id in self._vest_present_ids:
                parsed["vest_present"].append(det)
            elif cls_id in self._vest_absent_ids:
                parsed["vest_absent"].append(det)

        return parsed

