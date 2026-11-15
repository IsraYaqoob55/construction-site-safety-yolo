"""
ppe_checker.py - Worker-to-PPE association using spatial overlap.

Associates helmet / vest detections with the correct worker bounding box
using spatial checks appropriate for head (upper region) and torso (middle region).
Never assumes a missing detection equals a missing item.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class PPEStatus(Enum):
    """Status of a single PPE item for a worker."""
    PRESENT = "present"       # Explicit positive detection
    ABSENT = "absent"         # Explicit negative detection (no-hardhat / no-safety vest)
    UNKNOWN = "unknown"       # No conclusive detection either way


@dataclass
class WorkerStatus:
    """Aggregated PPE status for a single worker in one frame."""
    person_bbox: tuple  # (x1, y1, x2, y2)
    track_id: Optional[int] = None
    person_conf: float = 0.0
    helmet: PPEStatus = PPEStatus.UNKNOWN
    vest: PPEStatus = PPEStatus.UNKNOWN
    helmet_conf: float = 0.0
    vest_conf: float = 0.0
    violations: list = field(default_factory=list)  # e.g. ["NO HELMET", "NO VEST"]
    label: str = "UNKNOWN"
    color: tuple = (128, 128, 128)  # grey for unknown


def _iou(box_a, box_b) -> float:
    """Compute Intersection-over-Union between two (x1,y1,x2,y2) boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _intersection_over_smaller(box_a, box_b) -> float:
    """Intersection area divided by the smaller box's area.

    Better than IoU for associating a small PPE box with a larger person box.
    """
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    smaller = min(area_a, area_b) + 1e-6
    return inter / smaller


def _head_region(person_bbox):
    """Upper 35% of the person bounding box (head + shoulders)."""
    x1, y1, x2, y2 = person_bbox
    h = y2 - y1
    return (x1, y1, x2, y1 + 0.35 * h)


def _torso_region(person_bbox):
    """Middle 60% of the person bounding box (torso area, 20%-80%)."""
    x1, y1, x2, y2 = person_bbox
    h = y2 - y1
    return (x1, y1 + 0.15 * h, x2, y1 + 0.75 * h)


def _best_person_for_ppe(ppe_bbox, persons, region_fn, min_overlap: float = 0.15):
    """Find the person whose region best overlaps the PPE detection.

    Args:
        ppe_bbox: The PPE detection bounding box.
        persons: List of person detection dicts.
        region_fn: Function that extracts the relevant sub-region of a person box.
        min_overlap: Minimum intersection-over-smaller to count as a match.

    Returns:
        Index of best matching person, or None.
    """
    best_idx = None
    best_score = min_overlap
    for idx, person in enumerate(persons):
        region = region_fn(person["bbox"])
        score = _intersection_over_smaller(ppe_bbox, region)
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def check_ppe(detections: dict) -> list[WorkerStatus]:
    """Associate PPE detections with workers and determine compliance.

    Args:
        detections: Output of PPEDetector.parse_detections().

    Returns:
        List of WorkerStatus objects, one per detected person.
    """
    persons = detections["persons"]
    if not persons:
        return []

    # Initialise a WorkerStatus for each person
    workers = []
    for p in persons:
        workers.append(WorkerStatus(
            person_bbox=p["bbox"],
            track_id=p["track_id"],
            person_conf=p["conf"],
        ))

    # --- Associate helmet detections (positive) with head region ---
    for det in detections["helmet_present"]:
        idx = _best_person_for_ppe(det["bbox"], persons, _head_region)
        if idx is not None:
            # Keep highest-confidence match
            if det["conf"] > workers[idx].helmet_conf or workers[idx].helmet == PPEStatus.UNKNOWN:
                workers[idx].helmet = PPEStatus.PRESENT
                workers[idx].helmet_conf = det["conf"]

    # --- Associate missing-helmet detections with head region ---
    for det in detections["helmet_absent"]:
        idx = _best_person_for_ppe(det["bbox"], persons, _head_region)
        if idx is not None:
            # Explicit absence overrides UNKNOWN but not PRESENT
            if workers[idx].helmet == PPEStatus.UNKNOWN:
                workers[idx].helmet = PPEStatus.ABSENT
                workers[idx].helmet_conf = det["conf"]
            elif workers[idx].helmet == PPEStatus.ABSENT and det["conf"] > workers[idx].helmet_conf:
                workers[idx].helmet_conf = det["conf"]

    # --- Associate vest detections (positive) with torso region ---
    for det in detections["vest_present"]:
        idx = _best_person_for_ppe(det["bbox"], persons, _torso_region)
        if idx is not None:
            if det["conf"] > workers[idx].vest_conf or workers[idx].vest == PPEStatus.UNKNOWN:
                workers[idx].vest = PPEStatus.PRESENT
                workers[idx].vest_conf = det["conf"]

    # --- Associate missing-vest detections with torso region ---
    for det in detections["vest_absent"]:
        idx = _best_person_for_ppe(det["bbox"], persons, _torso_region)
        if idx is not None:
            if workers[idx].vest == PPEStatus.UNKNOWN:
                workers[idx].vest = PPEStatus.ABSENT
                workers[idx].vest_conf = det["conf"]
            elif workers[idx].vest == PPEStatus.ABSENT and det["conf"] > workers[idx].vest_conf:
                workers[idx].vest_conf = det["conf"]

    # --- Determine labels, colours, and violations ---
    for w in workers:
        violations = []
        if w.helmet == PPEStatus.ABSENT:
            violations.append("NO HELMET")
        if w.vest == PPEStatus.ABSENT:
            violations.append("NO VEST")
        w.violations = violations

        if violations:
            w.label = " + ".join(violations)
            w.color = (0, 0, 255)  # Red (BGR)
        elif w.helmet == PPEStatus.PRESENT and w.vest == PPEStatus.PRESENT:
            w.label = "COMPLIANT"
            w.color = (0, 200, 0)  # Green (BGR)
        elif w.helmet == PPEStatus.PRESENT or w.vest == PPEStatus.PRESENT:
            # Partially detected – one item confirmed, other unknown
            known_parts = []
            if w.helmet == PPEStatus.PRESENT:
                known_parts.append("HELMET OK")
            if w.vest == PPEStatus.PRESENT:
                known_parts.append("VEST OK")
            w.label = " | ".join(known_parts)
            w.color = (0, 180, 180)  # Yellow-ish (BGR)
        else:
            w.label = "UNKNOWN"
            w.color = (128, 128, 128)  # Grey

    return workers

