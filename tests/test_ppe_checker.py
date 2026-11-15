"""
tests/test_ppe_checker.py - Unit tests for PPE association logic.
"""

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ppe_checker import check_ppe, PPEStatus, _intersection_over_smaller, _iou


def _make_person(bbox, track_id=1, conf=0.9):
    return {"bbox": bbox, "track_id": track_id, "conf": conf, "cls": 0, "class_name": "person"}


def _make_det(bbox, conf=0.8, cls=1, class_name="hardhat"):
    return {"bbox": bbox, "conf": conf, "cls": cls, "class_name": class_name, "track_id": None}


def test_no_detections():
    """When there are no persons, check_ppe should return an empty list."""
    detections = {
        "persons": [],
        "helmet_present": [],
        "helmet_absent": [],
        "vest_present": [],
        "vest_absent": [],
    }
    result = check_ppe(detections)
    assert result == [], f"Expected empty list, got {result}"
    print("PASS: test_no_detections")


def test_compliant_worker():
    """Worker with helmet and vest detected → COMPLIANT."""
    person = _make_person((100, 100, 200, 400), track_id=1)
    # Helmet near the head (upper 35%: y=100..205)
    helmet = _make_det((110, 105, 190, 165), conf=0.85, cls=1, class_name="hardhat")
    # Vest near the torso (middle region: y=145..325)
    vest = _make_det((105, 180, 195, 310), conf=0.80, cls=3, class_name="safety vest")

    detections = {
        "persons": [person],
        "helmet_present": [helmet],
        "helmet_absent": [],
        "vest_present": [vest],
        "vest_absent": [],
    }
    result = check_ppe(detections)
    assert len(result) == 1
    assert result[0].helmet == PPEStatus.PRESENT
    assert result[0].vest == PPEStatus.PRESENT
    assert result[0].label == "COMPLIANT"
    assert result[0].color == (0, 200, 0)  # Green
    print("PASS: test_compliant_worker")


def test_missing_helmet():
    """Worker with no-hardhat detection → NO HELMET violation."""
    person = _make_person((100, 100, 200, 400), track_id=2)
    no_helmet = _make_det((110, 105, 190, 165), conf=0.7, cls=2, class_name="no-hardhat")
    vest = _make_det((105, 180, 195, 310), conf=0.80, cls=3, class_name="safety vest")

    detections = {
        "persons": [person],
        "helmet_present": [],
        "helmet_absent": [no_helmet],
        "vest_present": [vest],
        "vest_absent": [],
    }
    result = check_ppe(detections)
    assert len(result) == 1
    assert result[0].helmet == PPEStatus.ABSENT
    assert result[0].vest == PPEStatus.PRESENT
    assert "NO HELMET" in result[0].violations
    assert result[0].color == (0, 0, 255)  # Red
    print("PASS: test_missing_helmet")


def test_missing_vest():
    """Worker with no-safety vest → NO VEST violation."""
    person = _make_person((100, 100, 200, 400), track_id=3)
    helmet = _make_det((110, 105, 190, 165), conf=0.85, cls=1, class_name="hardhat")
    no_vest = _make_det((105, 180, 195, 310), conf=0.75, cls=4, class_name="no-safety vest")

    detections = {
        "persons": [person],
        "helmet_present": [helmet],
        "helmet_absent": [],
        "vest_present": [],
        "vest_absent": [no_vest],
    }
    result = check_ppe(detections)
    assert len(result) == 1
    assert result[0].vest == PPEStatus.ABSENT
    assert "NO VEST" in result[0].violations
    print("PASS: test_missing_vest")


def test_both_missing():
    """Worker with both no-hardhat and no-safety vest → NO HELMET + NO VEST."""
    person = _make_person((100, 100, 200, 400), track_id=4)
    no_helmet = _make_det((110, 105, 190, 165), conf=0.7, cls=2, class_name="no-hardhat")
    no_vest = _make_det((105, 180, 195, 310), conf=0.65, cls=4, class_name="no-safety vest")

    detections = {
        "persons": [person],
        "helmet_present": [],
        "helmet_absent": [no_helmet],
        "vest_present": [],
        "vest_absent": [no_vest],
    }
    result = check_ppe(detections)
    assert len(result) == 1
    assert result[0].label == "NO HELMET + NO VEST"
    assert len(result[0].violations) == 2
    print("PASS: test_both_missing")


def test_unknown_status():
    """Worker with no helmet/vest detections → UNKNOWN (no false alarm)."""
    person = _make_person((100, 100, 200, 400), track_id=5)

    detections = {
        "persons": [person],
        "helmet_present": [],
        "helmet_absent": [],
        "vest_present": [],
        "vest_absent": [],
    }
    result = check_ppe(detections)
    assert len(result) == 1
    assert result[0].helmet == PPEStatus.UNKNOWN
    assert result[0].vest == PPEStatus.UNKNOWN
    assert result[0].label == "UNKNOWN"
    assert result[0].violations == []
    print("PASS: test_unknown_status")


def test_overlapping_workers():
    """Two overlapping workers, each gets the correct PPE matched."""
    person1 = _make_person((100, 100, 200, 400), track_id=10)
    person2 = _make_person((250, 100, 350, 400), track_id=11)

    # Helmet for person1 (head region of p1: x=100-200, y=100-205)
    helmet1 = _make_det((110, 105, 190, 170), conf=0.9, cls=1, class_name="hardhat")
    # No-hardhat for person2 (head region of p2: x=250-350, y=100-205)
    no_helmet2 = _make_det((260, 105, 340, 170), conf=0.8, cls=2, class_name="no-hardhat")

    # Vest for both
    vest1 = _make_det((105, 180, 195, 310), conf=0.85, cls=3, class_name="safety vest")
    vest2 = _make_det((255, 180, 345, 310), conf=0.82, cls=3, class_name="safety vest")

    detections = {
        "persons": [person1, person2],
        "helmet_present": [helmet1],
        "helmet_absent": [no_helmet2],
        "vest_present": [vest1, vest2],
        "vest_absent": [],
    }
    result = check_ppe(detections)
    assert len(result) == 2

    # Person1 should be COMPLIANT
    assert result[0].helmet == PPEStatus.PRESENT
    assert result[0].vest == PPEStatus.PRESENT
    assert result[0].label == "COMPLIANT"

    # Person2 should have NO HELMET
    assert result[1].helmet == PPEStatus.ABSENT
    assert result[1].vest == PPEStatus.PRESENT
    assert "NO HELMET" in result[1].violations
    print("PASS: test_overlapping_workers")


def test_intersection_over_smaller():
    """Basic test for the overlap metric."""
    # Fully overlapping (smaller inside larger)
    score = _intersection_over_smaller((50, 50, 100, 100), (0, 0, 200, 200))
    assert score > 0.99, f"Expected ~1.0, got {score}"

    # No overlap
    score = _intersection_over_smaller((0, 0, 50, 50), (100, 100, 200, 200))
    assert score == 0.0

    # Partial overlap
    score = _intersection_over_smaller((0, 0, 100, 100), (50, 50, 150, 150))
    assert 0.0 < score < 1.0
    print("PASS: test_intersection_over_smaller")


if __name__ == "__main__":
    test_no_detections()
    test_compliant_worker()
    test_missing_helmet()
    test_missing_vest()
    test_both_missing()
    test_unknown_status()
    test_overlapping_workers()
    test_intersection_over_smaller()
    print("\nAll PPE checker tests passed!")

