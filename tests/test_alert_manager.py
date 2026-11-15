"""
tests/test_alert_manager.py - Unit tests for AlertManager temporal filtering & cooldown.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.alert_manager import AlertManager
from src.ppe_checker import WorkerStatus, PPEStatus


def _make_worker(track_id, violations, helmet=PPEStatus.ABSENT, vest=PPEStatus.PRESENT,
                 helmet_conf=0.8, vest_conf=0.8):
    w = WorkerStatus(
        person_bbox=(100, 100, 200, 400),
        track_id=track_id,
        person_conf=0.9,
        helmet=helmet,
        vest=vest,
        helmet_conf=helmet_conf,
        vest_conf=vest_conf,
        violations=violations,
        label=" + ".join(violations) if violations else "COMPLIANT",
        color=(0, 0, 255) if violations else (0, 200, 0),
    )
    return w


def test_temporal_filtering():
    """Alert is only raised after threshold detections within the window."""
    with tempfile.TemporaryDirectory() as tmpdir:
        am = AlertManager(
            output_dir=tmpdir,
            alert_window=5,
            alert_threshold=3,
            cooldown_frames=100,
            save_snapshots=False,
        )

        worker = _make_worker(track_id=1, violations=["NO HELMET"])

        # Frame 0, 1: only 1-2 detections → no alert yet
        alerts = am.update([worker], frame_number=0, fps=25.0)
        assert len(alerts) == 0, "Should not alert after 1 detection"

        alerts = am.update([worker], frame_number=1, fps=25.0)
        assert len(alerts) == 0, "Should not alert after 2 detections"

        # Frame 2: 3rd detection within 5-frame window → confirmed alert
        alerts = am.update([worker], frame_number=2, fps=25.0)
        assert len(alerts) == 1, "Should alert after 3 detections in window"
        assert alerts[0].violation_type == "NO HELMET"
        assert alerts[0].worker_id == 1

        print("PASS: test_temporal_filtering")


def test_cooldown():
    """After an alert, no repeat alert during cooldown period."""
    with tempfile.TemporaryDirectory() as tmpdir:
        am = AlertManager(
            output_dir=tmpdir,
            alert_window=5,
            alert_threshold=3,
            cooldown_frames=10,
            save_snapshots=False,
        )

        worker = _make_worker(track_id=2, violations=["NO VEST"],
                              helmet=PPEStatus.PRESENT, vest=PPEStatus.ABSENT,
                              vest_conf=0.75)

        # Trigger initial alert (frames 0, 1, 2)
        am.update([worker], frame_number=0, fps=25.0)
        am.update([worker], frame_number=1, fps=25.0)
        alerts = am.update([worker], frame_number=2, fps=25.0)
        assert len(alerts) == 1, "Initial alert should fire"

        # Frames 3-9: still in cooldown, no new alerts
        for f in range(3, 10):
            alerts = am.update([worker], frame_number=f, fps=25.0)
            assert len(alerts) == 0, f"Should be in cooldown at frame {f}"

        # Frame 12: cooldown expired (10 frames after frame 2), should alert again
        am.update([worker], frame_number=10, fps=25.0)
        am.update([worker], frame_number=11, fps=25.0)
        alerts = am.update([worker], frame_number=12, fps=25.0)
        assert len(alerts) == 1, "Should alert again after cooldown expires"

        print("PASS: test_cooldown")


def test_no_track_id():
    """Workers without a track ID are skipped in temporal filtering."""
    with tempfile.TemporaryDirectory() as tmpdir:
        am = AlertManager(
            output_dir=tmpdir,
            alert_window=5,
            alert_threshold=1,
            cooldown_frames=0,
            save_snapshots=False,
        )

        worker = _make_worker(track_id=None, violations=["NO HELMET"])
        alerts = am.update([worker], frame_number=0, fps=25.0)
        assert len(alerts) == 0, "Should not alert for workers without track ID"

        print("PASS: test_no_track_id")


def test_csv_columns():
    """Verify the CSV has the correct column headers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        am = AlertManager(output_dir=tmpdir, save_snapshots=False)
        csv_path = Path(tmpdir) / "alerts.csv"
        assert csv_path.exists()

        with open(csv_path, "r") as f:
            header = f.readline().strip()

        expected = "timestamp,frame,worker_id,violation_type,confidence"
        assert header == expected, f"Expected '{expected}', got '{header}'"

        print("PASS: test_csv_columns")


def test_summary():
    """Summary correctly counts alerts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        am = AlertManager(
            output_dir=tmpdir,
            alert_window=5,
            alert_threshold=1,
            cooldown_frames=0,
            save_snapshots=False,
        )

        w1 = _make_worker(track_id=10, violations=["NO HELMET"])
        w2 = _make_worker(track_id=11, violations=["NO VEST"],
                          helmet=PPEStatus.PRESENT, vest=PPEStatus.ABSENT, vest_conf=0.7)

        am.update([w1, w2], frame_number=0, fps=25.0)
        summary = am.get_summary()
        assert summary["total_alerts"] == 2
        assert summary["unique_workers"] == 2
        assert summary["violations_by_type"]["NO HELMET"] == 1
        assert summary["violations_by_type"]["NO VEST"] == 1

        print("PASS: test_summary")


if __name__ == "__main__":
    test_temporal_filtering()
    test_cooldown()
    test_no_track_id()
    test_csv_columns()
    test_summary()
    print("\nAll AlertManager tests passed!")

