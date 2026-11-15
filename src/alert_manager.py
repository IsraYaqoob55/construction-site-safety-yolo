"""
alert_manager.py - Temporal filtering, cooldown, CSV logging, and snapshot saving.

Implements per-worker temporal filtering (N detections within M recent frames)
before issuing a violation alert.  Configurable cooldown prevents repeated
alerts for the same worker + violation type.
"""

import csv
import logging
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    """A single confirmed violation alert."""
    timestamp: str          # Video timestamp (HH:MM:SS.mmm)
    frame_number: int
    worker_id: int
    violation_type: str     # e.g. "NO HELMET", "NO VEST"
    confidence: float


class AlertManager:
    """Manages temporal filtering, cooldown, CSV logging, and snapshots."""

    def __init__(
        self,
        output_dir: str = "outputs",
        alert_window: int = 5,       # How many recent frames to look back
        alert_threshold: int = 3,    # How many detections needed in the window
        cooldown_frames: int = 75,   # Frames to wait before re-alerting same worker+violation
        save_snapshots: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.alerts_dir = self.output_dir / "alerts"
        self.csv_path = self.output_dir / "alerts.csv"
        self.alert_window = alert_window
        self.alert_threshold = alert_threshold
        self.cooldown_frames = cooldown_frames
        self.save_snapshots = save_snapshots

        # Per-worker, per-violation: deque of frame numbers where violation was seen
        # Key: (worker_id, violation_type) → deque of frame_numbers
        self._history: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=self.alert_window))

        # Last frame a confirmed alert was issued for (worker_id, violation_type)
        self._last_alert_frame: dict[tuple, int] = {}

        # All confirmed alerts (for summary)
        self.confirmed_alerts: list[Alert] = []

        # Active violations for the current frame (for banner display)
        self.active_violations: list[str] = []
        self.active_violation_count: int = 0

        # Ensure directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_dir.mkdir(parents=True, exist_ok=True)

        # Initialise CSV with header
        self._init_csv()

    def _init_csv(self):
        """Create/overwrite the CSV file with column headers."""
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "frame", "worker_id", "violation_type", "confidence"])
        logger.info("Alert CSV initialised at %s", self.csv_path)

    @staticmethod
    def _frame_to_timestamp(frame_number: int, fps: float) -> str:
        """Convert a frame number to HH:MM:SS.mmm timestamp."""
        if fps <= 0:
            fps = 25.0
        total_seconds = frame_number / fps
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

    def update(self, workers, frame_number: int, fps: float, frame=None):
        """Process workers from a single frame.

        Args:
            workers: List of WorkerStatus from ppe_checker.check_ppe().
            frame_number: Current frame index.
            fps: Video FPS for timestamp calculation.
            frame: Original BGR frame (for snapshots). Can be None.

        Returns:
            List of new Alert objects generated this frame.
        """
        new_alerts = []
        current_violations = []  # For the banner
        violation_worker_ids = set()

        for w in workers:
            if w.track_id is None:
                # Cannot track without an ID; skip temporal filtering
                continue

            for violation in w.violations:
                key = (w.track_id, violation)

                # Record this frame in the detection history
                self._history[key].append(frame_number)

                # Count detections within the recent window
                recent = [f for f in self._history[key]
                          if frame_number - f < self.alert_window]

                if len(recent) >= self.alert_threshold:
                    # Check cooldown
                    last = self._last_alert_frame.get(key, -self.cooldown_frames - 1)
                    if frame_number - last >= self.cooldown_frames:
                        # Confirmed alert!
                        ts = self._frame_to_timestamp(frame_number, fps)
                        conf = max(w.helmet_conf if "HELMET" in violation else 0,
                                   w.vest_conf if "VEST" in violation else 0)
                        alert = Alert(
                            timestamp=ts,
                            frame_number=frame_number,
                            worker_id=w.track_id,
                            violation_type=violation,
                            confidence=round(conf, 3),
                        )
                        new_alerts.append(alert)
                        self.confirmed_alerts.append(alert)
                        self._last_alert_frame[key] = frame_number

                        # Log to CSV
                        self._write_alert_csv(alert)

                        # Save snapshot
                        if self.save_snapshots and frame is not None:
                            self._save_snapshot(alert, frame)

                        logger.warning(
                            "ALERT [%s] Worker #%d: %s (conf=%.2f)",
                            ts, w.track_id, violation, conf
                        )

                # Track active violations for the banner (even before confirmed)
                if len(recent) >= self.alert_threshold:
                    current_violations.append(f"Worker #{w.track_id}: {violation}")
                    violation_worker_ids.add(w.track_id)

        self.active_violations = current_violations
        self.active_violation_count = len(violation_worker_ids)
        return new_alerts

    def _write_alert_csv(self, alert: Alert):
        """Append an alert row to the CSV."""
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    alert.timestamp,
                    alert.frame_number,
                    alert.worker_id,
                    alert.violation_type,
                    alert.confidence,
                ])
        except OSError as e:
            logger.error("Failed to write alert CSV: %s", e)

    def _save_snapshot(self, alert: Alert, frame):
        """Save a JPEG snapshot of the frame when a violation is confirmed."""
        try:
            filename = (
                f"frame{alert.frame_number}_worker{alert.worker_id}_"
                f"{alert.violation_type.replace(' ', '_')}.jpg"
            )
            filepath = self.alerts_dir / filename
            cv2.imwrite(str(filepath), frame)
            logger.info("Snapshot saved: %s", filepath)
        except Exception as e:
            logger.error("Failed to save snapshot: %s", e)

    def get_summary(self) -> dict:
        """Return a summary of all confirmed alerts."""
        return {
            "total_alerts": len(self.confirmed_alerts),
            "unique_workers": len({a.worker_id for a in self.confirmed_alerts}),
            "violations_by_type": self._count_by_type(),
        }

    def _count_by_type(self) -> dict[str, int]:
        counts = defaultdict(int)
        for a in self.confirmed_alerts:
            counts[a.violation_type] += 1
        return dict(counts)

