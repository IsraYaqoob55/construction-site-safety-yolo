"""
video_processor.py - Reads video, orchestrates detection/tracking/checking,
draws annotations, writes annotated output, and optionally shows live preview.
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from src.detector import PPEDetector
from src.ppe_checker import check_ppe, WorkerStatus
from src.alert_manager import AlertManager

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Processes a video file (or webcam) through the PPE detection pipeline."""

    def __init__(
        self,
        source: str,
        model_path: str = "models/buildvision-hazards-v0.3.pt",
        confidence: float = 0.35,
        imgsz: int = 640,
        device: str = None,
        output_dir: str = "outputs",
        save: bool = True,
        preview: bool = False,
        alert_window: int = 5,
        alert_threshold: int = 3,
        cooldown_frames: int = 75,
        save_snapshots: bool = True,
    ):
        self.source = source
        self.save = save
        self.preview = preview
        self.output_dir = Path(output_dir)

        # Initialise the detector
        self.detector = PPEDetector(
            model_path=model_path,
            confidence=confidence,
            imgsz=imgsz,
            device=device,
        )

        # Initialise the alert manager
        self.alert_manager = AlertManager(
            output_dir=output_dir,
            alert_window=alert_window,
            alert_threshold=alert_threshold,
            cooldown_frames=cooldown_frames,
            save_snapshots=save_snapshots,
        )

        # Stats
        self.total_frames = 0
        self.processed_frames = 0

    def run(self):
        """Main processing loop."""
        # Open video source
        is_webcam = self.source == "0" or self.source == "webcam"
        cap_source = 0 if is_webcam else self.source

        if not is_webcam and not Path(self.source).exists():
            raise FileNotFoundError(f"Video file not found: {self.source}")

        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
        self.total_frames = total

        logger.info("Video: %dx%d @ %.1f FPS, %d total frames", width, height, fps, total)

        # Set up video writer
        writer = None
        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / "annotated_video.mp4"
            # Use mp4v codec for maximum compatibility
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                logger.error("Failed to create video writer at %s", out_path)
                writer = None
            else:
                logger.info("Output video: %s (%dx%d @ %.1f FPS)", out_path, width, height, fps)

        frame_number = 0
        fps_display = 0.0
        t_start = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t_frame_start = time.perf_counter()

                # --- Detection + Tracking ---
                result = self.detector.track(frame, persist=True)
                detections = self.detector.parse_detections(result)

                # --- PPE association ---
                workers = check_ppe(detections)

                # --- Alert management (temporal filtering) ---
                self.alert_manager.update(workers, frame_number, fps, frame)

                # --- Annotation ---
                annotated = self._draw_annotations(
                    frame, workers, frame_number, fps_display, detections
                )

                # --- Write output ---
                if writer is not None:
                    writer.write(annotated)

                # --- Live preview ---
                if self.preview:
                    # Resize for display if frame is very large
                    disp = annotated
                    if height > 1080:
                        scale = 1080 / height
                        disp = cv2.resize(annotated, (int(width * scale), 1080))
                    cv2.imshow("PPE Safety Monitor", disp)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Preview closed by user.")
                        break

                frame_number += 1
                self.processed_frames = frame_number

                # FPS calculation (rolling)
                elapsed = time.perf_counter() - t_start
                fps_display = frame_number / elapsed if elapsed > 0 else 0

                # Progress logging every 50 frames
                if frame_number % 50 == 0:
                    pct = (frame_number / total * 100) if total > 0 else 0
                    logger.info(
                        "Frame %d/%d (%.1f%%) – FPS: %.1f",
                        frame_number, total, pct, fps_display,
                    )

        except KeyboardInterrupt:
            logger.info("Processing interrupted by user.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if self.preview:
                cv2.destroyAllWindows()
            logger.info("Video processing complete. %d frames processed.", frame_number)

        # --- Final summary ---
        self._print_summary(frame_number, fps)

    def _draw_annotations(self, frame, workers, frame_number, fps_display, detections):
        """Draw bounding boxes, labels, and the status banner on the frame.

        Returns a copy of the annotated frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Adaptive sizing based on frame resolution
        base_size = max(w, h)
        font_scale = base_size / 1500.0
        thickness = max(2, int(base_size / 600))
        small_font = font_scale * 0.5
        small_thick = max(1, thickness // 2)

        # --- Draw worker bounding boxes ---
        for worker in workers:
            x1, y1, x2, y2 = [int(v) for v in worker.person_bbox]
            color = worker.color

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label background
            label = worker.label
            if worker.track_id is not None:
                label = f"#{worker.track_id} {label}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, small_font, small_thick)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, small_font, (255, 255, 255), small_thick)

        # --- Stats overlay (top-left) ---
        total_workers = len(workers)
        compliant = sum(1 for w in workers if w.label == "COMPLIANT")
        violations = sum(1 for w in workers if w.violations)
        unknown = sum(1 for w in workers if w.label == "UNKNOWN")

        stats_lines = [
            f"Workers: {total_workers}",
            f"Compliant: {compliant}",
            f"Violations: {violations}",
            f"FPS: {fps_display:.1f}",
        ]

        y_offset = int(40 * font_scale)
        for line in stats_lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, small_font, small_thick)
            cv2.rectangle(annotated, (5, y_offset - th - 4), (tw + 15, y_offset + 4), (0, 0, 0), -1)
            cv2.putText(annotated, line, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, small_font, (0, 255, 255), small_thick)
            y_offset += th + 14

        # --- Alert banner (top-centre) ---
        if self.alert_manager.active_violations:
            banner_text = (
                f"ALERT: {len(self.alert_manager.active_violations)} violation(s) – "
                f"{self.alert_manager.active_violation_count} worker(s)"
            )
            (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX,
                                           small_font * 1.3, small_thick + 1)
            bx = (w - tw) // 2 - 10
            by = 10
            cv2.rectangle(annotated, (bx, by), (bx + tw + 20, by + th + 16), (0, 0, 200), -1)
            cv2.putText(annotated, banner_text, (bx + 10, by + th + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, small_font * 1.3,
                        (255, 255, 255), small_thick + 1)

        return annotated

    def _print_summary(self, frame_count, fps):
        """Print a final summary to the console and log."""
        summary = self.alert_manager.get_summary()
        print("\n" + "=" * 60)
        print("  PROCESSING COMPLETE")
        print("=" * 60)
        print(f"  Frames processed : {frame_count}")
        print(f"  Total alerts     : {summary['total_alerts']}")
        print(f"  Unique workers   : {summary['unique_workers']}")
        if summary["violations_by_type"]:
            print("  Violations by type:")
            for vtype, count in summary["violations_by_type"].items():
                print(f"    - {vtype}: {count}")
        else:
            print("  No confirmed violations detected.")
        print(f"  CSV log          : {self.alert_manager.csv_path}")
        if self.save:
            print(f"  Annotated video  : {self.output_dir / 'annotated_video.mp4'}")
        print("=" * 60 + "\n")

