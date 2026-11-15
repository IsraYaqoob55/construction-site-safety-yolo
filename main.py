"""
Construction Site Safety Monitoring System Using YOLO
=====================================================

Command-line entry point.  Processes a video (or webcam feed) to detect
workers and their PPE compliance using a pre-trained YOLO model.

Usage:
    python main.py --source "Assets/8965526-uhd_2160_3840_25fps.mp4" --save
    python main.py --source 0 --preview          # webcam
    python main.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src` can be imported
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video_processor import VideoProcessor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construction Site Safety Monitoring System Using YOLO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Input / Output ---
    parser.add_argument(
        "--source", type=str, required=True,
        help="Path to input video file, or '0' / 'webcam' for webcam."
    )
    parser.add_argument(
        "--output", type=str, default="outputs",
        help="Directory for annotated video, CSV, and snapshots."
    )
    parser.add_argument(
        "--save", action="store_true", default=False,
        help="Save annotated video to outputs/."
    )
    parser.add_argument(
        "--preview", action="store_true", default=False,
        help="Show live preview window (requires GUI)."
    )
    parser.add_argument(
        "--save-snapshots", action="store_true", default=True,
        help="Save violation snapshot images."
    )

    # --- Model ---
    parser.add_argument(
        "--model", type=str, default="models/buildvision-hazards-v0.3.pt",
        help="Path to YOLO model weights."
    )
    parser.add_argument(
        "--confidence", type=float, default=0.35,
        help="Detection confidence threshold."
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="YOLO inference image size."
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device (cpu, cuda, cuda:0). Auto-detected if omitted."
    )

    # --- Alert tuning ---
    parser.add_argument(
        "--alert-window", type=int, default=5,
        help="Number of recent frames to check for temporal filtering."
    )
    parser.add_argument(
        "--alert-threshold", type=int, default=3,
        help="Minimum detections within the window to confirm a violation."
    )
    parser.add_argument(
        "--cooldown-frames", type=int, default=75,
        help="Cooldown frames before re-alerting the same worker+violation."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")
    logger.info("Starting Construction Site Safety Monitoring System")
    logger.info("Source: %s", args.source)

    try:
        processor = VideoProcessor(
            source=args.source,
            model_path=args.model,
            confidence=args.confidence,
            imgsz=args.imgsz,
            device=args.device,
            output_dir=args.output,
            save=args.save,
            preview=args.preview,
            alert_window=args.alert_window,
            alert_threshold=args.alert_threshold,
            cooldown_frames=args.cooldown_frames,
            save_snapshots=args.save_snapshots,
        )
        processor.run()
    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
        sys.exit(1)
    except RuntimeError as e:
        logger.error("Runtime error: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected error: %s", e)
        sys.exit(1)

    logger.info("Done.")


if __name__ == "__main__":
    main()

