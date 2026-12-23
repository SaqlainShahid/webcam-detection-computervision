"""Live webcam inference script for e:\\Best\\best.pt (YOLO11s detect model)."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


DEFAULT_MODEL = Path(__file__).resolve().parent / "best.pt"


def open_webcam(camera_index: int) -> cv2.VideoCapture:
    """Open the webcam using DirectShow on Windows, falling back to default backend."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {camera_index}). "
            "Check that it isn't in use by another app or try --camera 1."
        )
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a YOLO model on a live webcam feed.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to .pt weights.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Inference device, e.g. 'cpu' or '0' for GPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    print(f"Loading model: {args.model}")
    model = YOLO(str(args.model))
    print(f"Task: {model.task} | Device: {args.device} | Classes: {model.names}")

    conf = max(0.05, min(0.95, args.conf))
    cap = open_webcam(args.camera)

    window_name = "YOLO Live Webcam Test (q: quit | +/-: conf | s: save)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    print("Starting webcam stream. Press 'q' or Esc to quit, '+'/'-' to adjust conf, 's' to save frame.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            annotated = results[0].plot()

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            status = f"FPS: {fps:.1f} | Conf: {conf:.2f} | Detections: {len(results[0].boxes)}"
            cv2.putText(
                annotated,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or Esc
                break
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
            elif key == ord("-"):
                conf = max(0.05, round(conf - 0.05, 2))
            elif key == ord("s"):
                out_path = Path(__file__).resolve().parent / f"capture_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(out_path), annotated)
                print(f"Saved snapshot: {out_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
