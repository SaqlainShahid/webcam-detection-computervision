"""Dual-model live webcam test (zero retraining of best.pt).

Categories displayed:
  - best.pt (fine-tuned):
      phone         -> mobile
      regular-watch -> normal watch
      smart-watch   -> smart watch
  - YOLO-World (open-vocabulary, no retraining needed):
      wallet, bottle, book, paper, ... -> Others
"""

import argparse
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO, YOLOWorld


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = BASE_DIR / ".env"
DEFAULT_MODEL = BASE_DIR / "best.pt"
_LOCAL_WORLD_MODEL = BASE_DIR / "yolov8s-worldv2.pt"
DEFAULT_WORLD_MODEL = str(_LOCAL_WORLD_MODEL) if _LOCAL_WORLD_MODEL.exists() else "yolov8s-worldv2.pt"

# Exact display names requested for the fine-tuned model
PRIMARY_LABEL_MAP = {
    "phone": "mobile",
    "regular-watch": "normal watch",
    "smart-watch": "smart watch",
}

# Objects grouped under "Others" (edit here or pass --others-classes)
DEFAULT_OTHERS_CLASSES = ["wallet", "bottle", "book", "paper"]

# BGR box colors per display category
CATEGORY_COLORS = {
    "mobile": (0, 165, 255),        # orange
    "normal watch": (0, 200, 0),    # green
    "smart watch": (255, 180, 0),   # cyan-blue
    "Others": (200, 50, 255),       # magenta
}


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    label: str
    sublabel: str | None = None


def box_iou(a: Detection, b: Detection) -> float:
    """Compute IoU between two axis-aligned detection boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0

    area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def dedup_within(dets: list[Detection], iou_thresh: float) -> list[Detection]:
    """Keep highest-confidence box when multiple 'Others' sub-classes overlap."""
    dets = sorted(dets, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for cand in dets:
        if all(box_iou(cand, prev) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def filter_others_against_primary(
    others: list[Detection],
    primary: list[Detection],
    iou_thresh: float,
) -> list[Detection]:
    """Drop YOLO-World ('Others') boxes that overlap fine-tuned primary (best.pt) detections."""
    return [o for o in others if all(box_iou(o, p) < iou_thresh for p in primary)]


def extract_primary(result, names: dict[int, str]) -> list[Detection]:
    dets: list[Detection] = []
    if result.boxes is None:
        return dets
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        raw_name = names.get(cls_id, str(cls_id))
        display_name = PRIMARY_LABEL_MAP.get(raw_name, raw_name)
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        dets.append(Detection(x1, y1, x2, y2, conf, display_name))
    return dets


def extract_others(result, names: dict[int, str]) -> list[Detection]:
    dets: list[Detection] = []
    if result.boxes is None:
        return dets
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        raw_name = names.get(cls_id, str(cls_id))
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        conf = float(box.conf[0].item())
        dets.append(Detection(x1, y1, x2, y2, conf, "Others", sublabel=raw_name))
    return dets


def draw_detections(frame, dets: list[Detection], show_sublabel: bool) -> None:
    for d in dets:
        color = CATEGORY_COLORS.get(d.label, (255, 255, 255))
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, 2)

        text = d.label
        if show_sublabel and d.sublabel:
            text = f"{d.label} ({d.sublabel})"
        caption = f"{text} {d.conf:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(caption, font, scale, thickness)

        ty = max(d.y1 - 6, th + 4)
        cv2.rectangle(
            frame,
            (d.x1, ty - th - 4),
            (d.x1 + tw + 6, ty + baseline),
            color,
            -1,
        )
        cv2.putText(
            frame,
            caption,
            (d.x1 + 3, ty - 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )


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
    # Keep buffer minimal so slow CPU inference always reads the freshest frame
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def load_env_config(env_path: Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    """Load key=value defaults from .env (if present) layered with os.environ."""
    cfg: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()
            if key:
                cfg[key] = val
    for k, v in os.environ.items():
        if k in cfg or k in {
            "MODEL_PATH",
            "WORLD_MODEL_PATH",
            "CAMERA_INDEX",
            "DEVICE",
            "OTHERS_CLASSES",
            "CONF",
            "OTHERS_CONF",
            "NMS_IOU",
            "MERGE_IOU",
            "IMGSZ",
            "WORLD_IMGSZ",
            "WORLD_EVERY",
            "MAX_DET",
            "SHOW_SUBLABEL",
        }:
            cfg[k] = v
    return cfg


def parse_args() -> argparse.Namespace:
    env = load_env_config()

    raw_model = env.get("MODEL_PATH", "").strip()
    if raw_model:
        mp = Path(raw_model)
        default_model = mp if mp.is_absolute() else (BASE_DIR / mp)
    else:
        default_model = DEFAULT_MODEL

    raw_world = env.get("WORLD_MODEL_PATH", "").strip()
    if raw_world:
        wp = Path(raw_world)
        local_wp = wp if wp.is_absolute() else (BASE_DIR / wp)
        default_world = str(local_wp) if local_wp.exists() else raw_world
    else:
        default_world = DEFAULT_WORLD_MODEL

    raw_others = env.get("OTHERS_CLASSES", "").strip()
    if raw_others:
        default_others = [c for part in raw_others.split(",") for c in part.split() if c]
    else:
        default_others = DEFAULT_OTHERS_CLASSES

    raw_device = env.get("DEVICE", "auto").strip()
    if not raw_device or raw_device.lower() == "auto":
        default_device = "0" if torch.cuda.is_available() else "cpu"
    else:
        default_device = raw_device

    default_sublabel = env.get("SHOW_SUBLABEL", "false").strip().lower() in ("1", "true", "yes", "on")

    parser = argparse.ArgumentParser(
        description="Run best.pt (mobile/watches) + YOLO-World (Others) on live webcam."
    )
    parser.add_argument("--model", type=Path, default=default_model, help="Path to best.pt.")
    parser.add_argument(
        "--world-model",
        type=str,
        default=default_world,
        help="YOLO-World weights name or path (auto-downloads on first run).",
    )
    parser.add_argument(
        "--others-classes",
        nargs="+",
        default=default_others,
        help="Prompts grouped under 'Others' (e.g. --others-classes wallet bottle book paper).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=int(env.get("CAMERA_INDEX", 0)),
        help="Webcam index (default: 0 or CAMERA_INDEX in .env).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=int(env.get("IMGSZ", 640)),
        help="Primary model image size (default: 640).",
    )
    parser.add_argument(
        "--world-imgsz",
        type=int,
        default=int(env.get("WORLD_IMGSZ", 480)),
        help="YOLO-World image size (default: 480).",
    )
    parser.add_argument(
        "--world-every",
        type=int,
        default=int(env.get("WORLD_EVERY", 1)),
        help="Run YOLO-World every N frames (default: 1; use 2 or 3 for higher FPS).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=float(env.get("CONF", 0.25)),
        help="Primary confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--others-conf",
        type=float,
        default=float(env.get("OTHERS_CONF", 0.15)),
        help="YOLO-World 'Others' confidence threshold (default: 0.15).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=float(env.get("NMS_IOU", 0.65)),
        help="NMS IoU threshold (default: 0.65).",
    )
    parser.add_argument(
        "--merge-iou",
        type=float,
        default=float(env.get("MERGE_IOU", 0.50)),
        help="IoU threshold for removing overlapping 'Others' boxes in favor of best.pt (default: 0.50).",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=int(env.get("MAX_DET", 100)),
        help="Maximum detections per model per frame (default: 100).",
    )
    parser.add_argument(
        "--show-sublabel",
        action=argparse.BooleanOptionalAction,
        default=default_sublabel,
        help="Show detected item name inside 'Others', e.g. 'Others (wallet)'.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help="Inference device, e.g. 'cpu' or '0' for GPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Primary model not found: {args.model}")

    print(f"Loading primary model: {args.model}")
    primary_model = YOLO(str(args.model))
    print(f"Primary classes -> display: {PRIMARY_LABEL_MAP}")

    print(f"Loading YOLO-World model: {args.world_model}")
    print("(First run downloads weights automatically.)")
    world_model = YOLOWorld(args.world_model)
    world_model.set_classes(args.others_classes)
    print(f"Others prompts: {args.others_classes}")

    conf = max(0.05, min(0.95, args.conf))
    others_conf = max(0.05, min(0.95, args.others_conf))
    world_every = max(1, args.world_every)
    others_enabled = True
    show_sublabel = args.show_sublabel

    cap = open_webcam(args.camera)
    window_name = "YOLO Live (mobile / watches / Others) | q: quit | o: Others | v: sublabel | s: save"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.perf_counter()
    frame_idx = 0
    cached_others: list[Detection] = []

    print(
        "Keys: 'q'/Esc=quit | +/-=primary conf | [/]=Others conf | "
        "'o'=toggle Others | 'v'=toggle Others sublabel | 's'=save snapshot"
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to read frame from webcam. Exiting.")
                break

            frame_idx += 1

            # 1) Fine-tuned model: mobile, normal watch, smart watch
            p_res = primary_model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=conf,
                iou=args.iou,
                max_det=args.max_det,
                agnostic_nms=False,
                device=args.device,
                verbose=False,
            )[0]
            primary_dets = extract_primary(p_res, primary_model.names)

            # 2) YOLO-World model: wallet, bottle, book, paper, ... -> Others
            if others_enabled:
                if frame_idx == 1 or frame_idx % world_every == 0:
                    w_res = world_model.predict(
                        source=frame,
                        imgsz=args.world_imgsz,
                        conf=others_conf,
                        iou=args.iou,
                        max_det=args.max_det,
                        agnostic_nms=False,
                        device=args.device,
                        verbose=False,
                    )[0]
                    raw_others = extract_others(w_res, world_model.names)
                    cached_others = dedup_within(raw_others, max(args.merge_iou, 0.60))
                others_dets = filter_others_against_primary(cached_others, primary_dets, args.merge_iou)
            else:
                others_dets = []

            # Draw 'Others' first so primary (best.pt) boxes/labels stay on top if adjacent
            all_dets = others_dets + primary_dets
            draw_detections(frame, all_dets, show_sublabel=show_sublabel)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            counts = {
                "mobile": 0,
                "normal watch": 0,
                "smart watch": 0,
                "Others": 0,
            }
            for d in all_dets:
                if d.label in counts:
                    counts[d.label] += 1

            others_state = f"{others_conf:.2f}" if others_enabled else "OFF"
            status = (
                f"FPS:{fps:.1f} | Main:{conf:.2f} | Others:{others_state} | "
                f"M:{counts['mobile']} NW:{counts['normal watch']} "
                f"SW:{counts['smart watch']} O:{counts['Others']}"
            )
            cv2.putText(
                frame,
                status,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
            elif key == ord("-"):
                conf = max(0.05, round(conf - 0.05, 2))
            elif key == ord("]"):
                others_conf = min(0.95, round(others_conf + 0.05, 2))
            elif key == ord("["):
                others_conf = max(0.05, round(others_conf - 0.05, 2))
            elif key == ord("o"):
                others_enabled = not others_enabled
            elif key == ord("v"):
                show_sublabel = not show_sublabel
            elif key == ord("s"):
                out_path = Path(__file__).resolve().parent / f"capture_dual_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(out_path), frame)
                print(f"Saved snapshot: {out_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
