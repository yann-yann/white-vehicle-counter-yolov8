"""White four-wheeled vehicle counter (YOLOv8 + image processing)."""

import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from detectors import DETECTORS, WHITE

# Default parameters per mode (as in the report)
PRESETS = {
    "day": dict(line=450, tolerance=30, frame_skip=8, conf=0.25,
                title="White Vehicle Counter"),
    "night": dict(line=600, tolerance=35, frame_skip=12, conf=0.4,
                  title="White Vehicle Counter - Night Mode"),
}
COCO_CAR, COCO_TRUCK = 2, 7
WHITE_BGR = (255, 255, 255)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, help="path to the input video")
    p.add_argument("--mode", choices=["day", "night"], default="day")
    p.add_argument("--model", default="yolov8s.pt", help="YOLOv8 weights")
    p.add_argument("--line", type=int, help="y position of the counting line (px)")
    p.add_argument("--tolerance", type=int, help="line tolerance (px)")
    p.add_argument("--frame-skip", type=int, help="process 1 of every N frames")
    p.add_argument("--conf", type=float, help="YOLO confidence threshold")
    p.add_argument("--headless", action="store_true", help="run without a video window")
    return p.parse_args()


def main():
    args = parse_args()
    night = args.mode == "night"
    cfg = dict(PRESETS[args.mode])
    for key in ("line", "tolerance", "frame_skip", "conf"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    model = YOLO(args.model)
    detect_white = DETECTORS[args.mode]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    tracked_ids = set()
    white_count = 0
    frame_count = 0
    print(f"Running in {args.mode.upper()} MODE")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % cfg["frame_skip"] != 0:
            continue

        if night:
            gamma = 1.1  # light gamma correction
            frame = (np.power(frame / 255.0, 1.0 / gamma) * 255.0).astype(np.uint8)

        results = model.track(frame, persist=True, classes=[COCO_CAR, COCO_TRUCK],
                              conf=cfg["conf"], verbose=False)

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                if box.id is None:
                    continue
                try:
                    track_id = int(box.id.item())
                    label = model.names[int(box.cls.item())]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if x2 <= x1 or y2 <= y1:
                        continue
                    center_y = (y1 + y2) // 2

                    color = detect_white(frame, x1, y1, x2, y2)

                    near_line = abs(center_y - cfg["line"]) < cfg["tolerance"]
                    if track_id not in tracked_ids and near_line and color == WHITE:
                        white_count += 1
                        tracked_ids.add(track_id)
                        if night:
                            print(f"White vehicle detected! Count: {white_count}")

                    if color == WHITE:
                        thick = 2 if night else 1
                        scale = 0.6 if night else 0.5
                        cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE_BGR, thick)
                        cv2.putText(frame, f"{label} {color}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE_BGR, thick)
                except (AttributeError, IndexError, ValueError):
                    continue

        if not args.headless:
            line_color = (0, 255, 255) if night else (255, 0, 0)
            cv2.line(frame, (0, cfg["line"]), (frame.shape[1], cfg["line"]),
                     line_color, 2 if night else 1)
            if night:
                cv2.rectangle(frame, (5, 5), (200, 50), (0, 0, 0), -1)
                cv2.putText(frame, f"White: {white_count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE_BGR, 2)
            else:
                cv2.putText(frame, f"White: {white_count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE_BGR, 1)
            cv2.imshow(cfg["title"], frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n=== WHITE VEHICLE DETECTION RESULT ({args.mode.upper()} MODE) ===")
    print(f"White: {white_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
