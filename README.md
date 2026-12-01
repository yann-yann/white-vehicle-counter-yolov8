# White Vehicle Detection and Counting with YOLOv8

A counter for white four-wheeled vehicles in traffic videos. YOLOv8 detects and tracks cars and trucks. Classic image processing (HSV, LAB, CLAHE) decides whether a vehicle is white. There are two modes: day and night.

This is a Research Based Learning project for FI-2272 Data Visualization and Image Processing, Physics Study Program, Institut Teknologi Bandung, 2024-2025.

## How it works

1. Read the video and skip frames according to `frame_skip`.
2. Night mode: apply a light gamma correction to the frame.
3. `model.track` (COCO classes `car` and `truck`) returns bounding boxes and tracking IDs.
4. Each vehicle ROI is resized to 100x100 and processed:
   - Day: 5x5 Gaussian blur, CLAHE on the L channel, HSV threshold on the center of the bounding box (25% to 75%).
   - Night: bilateral filter, CLAHE, brightness boost for dark areas, then multi-method scoring (HSV, LAB, saturation, brightness, percentile).
5. A white vehicle that crosses the virtual line is counted once per tracking ID.

## Installation

```bash
git clone https://github.com/yann-yann/white-vehicle-counter-yolov8.git
cd white-vehicle-counter-yolov8
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The `yolov8s.pt` weights are downloaded automatically by Ultralytics on first run.

## Usage

```bash
# day
python main.py --video path/to/day_video.mp4 --mode day

# night
python main.py --video path/to/night_video.mp4 --mode night

# no video window
python main.py --video path/to/video.mp4 --mode night --headless
```

Press `q` to quit.

| Option | Description | Day default | Night default |
|---|---|---|---|
| `--line` | y position of the counting line (px) | 450 | 600 |
| `--tolerance` | line tolerance (px) | 30 | 35 |
| `--frame-skip` | process 1 of every N frames | 8 | 12 |
| `--conf` | YOLO confidence threshold | 0.25 | 0.4 |
| `--model` | YOLOv8 weights | yolov8s.pt | yolov8s.pt |

The line position depends on video resolution and camera angle. Adjust it for your own video.

## Results

Compared against manual counts (ground truth).

| Scenario | Video | Detected | Actual | Precision (%) | Recall (%) |
|---|---|---|---|---|---|
| Day | 1 | 379 | 344 | 90.77 | 100 |
| Day | 2 | 47 | 38 | 80.85 | 100 |
| Day | 3 | 17 | 15 | 88.24 | 100 |
| Night | 1 | 37 | 45 | 100 | 82.22 |
| Night | 2 | 53 | 74 | 100 | 71.62 |
| Night | 3 | 21 | 36 | 100 | 58.33 |


Key findings:

- Day: recall is 100%, but light gray or silver vehicles sometimes read as white (glare and CLAHE effects), which causes false positives.
- Night: precision is 100%, but recall drops because of warm street lighting and sensor noise.

## Example detections

White boxes mark vehicles classified as white. The colored line is the virtual counting line. The `White` counter in the top left corner shows the count at the time of capture.

### Day

| Video 1 | Video 2 | Video 3 |
|---|---|---|
| ![Day 1](assets/day_1.jpg) | ![Day 2](assets/day_2.jpg) | ![Day 3](assets/day_3.jpg) |

### Night

| Video 1 | Video 2 | Video 3 |
|---|---|---|
| ![Night 1](assets/night_1.jpg) | ![Night 2](assets/night_2.jpg) | ![Night 3](assets/night_3.jpg) |

## Limitations and future work

- The HSV ranges are fixed. Adaptive thresholding could help.
- YOLOv8 was not retrained for night conditions.
- Frame-to-frame tracking could be extended to estimate vehicle speed.

## Structure

```
assets/          detection screenshots
main.py          video loop, tracking, counting
detectors.py     white detection for day and night modes
requirements.txt
```

## References

Redmon et al. (2016), Telaumbanua et al. (2023), Yudho et al. (2020), Musa et al. (2018). The full list is in the report.
