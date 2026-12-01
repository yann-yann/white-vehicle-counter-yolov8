"""White color detection on vehicle ROIs (day and night modes)."""

import cv2
import numpy as np

UNKNOWN = "unknown"
WHITE = "white"


# ===== DAY MODE =====

def get_white_range_day():
    """HSV range for white in daylight."""
    return [(np.array([0, 0, 180]), np.array([180, 30, 255]))]


def detect_white_day(frame, x1, y1, x2, y2):
    """Return 'white' or 'unknown' for a bounding box in the frame (day mode)."""
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return UNKNOWN

    # 1. Resize for consistency
    roi = cv2.resize(roi, (100, 100))
    # 2. Light blur to reduce noise
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    # 3. CLAHE on the L channel to reduce shadow effects
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    roi = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Focus on the center of the bounding box (25% to 75%)
    h, w = hsv_roi.shape[:2]
    center_roi = hsv_roi[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if center_roi.size == 0:
        center_roi = hsv_roi

    white_mask = np.zeros(center_roi.shape[:2], dtype=np.uint8)
    for lower, upper in get_white_range_day():
        white_mask = cv2.bitwise_or(white_mask, cv2.inRange(center_roi, lower, upper))

    white_percentage = np.count_nonzero(white_mask) / white_mask.size * 100
    return WHITE if white_percentage > 15 else UNKNOWN


# ===== NIGHT MODE =====

def get_white_range_night():
    """HSV ranges for white under various night lighting conditions."""
    return [
        # Pure white (well-lit areas)
        (np.array([0, 0, 180]), np.array([180, 25, 255])),
        # White/light gray under street lights (yellowish tint)
        (np.array([18, 0, 130]), np.array([32, 35, 210])),
        # White/light gray under moderate lighting
        (np.array([0, 0, 150]), np.array([180, 20, 220])),
        # White in dark areas/shadows
        (np.array([0, 0, 120]), np.array([180, 30, 180])),
    ]


def enhance_night_image(roi):
    """ROI preprocessing for night conditions."""
    # 1. Resize
    roi = cv2.resize(roi, (100, 100))
    # 2. Bilateral filter for noise reduction
    roi = cv2.bilateralFilter(roi, 7, 60, 60)
    # 3. CLAHE on the L channel
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    roi = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
    # 4. Brightness boost for very dark areas only
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v[v < 100] += 20
    v = np.clip(v, 0, 255)
    roi = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    return roi


def _white_percentage(region, ranges):
    mask = np.zeros(region.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(region, lower, upper))
    return np.count_nonzero(mask) / mask.size * 100


def detect_white_night(frame, x1, y1, x2, y2):
    """Return 'white' or 'unknown' (night mode, multi-method scoring)."""
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return UNKNOWN

    roi = enhance_night_image(roi)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    h, w = hsv_roi.shape[:2]
    center_roi = hsv_roi[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if center_roi.size == 0:
        center_roi = hsv_roi
    # The upper part of a vehicle is usually better lit
    upper_roi = hsv_roi[0:h // 2, w // 4:3 * w // 4] if h > 20 else hsv_roi
    if upper_roi.size == 0:
        upper_roi = center_roi

    # Method 1: HSV, take the better of the two regions
    ranges = get_white_range_night()
    hsv_white_percentage = max(
        _white_percentage(center_roi, ranges),
        _white_percentage(upper_roi, ranges),
    )

    # Method 2: lightness on the L channel (LAB)
    lab_center = lab_roi[h // 4:3 * h // 4, w // 4:3 * w // 4]
    l_channel = lab_center[:, :, 0]
    lab_light_percentage = np.count_nonzero(l_channel > 150) / l_channel.size * 100

    # Method 3: low saturation (white has low saturation)
    s_center = center_roi[:, :, 1]
    s_upper = upper_roi[:, :, 1]
    saturation_percentage = max(
        np.count_nonzero(s_center < 40) / s_center.size * 100,
        np.count_nonzero(s_upper < 40) / s_upper.size * 100,
    )

    # Method 4: mean brightness of the center region
    mean_brightness = np.mean(roi[h // 4:3 * h // 4, w // 4:3 * w // 4])

    # Method 5: 75th percentile of brightness
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    brightness_percentile = np.percentile(roi_gray, 75)

    # Scoring system
    score = 0
    if hsv_white_percentage > 15:
        score += 2
    elif hsv_white_percentage > 8:
        score += 1

    if lab_light_percentage > 20:
        score += 2
    elif lab_light_percentage > 10:
        score += 1

    if saturation_percentage > 50:
        score += 1
    elif saturation_percentage > 30:
        score += 0.5

    if mean_brightness > 90:
        score += 1
    elif mean_brightness > 60:
        score += 0.5

    if brightness_percentile > 120:
        score += 1

    # Very dark areas should not count as white
    if mean_brightness < 40:
        score *= 0.5

    return WHITE if score >= 3 else UNKNOWN


DETECTORS = {"day": detect_white_day, "night": detect_white_night}
