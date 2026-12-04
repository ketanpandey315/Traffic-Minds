import os
import math
from datetime import datetime

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ------------------------------------------------------------
# TRAFFIC MINDS - Vehicle Detection, Tracking and Risk Analysis
# ------------------------------------------------------------

MODEL_PATH = "models/yolo26m.pt"
INPUT_VIDEO = "videos/input.mp4"
OUTPUT_DIR = "output"
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "annotated_output.mp4")
TRAFFIC_LOG = os.path.join(OUTPUT_DIR, "traffic_log.txt")

# COCO class IDs: person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7
CLASSES_TO_DETECT = [0, 1, 2, 3, 5, 7]
CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Approximate real-world heights (metres), used only for rough pixel scaling.
# These assumptions are NOT a substitute for camera calibration.
CLASS_HEIGHTS = {
    0: 1.7,
    1: 1.0,
    2: 1.5,
    3: 1.1,
    5: 3.2,
    7: 3.5,
}

INTERACTION_DISTANCE_M = 10.0
HIGH_RISK_DISTANCE_M = 2.5
MEDIUM_RISK_DISTANCE_M = 5.0


def risk_from_distance(distance_m):
    """Return a simple proximity-based score and label (not a collision probability)."""
    score = max(0.0, min(100.0, 100.0 - (distance_m * 10.0)))

    if distance_m <= HIGH_RISK_DISTANCE_M:
        level = "HIGH"
        color = (0, 0, 255)       # Red (BGR)
    elif distance_m <= MEDIUM_RISK_DISTANCE_M:
        level = "MEDIUM"
        color = (0, 255, 255)     # Yellow
    else:
        level = "LOW"
        color = (0, 255, 0)       # Green

    return score, level, color


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}. "
            "Check that the model file exists in the models folder."
        )

    if not os.path.isfile(INPUT_VIDEO):
        raise FileNotFoundError(
            f"Input video not found: {INPUT_VIDEO}. "
            "Place your traffic video at videos/input.mp4."
        )

    # Use CUDA when available; otherwise run on CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Traffic Minds starting on: {device.upper()}")

    model = YOLO(MODEL_PATH)
    model.to(device)

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {INPUT_VIDEO}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read the input video's frame dimensions.")

    # Some video files report FPS as 0. Use a fallback for output writing
    # and frame-to-frame speed estimation in that case.
    if not math.isfinite(fps) or fps <= 0:
        print("Warning: video FPS could not be read; using 25 FPS as an estimate.")
        fps = 25.0

    # 16:9 landscape output. The complete source frame is fitted without cropping.
    LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT = 1920, 1080
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        OUTPUT_VIDEO, fourcc, fps, (LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT)
    )
    if not out.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not create output video: {OUTPUT_VIDEO}. "
            "Check folder permissions and available disk space."
        )

    # Tracking and speed state
    previous_centers = {}
    vehicle_speed = {}
    logged_vehicles = set()

    # Keep the highest proximity-risk score observed for each tracked pair.
    pair_max_risk = {}
    pair_min_distance = {}
    pair_level_at_max = {}
    interaction_history = []

    frame_number = 0
    window_name = "Traffic Minds - Traffic Risk Analysis"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    try:
        with open(TRAFFIC_LOG, "w", encoding="utf-8") as log_file:
            log_file.write("TRAFFIC MINDS - Traffic Analysis Log\n")
            log_file.write(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            log_file.write(f"Device: {device.upper()}\n")
            log_file.write(
                "Note: speed and distance are approximate; camera calibration "
                "is required for reliable real-world measurements.\n\n"
            )
            log_file.write("VEHICLE SPEEDS\n")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_number += 1

                # Detect and track vehicles across frames.
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=CLASSES_TO_DETECT,
                    conf=0.4,
                    verbose=False,
                )

                result = results[0]
                # Smaller detector labels keep annotations readable on HD videos.
                annotated = result.plot(line_width=1, font_size=0.5)
                objects = []

                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.detach().cpu().numpy()
                    ids = result.boxes.id.int().detach().cpu().tolist()
                    classes = result.boxes.cls.int().detach().cpu().tolist()

                    for box, track_id, class_id in zip(boxes, ids, classes):
                        x1, y1, x2, y2 = box
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)

                        assumed_height = CLASS_HEIGHTS.get(class_id, 1.6)
                        box_height = max(0.0, float(y2 - y1))
                        pixels_per_meter = (
                            box_height / assumed_height if assumed_height > 0 else 0.0
                        )

                        # Approximate speed from centre displacement between frames.
                        # This is not calibrated for perspective, camera movement,
                        # dropped frames, or changes in bounding-box scale.
                        if track_id in previous_centers and pixels_per_meter > 0:
                            px, py = previous_centers[track_id]
                            pixel_distance = math.hypot(cx - px, cy - py)
                            distance_m = pixel_distance / pixels_per_meter
                            speed_kmh = distance_m * fps * 3.6
                            vehicle_speed[track_id] = speed_kmh

                        previous_centers[track_id] = (cx, cy)
                        speed = vehicle_speed.get(track_id, 0.0)

                        # Add readable speed text below the detector label.
                        speed_text = f"{speed:.1f} km/h"
                        text_pos = (int(x1) + 4, max(18, min(height - 8, int(y2) - 8)))
                        cv2.putText(
                            annotated, speed_text, text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3
                        )
                        cv2.putText(
                            annotated, speed_text, text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
                        )

                        objects.append({
                            "id": int(track_id),
                            "class": int(class_id),
                            "center": (cx, cy),
                            "ppm": pixels_per_meter,
                        })

                        if speed > 0 and track_id not in logged_vehicles:
                            log_file.write(
                                f"ID: {track_id}, "
                                f"Class: {CLASS_NAMES.get(class_id, 'unknown')}, "
                                f"Approx. speed: {speed:.1f} km/h\n"
                            )
                            logged_vehicles.add(track_id)

                # Pairwise proximity analysis.
                risk_pairs = []
                vehicle_max_risk = {obj["id"]: 0.0 for obj in objects}

                for i in range(len(objects)):
                    for j in range(i + 1, len(objects)):
                        obj1 = objects[i]
                        obj2 = objects[j]

                        # Ignore person-person interactions.
                        if obj1["class"] == 0 and obj2["class"] == 0:
                            continue

                        x1, y1 = obj1["center"]
                        x2, y2 = obj2["center"]
                        pixel_distance = math.hypot(x1 - x2, y1 - y2)

                        avg_ppm = (obj1["ppm"] + obj2["ppm"]) / 2.0
                        distance_m = (
                            pixel_distance / avg_ppm if avg_ppm > 0 else 999.0
                        )

                        if distance_m < INTERACTION_DISTANCE_M:
                            risk_pairs.append((obj1, obj2, distance_m))
                            score, level, color = risk_from_distance(distance_m)

                            vehicle_max_risk[obj1["id"]] = max(
                                vehicle_max_risk[obj1["id"]], score
                            )
                            vehicle_max_risk[obj2["id"]] = max(
                                vehicle_max_risk[obj2["id"]], score
                            )

                            pair_key = tuple(sorted((obj1["id"], obj2["id"])))
                            pair_min_distance[pair_key] = min(
                                distance_m,
                                pair_min_distance.get(pair_key, float("inf"))
                            )

                            if score > pair_max_risk.get(pair_key, -1.0):
                                pair_max_risk[pair_key] = score
                                pair_level_at_max[pair_key] = level

                interaction_history.append(len(risk_pairs))
                if len(interaction_history) > 100:
                    interaction_history.pop(0)

                # Draw proximity lines and risk labels.
                high_count = medium_count = low_count = 0

                for obj1, obj2, distance_m in risk_pairs:
                    score, level, color = risk_from_distance(distance_m)

                    if level == "HIGH":
                        high_count += 1
                    elif level == "MEDIUM":
                        medium_count += 1
                    else:
                        low_count += 1

                    p1 = obj1["center"]
                    p2 = obj2["center"]
                    cv2.line(annotated, p1, p2, color, 2)

                    mid_x = (p1[0] + p2[0]) // 2
                    mid_y = (p1[1] + p2[1]) // 2
                    label = f"{level} ({int(round(score))})"
                    cv2.putText(
                        annotated, label, (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3
                    )
                    cv2.putText(
                        annotated, label, (mid_x, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1
                    )

                # --------------------------------------------------------
                # LANDSCAPE PRESENTATION (1920 x 1080, 16:9)
                # Keep the full source frame visible; do not crop the video.
                # --------------------------------------------------------
                canvas = np.zeros(
                    (LANDSCAPE_HEIGHT, LANDSCAPE_WIDTH, 3), dtype="uint8"
                )
                canvas[:] = (22, 25, 31)

                # Header
                cv2.rectangle(canvas, (0, 0), (LANDSCAPE_WIDTH, 92), (32, 38, 48), -1)
                cv2.putText(
                    canvas, "TRAFFIC MINDS", (48, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2,
                    cv2.LINE_AA
                )
                cv2.putText(
                    canvas, "AI-BASED TRAFFIC RISK DETECTION AND ANALYSIS",
                    (470, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (190, 205, 220), 1, cv2.LINE_AA
                )

                # Fit the full annotated frame into the left video area.
                video_x, video_y = 40, 125
                video_area_w, video_area_h = 700, 900
                fit_scale = min(video_area_w / width, video_area_h / height)
                fitted_w = max(1, int(width * fit_scale))
                fitted_h = max(1, int(height * fit_scale))
                fitted_frame = cv2.resize(
                    annotated, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA
                )
                paste_x = video_x + (video_area_w - fitted_w) // 2
                paste_y = video_y + (video_area_h - fitted_h) // 2
                canvas[
                    paste_y:paste_y + fitted_h,
                    paste_x:paste_x + fitted_w
                ] = fitted_frame

                # Video border and information panel.
                cv2.rectangle(
                    canvas,
                    (video_x - 2, video_y - 2),
                    (video_x + video_area_w + 2, video_y + video_area_h + 2),
                    (100, 115, 135), 2
                )

                panel_x, panel_y = 790, 125
                panel_w, panel_h = 1085, 900
                cv2.rectangle(
                    canvas, (panel_x, panel_y),
                    (panel_x + panel_w, panel_y + panel_h), (35, 40, 49), -1
                )

                cv2.putText(
                    canvas, "LIVE TRAFFIC OVERVIEW", (panel_x + 40, panel_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2,
                    cv2.LINE_AA
                )

                # Key metrics
                metric_y = panel_y + 125
                metrics = [
                    ("VEHICLES DETECTED", str(len(objects))),
                    ("CLOSE INTERACTIONS", str(len(risk_pairs))),
                    ("FRAMES PROCESSED", str(frame_number)),
                ]
                metric_w = 310
                for metric_index, (label, value) in enumerate(metrics):
                    mx = panel_x + 35 + metric_index * 345
                    cv2.rectangle(
                        canvas, (mx, metric_y), (mx + metric_w, metric_y + 125),
                        (52, 60, 72), -1
                    )
                    cv2.putText(
                        canvas, label, (mx + 18, metric_y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 205, 220), 1,
                        cv2.LINE_AA
                    )
                    cv2.putText(
                        canvas, value, (mx + 18, metric_y + 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2,
                        cv2.LINE_AA
                    )

                # Risk classification summary
                risk_y = metric_y + 190
                cv2.putText(
                    canvas, "PROXIMITY RISK LEVELS", (panel_x + 40, risk_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA
                )
                risk_items = [
                    ("HIGH", high_count, (40, 40, 235)),
                    ("MEDIUM", medium_count, (0, 210, 255)),
                    ("LOW", low_count, (50, 190, 70)),
                ]
                for risk_index, (risk_label, risk_value, risk_color) in enumerate(risk_items):
                    ry = risk_y + 45 + risk_index * 82
                    cv2.rectangle(
                        canvas, (panel_x + 40, ry - 28),
                        (panel_x + 75, ry + 7), risk_color, -1
                    )
                    cv2.putText(
                        canvas, risk_label, (panel_x + 100, ry),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 1,
                        cv2.LINE_AA
                    )
                    cv2.putText(
                        canvas, str(risk_value), (panel_x + 340, ry + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2,
                        cv2.LINE_AA
                    )

                # Interaction history chart on the right side.
                chart_x = panel_x + 520
                chart_y = risk_y + 25
                chart_w, chart_h = 510, 300
                cv2.putText(
                    canvas, "INTERACTION HISTORY (LAST 100 FRAMES)",
                    (chart_x, chart_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (210, 220, 230), 1, cv2.LINE_AA
                )
                cv2.rectangle(
                    canvas, (chart_x, chart_y + 20),
                    (chart_x + chart_w, chart_y + chart_h + 20),
                    (25, 30, 38), 1
                )
                if len(interaction_history) > 1:
                    max_value = max(1, max(interaction_history))
                    points = []
                    for index, value in enumerate(interaction_history):
                        px = chart_x + int(
                            index * chart_w / max(1, len(interaction_history) - 1)
                        )
                        py = chart_y + 20 + chart_h - int(
                            value / max_value * (chart_h - 12)
                        )
                        points.append((px, py))
                    for index in range(1, len(points)):
                        cv2.line(
                            canvas, points[index - 1], points[index],
                            (255, 180, 35), 3, cv2.LINE_AA
                        )

                # Method note / honest interpretation.
                note_y = panel_y + panel_h - 105
                cv2.putText(
                    canvas, "Risk is a proximity-based estimate, not a confirmed collision prediction.",
                    (panel_x + 40, note_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (190, 200, 210), 1, cv2.LINE_AA
                )
                cv2.putText(
                    canvas, "Speed and distance are approximate; camera calibration is required for field accuracy.",
                    (panel_x + 40, note_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (160, 175, 190), 1, cv2.LINE_AA
                )

                out.write(canvas)
                cv2.imshow(window_name, cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA))

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Processing stopped by user.")
                    break

            # Write a risk summary after video processing.
            log_file.write("\nPROXIMITY RISK SUMMARY\n")
            if not pair_max_risk:
                log_file.write("No vehicle interaction pairs within the configured range.\n")
            else:
                for pair_key in sorted(pair_max_risk):
                    id1, id2 = pair_key
                    log_file.write(
                        f"Vehicles {id1} and {id2}: "
                        f"minimum estimated separation "
                        f"{pair_min_distance[pair_key]:.2f} m, "
                        f"maximum proximity score "
                        f"{pair_max_risk[pair_key]:.0f}/100, "
                        f"level {pair_level_at_max[pair_key]}\n"
                    )

            log_file.write(f"\nFrames processed: {frame_number}\n")
            log_file.write(f"Unique tracked vehicles logged: {len(logged_vehicles)}\n")
            log_file.write(f"Unique interacting pairs: {len(pair_max_risk)}\n")

    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    print("\nTraffic Minds processing complete.")
    print(f"Annotated video: {OUTPUT_VIDEO}")
    print(f"Traffic log: {TRAFFIC_LOG}")


if __name__ == "__main__":
    main()
