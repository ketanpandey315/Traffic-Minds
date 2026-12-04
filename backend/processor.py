import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Project root is the parent of the backend folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26m.pt"

CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
CLASS_HEIGHTS = {
    0: 1.7,
    1: 1.0,
    2: 1.5,
    3: 1.1,
    5: 3.2,
    7: 3.5,
}
CLASSES_TO_DETECT = list(CLASS_NAMES.keys())

INTERACTION_DISTANCE_M = 10.0
HIGH_RISK_DISTANCE_M = 2.5
MEDIUM_RISK_DISTANCE_M = 5.0

LANDSCAPE_WIDTH = 1920
LANDSCAPE_HEIGHT = 1080


def risk_from_distance(distance_m):
    """Proximity score and label; this is not a collision probability."""
    score = max(0.0, min(100.0, 100.0 - (distance_m * 10.0)))
    if distance_m <= HIGH_RISK_DISTANCE_M:
        return score, "HIGH", (0, 0, 255)
    if distance_m <= MEDIUM_RISK_DISTANCE_M:
        return score, "MEDIUM", (0, 255, 255)
    return score, "LOW", (0, 255, 0)


def _draw_dashboard_frame(
    annotated, width, height, frame_number, objects, risk_pairs,
    high_count, medium_count, low_count, interaction_history
):
    canvas = np.zeros((LANDSCAPE_HEIGHT, LANDSCAPE_WIDTH, 3), dtype=np.uint8)
    canvas[:] = (22, 25, 31)

    cv2.rectangle(canvas, (0, 0), (LANDSCAPE_WIDTH, 92), (32, 38, 48), -1)
    cv2.putText(canvas, "TRAFFIC MINDS", (48, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "AI-BASED TRAFFIC RISK DETECTION AND ANALYSIS",
                (470, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (190, 205, 220), 1, cv2.LINE_AA)

    video_x, video_y = 40, 125
    video_area_w, video_area_h = 700, 900
    fit_scale = min(video_area_w / width, video_area_h / height)
    fitted_w = max(1, int(width * fit_scale))
    fitted_h = max(1, int(height * fit_scale))
    fitted_frame = cv2.resize(annotated, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA)
    paste_x = video_x + (video_area_w - fitted_w) // 2
    paste_y = video_y + (video_area_h - fitted_h) // 2
    canvas[paste_y:paste_y + fitted_h, paste_x:paste_x + fitted_w] = fitted_frame

    cv2.rectangle(canvas, (video_x - 2, video_y - 2),
                  (video_x + video_area_w + 2, video_y + video_area_h + 2),
                  (100, 115, 135), 2)

    panel_x, panel_y = 790, 125
    panel_w, panel_h = 1085, 900
    cv2.rectangle(canvas, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h), (35, 40, 49), -1)
    cv2.putText(canvas, "LIVE TRAFFIC OVERVIEW", (panel_x + 40, panel_y + 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    metrics = [
        ("VEHICLES DETECTED", str(len(objects))),
        ("CLOSE INTERACTIONS", str(len(risk_pairs))),
        ("FRAMES PROCESSED", str(frame_number)),
    ]
    metric_y, metric_w = panel_y + 125, 310
    for metric_index, (label, value) in enumerate(metrics):
        mx = panel_x + 35 + metric_index * 345
        cv2.rectangle(canvas, (mx, metric_y), (mx + metric_w, metric_y + 125), (52, 60, 72), -1)
        cv2.putText(canvas, label, (mx + 18, metric_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 205, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, value, (mx + 18, metric_y + 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 2, cv2.LINE_AA)

    risk_y = metric_y + 190
    cv2.putText(canvas, "PROXIMITY RISK LEVELS", (panel_x + 40, risk_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    risk_items = [
        ("HIGH", high_count, (40, 40, 235)),
        ("MEDIUM", medium_count, (0, 210, 255)),
        ("LOW", low_count, (50, 190, 70)),
    ]
    for risk_index, (risk_label, risk_value, risk_color) in enumerate(risk_items):
        ry = risk_y + 45 + risk_index * 82
        cv2.rectangle(canvas, (panel_x + 40, ry - 28), (panel_x + 75, ry + 7), risk_color, -1)
        cv2.putText(canvas, risk_label, (panel_x + 100, ry),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(risk_value), (panel_x + 340, ry + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    chart_x, chart_y = panel_x + 520, risk_y + 25
    chart_w, chart_h = 510, 300
    cv2.putText(canvas, "INTERACTION HISTORY (LAST 100 FRAMES)",
                (chart_x, chart_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (210, 220, 230), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (chart_x, chart_y + 20),
                  (chart_x + chart_w, chart_y + chart_h + 20), (25, 30, 38), 1)
    if len(interaction_history) > 1:
        max_value = max(1, max(interaction_history))
        points = []
        for index, value in enumerate(interaction_history):
            px = chart_x + int(index * chart_w / max(1, len(interaction_history) - 1))
            py = chart_y + 20 + chart_h - int(value / max_value * (chart_h - 12))
            points.append((px, py))
        for index in range(1, len(points)):
            cv2.line(canvas, points[index - 1], points[index], (255, 180, 35), 3, cv2.LINE_AA)

    note_y = panel_y + panel_h - 105
    cv2.putText(canvas, "Risk is a proximity-based estimate, not a confirmed collision prediction.",
                (panel_x + 40, note_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (190, 200, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Speed and distance are approximate; camera calibration is required for field accuracy.",
                (panel_x + 40, note_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (160, 175, 190), 1, cv2.LINE_AA)
    return canvas


def process_video(input_video, output_video, traffic_log, on_frame=None):
    """
    Process one uploaded video with the project's existing YOLO + ByteTrack
    and proximity-risk logic. No desktop OpenCV window is opened, so this
    function can run from a web API.
    """
    input_video = Path(input_video)
    output_video = Path(output_video)
    traffic_log = Path(traffic_log)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO model not found at {MODEL_PATH}. Keep yolo26m.pt in the project's models folder."
        )
    if not input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    traffic_log.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(MODEL_PATH))
    model.to(device)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read the input video's frame dimensions.")
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        str(output_video), fourcc, fps, (LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT)
    )
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    previous_centers = {}
    vehicle_speed = {}
    seen_vehicles = {}
    logged_vehicles = set()
    pair_max_risk = {}
    pair_min_distance = {}
    pair_level_at_max = {}
    interaction_history = []
    frame_series = []
    total_interaction_events = 0
    frame_number = 0
    speed_samples = []

    try:
        with open(traffic_log, "w", encoding="utf-8") as log_file:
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

                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=CLASSES_TO_DETECT,
                    conf=0.4,
                    verbose=False,
                    device=device,
                )
                result = results[0]
                annotated = result.plot(line_width=1, font_size=0.5)
                objects = []

                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.detach().cpu().numpy()
                    ids = result.boxes.id.int().detach().cpu().tolist()
                    classes = result.boxes.cls.int().detach().cpu().tolist()

                    for box, track_id, class_id in zip(boxes, ids, classes):
                        x1, y1, x2, y2 = box
                        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        assumed_height = CLASS_HEIGHTS.get(class_id, 1.6)
                        box_height = max(0.0, float(y2 - y1))
                        pixels_per_meter = (
                            box_height / assumed_height if assumed_height > 0 else 0.0
                        )

                        if track_id in previous_centers and pixels_per_meter > 0:
                            px, py = previous_centers[track_id]
                            pixel_distance = math.hypot(cx - px, cy - py)
                            distance_m = pixel_distance / pixels_per_meter
                            speed_kmh = distance_m * fps * 3.6
                            vehicle_speed[track_id] = speed_kmh
                            speed_samples.append(speed_kmh)

                        previous_centers[track_id] = (cx, cy)
                        speed = vehicle_speed.get(track_id, 0.0)
                        seen_vehicles[int(track_id)] = int(class_id)

                        speed_text = f"{speed:.1f} km/h"
                        text_pos = (int(x1) + 4, max(18, min(height - 8, int(y2) - 8)))
                        cv2.putText(annotated, speed_text, text_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                        cv2.putText(annotated, speed_text, text_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                        objects.append({
                            "id": int(track_id),
                            "class": int(class_id),
                            "center": (cx, cy),
                            "ppm": pixels_per_meter,
                        })

                        if speed > 0 and track_id not in logged_vehicles:
                            log_file.write(
                                f"ID: {track_id}, Class: {CLASS_NAMES.get(class_id, 'unknown')}, "
                                f"Approx. speed: {speed:.1f} km/h\n"
                            )
                            logged_vehicles.add(track_id)

                risk_pairs = []
                vehicle_max_risk = {obj["id"]: 0.0 for obj in objects}

                for i in range(len(objects)):
                    for j in range(i + 1, len(objects)):
                        obj1, obj2 = objects[i], objects[j]
                        if obj1["class"] == 0 and obj2["class"] == 0:
                            continue
                        x1, y1 = obj1["center"]
                        x2, y2 = obj2["center"]
                        pixel_distance = math.hypot(x1 - x2, y1 - y2)
                        avg_ppm = (obj1["ppm"] + obj2["ppm"]) / 2.0
                        distance_m = pixel_distance / avg_ppm if avg_ppm > 0 else 999.0

                        if distance_m < INTERACTION_DISTANCE_M:
                            risk_pairs.append((obj1, obj2, distance_m))
                            score, level, color = risk_from_distance(distance_m)
                            vehicle_max_risk[obj1["id"]] = max(vehicle_max_risk[obj1["id"]], score)
                            vehicle_max_risk[obj2["id"]] = max(vehicle_max_risk[obj2["id"]], score)

                            pair_key = tuple(sorted((obj1["id"], obj2["id"])))
                            pair_min_distance[pair_key] = min(
                                distance_m, pair_min_distance.get(pair_key, float("inf"))
                            )
                            if score > pair_max_risk.get(pair_key, -1.0):
                                pair_max_risk[pair_key] = score
                                pair_level_at_max[pair_key] = level

                interaction_history.append(len(risk_pairs))
                total_interaction_events += len(risk_pairs)
                if len(interaction_history) > 100:
                    interaction_history.pop(0)
                frame_series.append({
                    "frame": frame_number,
                    "close_interactions": len(risk_pairs),
                })

                high_count = medium_count = low_count = 0
                for obj1, obj2, distance_m in risk_pairs:
                    score, level, color = risk_from_distance(distance_m)
                    if level == "HIGH":
                        high_count += 1
                    elif level == "MEDIUM":
                        medium_count += 1
                    else:
                        low_count += 1

                    p1, p2 = obj1["center"], obj2["center"]
                    cv2.line(annotated, p1, p2, color, 2)
                    mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                    label = f"{level} ({int(round(score))})"
                    cv2.putText(annotated, label, (mid_x, mid_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                    cv2.putText(annotated, label, (mid_x, mid_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

                canvas = _draw_dashboard_frame(
                    annotated, width, height, frame_number, objects, risk_pairs,
                    high_count, medium_count, low_count, interaction_history
                )
                out.write(canvas)
                if on_frame is not None:
                    live_categories = Counter(
                        CLASS_NAMES.get(class_id, "unknown")
                        for class_id in seen_vehicles.values()
                    )
                    live_risk_counts = Counter(
                        risk_from_distance(distance_m)[1]
                        for _, _, distance_m in risk_pairs
                    )
                    live_snapshot = {
                        "frames_processed": frame_number,
                        "unique_vehicles": len(seen_vehicles),
                        "close_interaction_events": total_interaction_events,
                        "vehicle_categories": dict(live_categories),
                        "risk_levels": {
                            "HIGH": int(live_risk_counts.get("HIGH", 0)),
                            "MEDIUM": int(live_risk_counts.get("MEDIUM", 0)),
                            "LOW": int(live_risk_counts.get("LOW", 0)),
                        },
                        "average_approx_speed_kmh": (
                            round(sum(speed_samples) / len(speed_samples), 1)
                            if speed_samples else 0
                        ),
                        "interaction_history": list(interaction_history),
                        "frame_series": list(frame_series),
                    }
                    on_frame(canvas, live_snapshot)

    finally:
        cap.release()
        out.release()

    category_counts = Counter(CLASS_NAMES.get(class_id, "unknown")
                               for class_id in seen_vehicles.values())
    pair_level_counts = Counter(pair_level_at_max.values())

    return {
        "device": device.upper(),
        "frames_processed": frame_number,
        "unique_vehicles": len(seen_vehicles),
        "vehicle_categories": dict(category_counts),
        "close_interaction_events": total_interaction_events,
        "unique_interacting_pairs": len(pair_max_risk),
        "risk_levels": {
            "HIGH": int(pair_level_counts.get("HIGH", 0)),
            "MEDIUM": int(pair_level_counts.get("MEDIUM", 0)),
            "LOW": int(pair_level_counts.get("LOW", 0)),
        },
        "average_approx_speed_kmh": (
            round(sum(speed_samples) / len(speed_samples), 1) if speed_samples else 0
        ),
        "interaction_history": interaction_history,
        "frame_series": frame_series,
        "interacting_pairs": [
            {
                "vehicle_1": int(pair[0]),
                "vehicle_2": int(pair[1]),
                "minimum_estimated_distance_m": round(pair_min_distance[pair], 2),
                "maximum_proximity_score": round(pair_max_risk[pair], 1),
                "risk_level": pair_level_at_max[pair],
            }
            for pair in sorted(pair_max_risk)
        ],
        "annotated_video": output_video.name,
        "traffic_log": traffic_log.name,
        "risk_note": (
            "Risk is a proximity-based estimate, not a confirmed collision prediction. "
            "Speed and distance are approximate and require camera calibration."
        ),
    }
