# YOLO Model Weights

Traffic Minds uses Ultralytics YOLO26 for vehicle detection
and tracking.

## Required Model

- Model: YOLO26 Medium
- Filename: yolo26m.pt
- Location: models/yolo26m.pt

## Download Instructions

After installing the Python dependencies, run the following
command from the project root directory:

```powershell
.\venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('models/yolo26m.pt')"
```

An internet connection is required for the initial download.

## Alternative Models

| Model | Recommended Usage |
|-------|-------------------|
| YOLO26n | Faster CPU inference |
| YOLO26s | Balanced speed and accuracy |
| YOLO26m | Higher detection accuracy |

Alternative models require updating the model path in
the source code.

## Official Source

https://github.com/ultralytics/ultralytics

Model weights are excluded from this repository to keep
the repository lightweight and avoid redistributing
third-party model files.