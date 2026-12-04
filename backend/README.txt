TRAFFIC MINDS - FastAPI backend starter

IMPORTANT:
- This backend is based on the uploaded main.py logic.
- It does NOT overwrite or modify your existing main.py.
- It expects the existing model at ../models/yolo26m.pt.
- It keeps the current YOLO class list, ByteTrack tracker, proximity thresholds,
  approximate speed method, and landscape 1920x1080 annotated output.
- The browser/API processing path does not open cv2.imshow windows.

COPY:
1. Copy the `backend` folder into your existing TrafficVision-AI project root.
2. Keep the existing `models/yolo26m.pt` file in place.

INSTALL (from your existing project root, with venv active):
    python -m pip install fastapi "uvicorn[standard]" python-multipart

RUN (from project root):
    python -m uvicorn backend.api:app --reload

API checks:
    http://127.0.0.1:8000/api/health
    http://127.0.0.1:8000/docs

React dev server:
    http://localhost:5173

NOTE:
- This is the backend foundation. The React app still needs a small integration
  change to POST the selected file to /api/analyze and render the returned metrics.
- Processing is synchronous per upload: the API responds after the full video
  has been processed. A progress endpoint/live frame streaming is not included yet.
- Speed and distance remain approximate as in the original implementation.
- Test with a short video first. The full YOLO26m model may take time on CPU.
