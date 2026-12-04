import uuid
import threading
import queue
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .processor import process_video

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "output"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
JOBS = {}
LIVE_JOBS = {}

app = FastAPI(title="Traffic Minds API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:5174", "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _save_upload(file: UploadFile, job_id: str):
    original_name = Path(file.filename or "traffic_video.mp4").name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Upload MP4, MOV, AVI or MKV.")
    input_path = UPLOAD_DIR / f"{job_id}{extension}"
    with input_path.open("wb") as destination:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            destination.write(chunk)
    return original_name, input_path


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Traffic Minds API"}


@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex
    original_name, input_path = _save_upload(file, job_id)
    output_path = OUTPUT_DIR / f"{job_id}_annotated.mp4"
    log_path = OUTPUT_DIR / f"{job_id}_traffic_log.txt"
    try:
        results = await run_in_threadpool(process_video, input_path, output_path, log_path)
    except Exception as exc:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Video processing failed: {type(exc).__name__}: {exc}") from exc
    result = {
        "job_id": job_id, "source_video": original_name, **results,
        "video_url": f"/api/jobs/{job_id}/video", "log_url": f"/api/jobs/{job_id}/log",
    }
    JOBS[job_id] = {"result": result, "video_path": output_path, "log_path": log_path}
    return result


def _run_live_job(job_id, original_name, input_path, output_path, log_path):
    job = LIVE_JOBS[job_id]
    def publish_frame(frame, snapshot):
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok:
            try:
                job["frames"].put_nowait(encoded.tobytes())
            except queue.Full:
                try:
                    job["frames"].get_nowait()
                except queue.Empty:
                    pass
                try:
                    job["frames"].put_nowait(encoded.tobytes())
                except queue.Full:
                    pass
        job["stats"] = snapshot
    try:
        results = process_video(input_path, output_path, log_path, on_frame=publish_frame)
        result = {
            "job_id": job_id, "source_video": original_name, **results,
            "video_url": f"/api/jobs/{job_id}/video", "log_url": f"/api/jobs/{job_id}/log",
        }
        JOBS[job_id] = {"result": result, "video_path": output_path, "log_path": log_path}
        job["result"] = result
        job["stats"] = result
        job["status"] = "completed"
    except Exception as exc:
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["status"] = "failed"
    finally:
        job["done"] = True


@app.post("/api/live/start")
async def start_live_monitor(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex
    original_name, input_path = _save_upload(file, job_id)
    output_path = OUTPUT_DIR / f"{job_id}_annotated.mp4"
    log_path = OUTPUT_DIR / f"{job_id}_traffic_log.txt"
    LIVE_JOBS[job_id] = {
        "status": "processing", "done": False, "error": None, "result": None,
        "stats": {"frames_processed": 0, "unique_vehicles": 0, "close_interaction_events": 0,
                  "vehicle_categories": {}, "risk_levels": {"HIGH": 0, "MEDIUM": 0, "LOW": 0},
                  "average_approx_speed_kmh": 0, "interaction_history": [], "frame_series": []},
        "frames": queue.Queue(maxsize=3),
        "output_path": output_path,
    }
    worker = threading.Thread(
        target=_run_live_job,
        args=(job_id, original_name, input_path, output_path, log_path),
        daemon=True,
    )
    worker.start()
    return {"job_id": job_id, "source_video": original_name, "status": "processing",
            "stream_url": f"/api/live/{job_id}/stream", "status_url": f"/api/live/{job_id}"}


@app.get("/api/live/{job_id}")
def get_live_status(job_id: str):
    job = LIVE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Live monitor job not found.")
    return {"job_id": job_id, "status": job["status"], "error": job["error"],
            "stats": job["stats"], "result": job["result"]}


@app.get("/api/live/{job_id}/stream")
def stream_live_frames(job_id: str):
    job = LIVE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Live monitor job not found.")
    def frame_generator():
        while True:
            try:
                frame_bytes = job["frames"].get(timeout=1.0)
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            except queue.Empty:
                if job["done"]:
                    break
        
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache", "Pragma": "no-cache"})


@app.get("/api/live/{job_id}/playback")
def loop_annotated_playback(job_id: str):
    job = LIVE_JOBS.get(job_id)
    if not job or job["status"] != "completed" or not job["output_path"].is_file():
        raise HTTPException(status_code=404, detail="Completed annotated playback is not ready.")

    def playback_generator():
        capture = cv2.VideoCapture(str(job["output_path"]))
        if not capture.isOpened():
            return
        fps = capture.get(cv2.CAP_PROP_FPS)
        delay = 1.0 / fps if fps and fps > 0 else 1.0 / 25.0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = capture.read()
                    if not ok:
                        break
                encoded_ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if encoded_ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
                time.sleep(delay)
        finally:
            capture.release()

    return StreamingResponse(playback_generator(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache", "Pragma": "no-cache"})


@app.get("/api/jobs/{job_id}")
def get_job_result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return job["result"]


@app.get("/api/jobs/{job_id}/video")
def get_annotated_video(job_id: str):
    job = JOBS.get(job_id)
    if not job or not job["video_path"].is_file():
        raise HTTPException(status_code=404, detail="Annotated video not found.")
    return FileResponse(job["video_path"], media_type="video/mp4", filename=f"traffic_minds_{job_id}.mp4")


@app.get("/api/jobs/{job_id}/log")
def get_traffic_log(job_id: str):
    job = JOBS.get(job_id)
    if not job or not job["log_path"].is_file():
        raise HTTPException(status_code=404, detail="Traffic log not found.")
    return FileResponse(job["log_path"], media_type="text/plain", filename=f"traffic_minds_{job_id}_log.txt")
