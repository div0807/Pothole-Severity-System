"""
FastAPI service for the pothole system.

  pip install fastapi "uvicorn[standard]" python-multipart
  set POTHOLE_WEIGHTS=runs/seg/ft-pothrgbd-s0/weights/best.pt        (Windows; use export on Linux/macOS)
  uvicorn api.main:app --reload --port 8000
  -> interactive docs at http://localhost:8000/docs

Endpoints
  GET  /health
  POST /analyze/image            multipart file (+ conf)        -> detections + severity, stored in the DB
  POST /analyze/video            multipart file (+ depth, ...)  -> run id; processing continues in the background
  GET  /runs, /runs/{id}, /runs/{id}/summary
  GET  /potholes?run_id=&severity=&min_conf=&limit=&offset=,  /potholes/{id}
  GET  /export/potholes.csv?run_id=
"""
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from . import db, service
from .schemas import ImageResult, PotholeOut, RunOut, VideoJob

DB_PATH = os.environ.get("POTHOLE_DB", "data/potholes.db")
UPLOAD_DIR = Path(os.environ.get("POTHOLE_UPLOADS", "data/uploads"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db(DB_PATH).close()
    yield


app = FastAPI(title="Pothole Severity API", version="0.1.0", lifespan=lifespan)


def get_conn():
    conn = db.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": service.model_loaded(), "weights": service.WEIGHTS}


@app.post("/analyze/image", response_model=ImageResult)
async def analyze_image(file: UploadFile = File(...), conf: float = Form(0.45), view: str = Form("road"),
                        conn=Depends(get_conn)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if view not in ("road", "closeup"):
        raise HTTPException(400, "view must be 'road' or 'closeup'")
    try:
        result = service.analyze_image(data, conf=conf, view=view)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:  # unreadable image etc.
        raise HTTPException(400, f"could not analyse image: {e}")
    saved = UPLOAD_DIR / f"{int(time.time() * 1000)}_{Path(file.filename or 'image').name}"
    saved.write_bytes(data)
    run_id = db.create_run(conn, Path(file.filename or "image").name, "image", source=str(saved), model=service.WEIGHTS)
    pothole_rows = [dict(class_name=d["class_name"], severity=d["severity"], confidence=d["confidence"], area_ratio=d["area_ratio"],
                         rho=d["rho"], image_path=str(saved)) for d in result["detections"] if d["severity"] != "n/a"]
    db.add_potholes(conn, run_id, pothole_rows)
    db.finish_run(conn, run_id, n_frames=1)
    return {"run_id": run_id, "width": result["width"], "height": result["height"],
            "detections": result["detections"], "summary": db.run_summary(conn, run_id)}


def _video_task(path: str, run_id: int, depth: bool, conf: float, min_hits: int):
    conn = db.connect(DB_PATH)
    try:
        service.process_video(path, run_id, DB_PATH, depth=depth, conf=conf, min_hits=min_hits)
    except Exception as e:  # keep the failure visible in the run record
        conn.execute("UPDATE runs SET status='failed', notes=?, finished_at=? WHERE id=?", (str(e)[:500], time.time(), run_id))
        conn.commit()
    finally:
        conn.close()
        Path(path).unlink(missing_ok=True)   # privacy and disk space: results/ keeps the annotated video and tracks


@app.post("/analyze/video", response_model=VideoJob)
async def analyze_video(background: BackgroundTasks, file: UploadFile = File(...), depth: bool = Form(False),
                        conf: float = Form(0.25), min_hits: int = Form(3), conn=Depends(get_conn)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(400, "unsupported video type (use mp4, avi, mov or mkv)")
    saved = UPLOAD_DIR / f"{int(time.time() * 1000)}_{Path(file.filename).name}"
    with open(saved, "wb") as f:
        shutil.copyfileobj(file.file, f)
    run_id = db.create_run(conn, Path(file.filename).name, "video", source=str(saved), model=service.WEIGHTS)
    background.add_task(_video_task, str(saved), run_id, depth, conf, min_hits)
    return {"run_id": run_id, "status": "running"}


@app.get("/runs", response_model=List[RunOut])
def runs(conn=Depends(get_conn)):
    return db.list_runs(conn)


@app.get("/runs/{run_id}", response_model=RunOut)
def run(run_id: int, conn=Depends(get_conn)):
    r = db.get_run(conn, run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return r


@app.get("/runs/{run_id}/summary")
def run_summary(run_id: int, conn=Depends(get_conn)):
    if not db.get_run(conn, run_id):
        raise HTTPException(404, "run not found")
    return db.run_summary(conn, run_id)


@app.get("/potholes", response_model=List[PotholeOut])
def potholes(run_id: Optional[int] = None, severity: Optional[str] = None, min_conf: Optional[float] = None,
             limit: int = 100, offset: int = 0, conn=Depends(get_conn)):
    return db.list_potholes(conn, run_id=run_id, severity=severity, min_conf=min_conf, limit=limit, offset=offset)


@app.get("/potholes/{pothole_id}", response_model=PotholeOut)
def pothole(pothole_id: int, conn=Depends(get_conn)):
    p = db.get_pothole(conn, pothole_id)
    if not p:
        raise HTTPException(404, "pothole not found")
    return p


@app.get("/export/potholes.csv", response_class=PlainTextResponse)
def export_csv(run_id: Optional[int] = None, conn=Depends(get_conn)):
    return PlainTextResponse(db.potholes_csv(conn, run_id=run_id), media_type="text/csv")
