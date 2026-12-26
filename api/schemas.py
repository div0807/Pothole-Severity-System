from typing import Dict, List, Optional

from pydantic import BaseModel


class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]                 # x1, y1, x2, y2 in pixels
    area_ratio: float                 # mask (or box) area / image area
    severity: str                     # green | yellow | red | gray | n/a
    rho: Optional[float] = None


class ImageResult(BaseModel):
    run_id: int
    width: int
    height: int
    detections: List[Detection]
    summary: Dict


class VideoJob(BaseModel):
    run_id: int
    status: str


class RunOut(BaseModel):
    id: int
    name: str
    kind: str
    source: Optional[str] = None
    model: Optional[str] = None
    status: str
    created_at: float
    finished_at: Optional[float] = None
    n_frames: Optional[int] = None
    fps: Optional[float] = None


class PotholeOut(BaseModel):
    id: int
    run_id: int
    track_id: Optional[int] = None
    class_name: str
    severity: str
    confidence: Optional[float] = None
    area_ratio: Optional[float] = None
    rho: Optional[float] = None
    first_frame: Optional[int] = None
    last_frame: Optional[int] = None
    n_frames: Optional[int] = None
    persistence: Optional[float] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    image_path: Optional[str] = None
    created_at: float
