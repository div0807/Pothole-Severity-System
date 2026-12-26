"""API tests (need: pip install fastapi httpx python-multipart pytest). Skipped automatically if FastAPI is missing.
Run:  python -m pytest tests -q"""
import importlib.util, io, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

HAVE = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "multipart"))


def _client():
    from fastapi.testclient import TestClient
    tmp = tempfile.mkdtemp()
    os.environ["POTHOLE_DB"] = os.path.join(tmp, "t.db")
    os.environ["POTHOLE_UPLOADS"] = os.path.join(tmp, "up")
    import importlib
    from api import main
    importlib.reload(main)
    fake = {"width": 64, "height": 64, "detections": [
        {"class_name": "Pothole", "confidence": 0.9, "bbox": [1, 1, 30, 30], "area_ratio": 0.3, "severity": "red", "rho": None},
        {"class_name": "Pothole", "confidence": 0.6, "bbox": [40, 40, 50, 50], "area_ratio": 0.02, "severity": "green", "rho": None},
        {"class_name": "Manhole", "confidence": 0.7, "bbox": [5, 5, 9, 9], "area_ratio": 0.01, "severity": "n/a", "rho": None}]}
    main.service.analyze_image = lambda data, conf=0.45, imgsz=640, view="road": fake
    return TestClient(main.app), main


def test_image_flow():
    if not HAVE:
        print("skipped (fastapi/httpx/python-multipart not installed)"); return
    from PIL import Image
    client, main = _client()
    with client:                                   # runs the lifespan (creates the DB)
        assert client.get("/health").json()["status"] == "ok"
        buf = io.BytesIO(); Image.new("RGB", (64, 64), (90, 90, 90)).save(buf, "PNG")
        r = client.post("/analyze/image", files={"file": ("road.png", buf.getvalue(), "image/png")}, data={"conf": "0.25"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["detections"]) == 3 and body["summary"]["potholes"] == 2       # manhole is not stored as a pothole
        assert body["summary"]["by_severity"] == {"red": 1, "green": 1}
        rid = body["run_id"]
        assert len(client.get("/potholes", params={"run_id": rid, "severity": "red"}).json()) == 1
        assert client.get(f"/runs/{rid}/summary").json()["potholes"] == 2
        assert client.get("/runs/999").status_code == 404
        csv_text = client.get("/export/potholes.csv", params={"run_id": rid}).text
        assert csv_text.startswith("id,run_id,track_id") and len(csv_text.strip().splitlines()) == 3


if __name__ == "__main__":
    test_image_flow(); print("done")
