import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api import db


def make():
    d = tempfile.mkdtemp()
    return db.init_db(os.path.join(d, "t.db"))


def test_run_and_potholes_roundtrip():
    conn = make()
    rid = db.create_run(conn, "clip1", "video", source="clip1.mp4", model="best.pt")
    n = db.add_potholes(conn, rid, [
        dict(track_id=1, severity="red", confidence=0.9, area_ratio=0.2, rho=0.07, first_frame=3, last_frame=40, n_frames=30, persistence=0.8, lat=28.6, lon=77.2),
        dict(track_id=2, severity="green", confidence=0.6, area_ratio=0.01),
        dict(track_id=3, severity="red", confidence=0.7, area_ratio=0.12),
    ])
    assert n == 3
    db.finish_run(conn, rid, n_frames=120, fps=24.5)
    assert db.get_run(conn, rid)["status"] == "done"
    assert len(db.list_potholes(conn, run_id=rid)) == 3
    assert [p["track_id"] for p in db.list_potholes(conn, severity="red")] == [1, 3]
    assert [p["track_id"] for p in db.list_potholes(conn, min_conf=0.65)] == [1, 3]
    s = db.run_summary(conn, rid)
    assert s["potholes"] == 3 and s["by_severity"] == {"red": 2, "green": 1}
    csv_text = db.potholes_csv(conn, rid)
    assert csv_text.splitlines()[0].startswith("id,run_id,track_id") and len(csv_text.splitlines()) == 4


def test_cascade_delete():
    conn = make()
    rid = db.create_run(conn, "a", "image")
    db.add_potholes(conn, rid, [dict(severity="green")])
    conn.execute("DELETE FROM runs WHERE id=?", (rid,)); conn.commit()
    assert db.list_potholes(conn) == []


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
