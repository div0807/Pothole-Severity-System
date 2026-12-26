"""SQLite storage for analysis runs and the potholes found in them (standard library only)."""
import csv
import io
import sqlite3
import time
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('image', 'video')),
    source      TEXT,
    model       TEXT,
    status      TEXT NOT NULL DEFAULT 'running',
    created_at  REAL NOT NULL,
    finished_at REAL,
    n_frames    INTEGER,
    fps         REAL,
    notes       TEXT
);
CREATE TABLE IF NOT EXISTS potholes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    track_id     INTEGER,
    class_name   TEXT NOT NULL DEFAULT 'Pothole',
    severity     TEXT NOT NULL,
    confidence   REAL,
    area_ratio   REAL,
    rho          REAL,
    first_frame  INTEGER,
    last_frame   INTEGER,
    n_frames     INTEGER,
    persistence  REAL,
    lat          REAL,
    lon          REAL,
    image_path   TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_potholes_run ON potholes(run_id);
CREATE INDEX IF NOT EXISTS idx_potholes_severity ON potholes(severity);
"""

POTHOLE_FIELDS = ["track_id", "class_name", "severity", "confidence", "area_ratio", "rho", "first_frame",
                  "last_frame", "n_frames", "persistence", "lat", "lon", "image_path"]
SEVERITIES = ("green", "yellow", "red", "gray", "unconfirmed", "unknown")


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: str) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def create_run(conn, name: str, kind: str, source: str = None, model: str = None, notes: str = None) -> int:
    cur = conn.execute("INSERT INTO runs (name, kind, source, model, created_at, notes) VALUES (?,?,?,?,?,?)",
                       (name, kind, source, model, time.time(), notes))
    conn.commit()
    return int(cur.lastrowid)


def finish_run(conn, run_id: int, status: str = "done", n_frames: int = None, fps: float = None):
    conn.execute("UPDATE runs SET status=?, finished_at=?, n_frames=?, fps=? WHERE id=?",
                 (status, time.time(), n_frames, fps, run_id))
    conn.commit()


def add_potholes(conn, run_id: int, rows: List[Dict]) -> int:
    now = time.time()
    for r in rows:
        vals = [r.get(k) for k in POTHOLE_FIELDS]
        if vals[POTHOLE_FIELDS.index("class_name")] is None:
            vals[POTHOLE_FIELDS.index("class_name")] = "Pothole"
        conn.execute(f"INSERT INTO potholes (run_id, {', '.join(POTHOLE_FIELDS)}, created_at) "
                     f"VALUES (?, {', '.join('?' for _ in POTHOLE_FIELDS)}, ?)", [run_id, *vals, now])
    conn.commit()
    return len(rows)


def list_runs(conn) -> List[Dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY id DESC")]


def get_run(conn, run_id: int) -> Optional[Dict]:
    r = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    return dict(r) if r else None


def list_potholes(conn, run_id: int = None, severity: str = None, min_conf: float = None,
                  limit: int = 100, offset: int = 0) -> List[Dict]:
    q, args = "SELECT * FROM potholes WHERE 1=1", []
    if run_id is not None:
        q += " AND run_id=?"; args.append(run_id)
    if severity is not None:
        q += " AND severity=?"; args.append(severity)
    if min_conf is not None:
        q += " AND confidence>=?"; args.append(min_conf)
    q += " ORDER BY id LIMIT ? OFFSET ?"; args += [limit, offset]
    return [dict(r) for r in conn.execute(q, args)]


def get_pothole(conn, pothole_id: int) -> Optional[Dict]:
    r = conn.execute("SELECT * FROM potholes WHERE id=?", (pothole_id,)).fetchone()
    return dict(r) if r else None


def run_summary(conn, run_id: int) -> Dict:
    rows = conn.execute("SELECT severity, COUNT(*) AS n FROM potholes WHERE run_id=? GROUP BY severity", (run_id,)).fetchall()
    by_sev = {r["severity"]: r["n"] for r in rows}
    total = sum(by_sev.values())
    avg_area = conn.execute("SELECT AVG(area_ratio) AS a FROM potholes WHERE run_id=?", (run_id,)).fetchone()["a"]
    return {"run_id": run_id, "potholes": total, "by_severity": by_sev,
            "mean_area_ratio": None if avg_area is None else round(avg_area, 5)}


def potholes_csv(conn, run_id: int = None) -> str:
    rows = list_potholes(conn, run_id=run_id, limit=1_000_000)
    buf = io.StringIO()
    cols = ["id", "run_id"] + POTHOLE_FIELDS + ["created_at"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
