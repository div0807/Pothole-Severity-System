"""
Pothole Severity System: Streamlit app (replaces the old box-only app; keep that as app_old.py).

  streamlit run app.py

Tabs
  Image    upload a road photo -> pothole masks, per-pothole risk (green / yellow / red), coverage, optional depth view
  Video    upload a road video -> tracked potholes (each counted once), tracks table, annotated video, saved to history
  History  every saved run from the SQLite database (the same file the API uses), charts, map, CSV export

Risk colours come from severity.classify_severity (mask/box area) and are a heuristic, NOT a certified road-safety
assessment. The depth residual is experimental and not validated.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import app_logic as L
import video_track
from api import db

st.set_page_config(page_title="Pothole Severity System", page_icon="🚧", layout="wide")
st.title("🚧 Pothole Detection, Segmentation & Risk Indicator")
st.caption("Prototype for coursework. Risk is an estimate from each pothole's size, position, darkness and texture in the image "
           "(or measured depth when a depth map is uploaded). It is not a certified safety assessment. Always judge the road yourself.")

# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Model")
weights = st.sidebar.text_input("Weights (.pt)", L.find_default_weights(".") or "runs/segment/runs/seg/seg-n-s0/weights/best.pt")
conf = st.sidebar.slider("Image: detection confidence threshold", 0.05, 0.90, 0.45, 0.05,
                         help="0.45 gave the best pothole F1 on the validation images.")
db_path = st.sidebar.text_input("History database", "data/potholes.db")

st.sidebar.header("Video settings")
tracker = st.sidebar.selectbox("Tracker", ["botsort.yaml", "bytetrack.yaml"], help="BoT-SORT compensates for camera motion; ByteTrack is faster.")
video_conf = st.sidebar.slider("Video: detection confidence threshold", 0.05, 0.90, 0.25, 0.05,
                               help="Kept low on purpose: the tracker and the persistence filter remove false alarms.")
min_hits = st.sidebar.slider("Minimum sightings to confirm a pothole", 1, 6, 3)
area_stat = st.sidebar.selectbox("Area used for risk", ["max", "median"], help="max = size at closest approach")
depth_video = st.sidebar.checkbox("Compute depth residual (slower, experimental)", value=False)
roi_text = st.sidebar.text_input("Road region x0,y0,x1,y1 (optional)", "", help="Fractions of the frame, e.g. 0,0.2,0.58,1 to leave out a wheel.")

st.sidebar.header("Image settings")
VIEWS = {"Road-level photo (dashcam or handheld, a few metres away)": "road",
         "Close-up, camera pointing down (under about 1.5 m)": "closeup"}
view_label = st.sidebar.radio("Camera view", list(VIEWS), index=0,
                              help="A pothole fills much more of a close-up photo, so close-ups use their own size thresholds "
                                   "(calibrated on PothRGBD against severity measured from real depth).")
view = VIEWS[view_label]
depth_image = st.sidebar.checkbox("Show depth map + depth residual (experimental)", value=False)
save_history = st.sidebar.checkbox("Save image results to history", value=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource(show_spinner="Loading the depth model (first time downloads about 100 MB)...")
def load_depth():
    import torch
    return video_track.DepthRunner("cuda" if torch.cuda.is_available() else "cpu")


def need_weights():
    if not Path(weights).exists():
        st.error(f"Model weights not found: {weights}")
        st.info("Train a model with train_seg.py, or change the path in the sidebar.")
        return False
    return True


tab_img, tab_vid, tab_hist = st.tabs(["📷 Image", "🎥 Video", "🗂 History"])

# ----------------------------------------------------------------------------- image tab
with tab_img:
    up = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "bmp"], key="img")
    with st.expander("Optional: depth map for measured severity (RGB-D camera, e.g. PothRGBD)"):
        dep_up = st.file_uploader("Depth map aligned with the image (.npy, millimetres)", type=["npy"], key="depth_npy")
        focal = st.number_input("Camera focal length (pixels)", 100.0, 3000.0, 615.0, 5.0,
                                help="615 px is typical for an Intel RealSense D415 at 640x480.")
    if up is None:
        st.info("Upload a road image to detect potholes and see the estimated risk of each one.")
    elif need_weights():
        image = Image.open(up).convert("RGB")
        arr = np.array(image)
        w, h = image.size
        model = load_model(weights)
        r = model.predict(arr, conf=conf, imgsz=640, verbose=False)[0]
        dets = L.detections_from_result(r, model.names, w, h, view=view)
        n_measured = 0
        if dep_up is not None:
            try:
                zmm = np.load(dep_up, allow_pickle=False)          # never unpickle uploaded files
                if zmm.ndim != 2 or zmm.shape != (h, w):
                    st.warning(f"Depth map is {zmm.shape}, image is {(h, w)}: they must be aligned, so the depth was ignored.")
                else:
                    n_measured = L.apply_depth_measurements(dets, zmm.astype(float), focal)
            except Exception as e:
                st.warning(f"Could not read the depth map: {e}")
        dmap = None
        if depth_image and any(d["severity"] != "n/a" for d in dets):
            dmap = load_depth()(arr[:, :, ::-1])            # DepthRunner expects BGR
            L.add_depth_residual(dets, dmap)
        summ = L.summarize(dets, w, h)

        c1, c2 = st.columns(2)
        c1.subheader("Input image"); c1.image(image, use_container_width=True)
        c2.subheader("Detections"); c2.image(L.draw_detections(arr, dets), use_container_width=True)

        m = st.columns(5)
        m[0].metric("Potholes", summ["potholes"])
        for col, key in zip(m[1:4], ["red", "yellow", "green"]):
            col.metric(f"{L.SEV_EMOJI[key]} {key}", summ["by_severity"].get(key, 0))
        m[4].metric("Image covered by potholes", f"{summ['coverage_pct']}%")
        if not dets:
            st.warning("Nothing detected. This does not guarantee the road is free of potholes.")
        else:
            st.dataframe(pd.DataFrame(L.detection_rows(dets)), use_container_width=True, hide_index=True)
            if n_measured:
                st.caption(f"{n_measured} pothole(s) measured from the depth map; their colour is the ASTM D6433 severity from "
                           "measured depth and diameter. Other potholes use the size rule for the selected camera view.")
            else:
                st.caption(f"Risk colour from the pothole's share of the image, using the thresholds for: {view_label}.")
            others = {k: v for k, v in summ["by_class"].items() if "pothole" not in k.lower()}
            if others:
                st.caption("Other objects found (not rated): " + ", ".join(f"{k} x{v}" for k, v in others.items()))
        if dmap is not None:
            st.subheader("Depth map (relative, experimental)")
            st.image(L.depth_colormap(dmap), use_container_width=True)
            st.caption("Relative depth has no real-world scale. The depth residual is a unit-less score, not centimetres, and it "
                       "did not beat box area in our own labelled test.")

        key = f"saved::{up.name}::{up.size}::{conf}::{weights}"
        if save_history and dets and key not in st.session_state:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = db.init_db(db_path)
            rid = db.create_run(conn, up.name, "image", source=up.name, model=weights)
            db.add_potholes(conn, rid, [dict(class_name=d["class_name"], severity=d["severity"], confidence=d["confidence"],
                                             area_ratio=d["area_ratio"], rho=d["rho"]) for d in dets if d["severity"] != "n/a"])
            db.finish_run(conn, rid, n_frames=1)
            conn.close()
            st.session_state[key] = rid
            st.toast(f"Saved to history (run {rid})")

# ----------------------------------------------------------------------------- video tab
with tab_vid:
    vid = st.file_uploader("Upload a road video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    run_clicked = st.button("Analyse video", type="primary", disabled=vid is None)
    if run_clicked and vid is not None and need_weights():
        up_dir = Path("data/uploads"); up_dir.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        src = up_dir / f"{stamp}_{Path(vid.name).name}"
        src.write_bytes(vid.getbuffer())
        out_dir = Path("results/video") / f"app_{stamp}"
        args = argparse.Namespace(
            weights=weights, source=str(src), out=str(out_dir), conf=video_conf, imgsz=640, device=None, tracker=tracker,
            min_hits=min_hits, min_persistence=0.4, top_k=5, depth=depth_video, depth_every=5, horizon=None,
            area_stat=area_stat, roi=(roi_text.strip() or None), max_area=0.45, strong_conf=1.1, rho_yellow=None, rho_red=None,
            gps_csv=None, db=db_path, run_name=Path(vid.name).stem, max_frames=0, write_video=True, run_id=None)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            with st.spinner("Detecting and tracking potholes... this can take a minute or more"):
                summary = video_track.process(args)
            st.session_state["last_video"] = {"summary": summary, "out_dir": str(out_dir), "stem": src.stem}
        except Exception as e:
            st.error(f"Video analysis failed: {e}")
        finally:
            src.unlink(missing_ok=True)      # privacy and disk space: the annotated copy in results/ is kept instead

    lv = st.session_state.get("last_video")
    if lv:
        s = lv["summary"]; out_dir = Path(lv["out_dir"]); stem = lv["stem"]
        st.success("Analysis finished and saved to the history database.")
        m = st.columns(5)
        m[0].metric("Potholes confirmed", s["potholes_confirmed"])
        m[1].metric("Filtered as unstable", s["dropped_by_persistence_filter"])
        for col, key in zip(m[2:4], ["red", "yellow"]):
            col.metric(f"{L.SEV_EMOJI[key]} {key}", s["by_severity"].get(key, 0))
        m[4].metric("Processing speed", f"{s['processing_fps']} FPS")
        tracks_csv = out_dir / f"{stem}_tracks.csv"
        if tracks_csv.exists():
            df = pd.read_csv(tracks_csv)
            show = df[df["confirmed"] == True] if "confirmed" in df else df  # noqa: E712
            keep = [c for c in ["track_id", "class_name", "first_frame", "last_frame", "n_frames", "persistence", "mean_conf",
                                "area_ratio_median", "area_ratio_max", "rho_median", "severity"] if c in show.columns]
            st.subheader("Confirmed potholes (each counted once)")
            st.dataframe(show[keep], use_container_width=True, hide_index=True)
            st.download_button("Download tracks (CSV)", tracks_csv.read_bytes(), file_name=tracks_csv.name, mime="text/csv")
        tracked = out_dir / f"{stem}_tracked.mp4"
        if tracked.exists():
            pk = f"playable::{tracked}"
            if pk not in st.session_state:
                with st.spinner("Preparing the video for the browser..."):
                    st.session_state[pk] = L.make_browser_playable(tracked)
            st.subheader("Annotated video")
            st.video(Path(st.session_state[pk]).read_bytes())
            st.caption("If the video does not play, `pip install imageio-ffmpeg` and re-run, or download it below.")
            st.download_button("Download annotated video", tracked.read_bytes(), file_name=tracked.name, mime="video/mp4")
        st.caption("Risk uses the pothole's size in the frame, which grows as the camera approaches. Treat it as a rough indicator.")
    elif vid is None:
        st.info("Upload a road video, then click Analyse video.")

# ----------------------------------------------------------------------------- history tab
with tab_hist:
    if not Path(db_path).exists():
        st.info("No history yet. Analyse an image or a video and it will appear here.")
    else:
        conn = db.init_db(db_path)
        runs = db.list_runs(conn)
        if not runs:
            st.info("The database is empty.")
        else:
            rdf = pd.DataFrame(runs)
            rdf["created"] = pd.to_datetime(rdf["created_at"], unit="s").dt.strftime("%Y-%m-%d %H:%M")
            st.subheader("Runs")
            st.dataframe(rdf[["id", "name", "kind", "status", "created", "n_frames", "fps"]], use_container_width=True, hide_index=True)
            options = ["All runs"] + [f"{r['id']}: {r['name']} ({r['kind']})" for r in runs]
            choice = st.selectbox("Show potholes from", options)
            run_id = None if choice == "All runs" else int(choice.split(":")[0])
            pot = pd.DataFrame(db.list_potholes(conn, run_id=run_id, limit=100000))
            if pot.empty:
                st.info("No potholes stored for this selection.")
            else:
                a, b = st.columns([1, 2])
                a.metric("Potholes stored", len(pot))
                a.bar_chart(pot["severity"].value_counts())
                b.dataframe(pot.drop(columns=["created_at"]), use_container_width=True, hide_index=True)
                if pot[["lat", "lon"]].dropna().shape[0]:
                    st.subheader("Map")
                    st.map(pot[["lat", "lon"]].dropna())
                st.download_button("Download as CSV", db.potholes_csv(conn, run_id=run_id).encode("utf-8"),
                                   file_name="potholes.csv", mime="text/csv")
        conn.close()
