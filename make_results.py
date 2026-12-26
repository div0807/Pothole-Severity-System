"""
One command that measures the project and writes every number to files you can paste into the report.

  python make_results.py
  python make_results.py --video-gt cityRoad_gt.csv=results/video/cityRoad_potHoles-side_tracks.csv
  python make_results.py --skip-model          # only re-use cached things (severity, tracking, dataset, training info)

What it calculates
  1. Model (segmentation) on the CLEAN test split: box and mask mAP@50 / mAP@50-95 (standard protocol), per-class AP,
     precision / recall / F1 at the app's confidence, speed on GPU and CPU.
  2. Severity (green / yellow / red) of the current rule against YOUR labels (severity_eval/): accuracy, macro-F1,
     confusion matrix, ordinal error, plus the hold-out comparison of box area, mask area and the depth variants.
  3. Video tracking: recall, precision, fragmentation and count error against your ground-truth files (every
     --video-gt pair), and a table of all runs found in results/video/*_summary.json.
  4. Dataset statistics (images and instances per split and class, duplicate-check result), training details
     (epochs, batch size, time, best epoch) and the environment (Python, GPU, CPU, library versions).
  5. The automated tests (tests/run_all.py): how many passed.

Where the numbers go (nothing is overwritten except the *_latest files)
  results/metrics/metrics_<date>_<time>.json   everything, machine-readable
  results/metrics/metrics_<date>_<time>.md     tables ready for the report
  results/metrics/latest.json, latest.md       copies of the newest run
  results/metrics/tables/*.csv                 one CSV per table (open in Excel)
Sections whose input files are missing are skipped with a note; the rest still run.
"""
import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tools"))
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LEVELS = ["green", "yellow", "red"]


# ----------------------------------------------------------------------------- small helpers
def read_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def num(x, nd=3):
    return None if x is None else round(float(x), nd)


def fnum(row, key):
    try:
        v = row.get(key)
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


# ----------------------------------------------------------------------------- dataset
def dataset_stats(root, names=None):
    root = Path(root)
    out = {}
    for split in ("train", "valid", "test"):
        img_dir, lbl_dir = root / split / "images", root / split / "labels"
        if not img_dir.is_dir():
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT]
        by_class, empty = {}, 0
        for p in imgs:
            lp = lbl_dir / (p.stem + ".txt")
            lines = [l for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
            if not lines:
                empty += 1
            for l in lines:
                c = int(float(l.split()[0]))
                key = names[c] if names and c < len(names) else str(c)
                by_class[key] = by_class.get(key, 0) + 1
        out[split] = {"images": len(imgs), "images_without_labels": empty,
                      "instances": sum(by_class.values()), "by_class": by_class}
    return out


def clean_split_info(dup_dir):
    dup_dir = Path(dup_dir)
    info = {}
    for s in ("valid", "test"):
        f = dup_dir / f"{s}_clean.txt"
        if f.exists():
            info[f"{s}_clean_images"] = len([l for l in f.read_text().splitlines() if l.strip()])
    f = dup_dir / "summary.txt"
    if f.exists():
        info["duplicate_check_summary"] = f.read_text().strip()
    return info


# ----------------------------------------------------------------------------- training
def training_info(run_dir):
    run_dir = Path(run_dir)
    info = {"run_dir": str(run_dir)}
    a = run_dir / "args.yaml"
    if a.exists():
        cfg = read_yaml(a)
        for k in ("task", "model", "epochs", "batch", "imgsz", "seed", "optimizer", "pretrained", "patience", "workers", "data"):
            if k in cfg:
                info[k] = cfg[k]
    r = run_dir / "results.csv"
    if r.exists():
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(open(r))]
        if rows:
            def fit(row):
                f = 0.0
                for suf in ("(B)", "(M)"):
                    m50, m95 = fnum(row, f"metrics/mAP50{suf}"), fnum(row, f"metrics/mAP50-95{suf}")
                    if m50 is not None and m95 is not None:
                        f += 0.1 * m50 + 0.9 * m95
                return f
            best = max(rows, key=fit)
            last = rows[-1]
            cols = [c for c in last if c.startswith("metrics/")]
            info.update({
                "epochs_completed": len(rows),
                "training_time_minutes": num(fnum(last, "time") / 60.0, 1) if fnum(last, "time") else None,
                "best_epoch_by_fitness": int(float(best["epoch"])),
                "metrics_at_best_epoch (validation split)": {c: num(fnum(best, c), 4) for c in cols},
                "metrics_at_last_epoch (validation split)": {c: num(fnum(last, c), 4) for c in cols},
            })
    return info


# ----------------------------------------------------------------------------- severity
def confusion(true, pred, labels):
    cols = labels + ["none"]
    return {t: {c: sum(1 for a, b in zip(true, pred) if a == t and b == c) for c in cols} for t in labels}


def quadratic_weighted_kappa(true, pred, labels):
    n = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    O = np.zeros((n, n))
    for t, p in zip(true, pred):
        if t in idx and p in idx:
            O[idx[t], idx[p]] += 1
    if O.sum() == 0 or n < 2:
        return None
    W = np.array([[(i - j) ** 2 / (n - 1) ** 2 for j in range(n)] for i in range(n)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return None if den == 0 else float(1 - (W * O).sum() / den)


def severity_metrics(true, pred, labels=LEVELS):
    n = len(true)
    correct = sum(1 for t, p in zip(true, pred) if t == p)
    det = [(t, p) for t, p in zip(true, pred) if p != "none"]
    per = {}
    for c in labels:
        tp = sum(1 for t, p in zip(true, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(true, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(true, pred) if t == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": num(pr), "recall": num(rc), "f1": num(2 * pr * rc / (pr + rc) if pr + rc else 0.0), "support": tp + fn}
    idx = {l: i for i, l in enumerate(labels)}
    mae = float(np.mean([abs(idx[t] - idx[p]) for t, p in det])) if det else None
    return {"images": n, "no_detection": n - len(det),
            "accuracy_no_detection_counted_wrong": num(correct / n if n else 0.0),
            "accuracy_detected_only": num(sum(1 for t, p in det if t == p) / len(det) if det else 0.0),
            "macro_f1": num(float(np.mean([v["f1"] for v in per.values()]))),
            "mean_abs_error_in_levels": num(mae),
            "quadratic_weighted_kappa": num(quadratic_weighted_kappa([t for t, _ in det], [p for _, p in det], labels)),
            "per_class": per, "confusion_true_by_predicted": confusion(true, pred, labels)}


def current_rule():
    try:
        from severity import classify_severity
        return lambda area: classify_severity(area, 1.0)["color"], "severity.py"
    except Exception:
        return (lambda area: "red" if area >= 0.25 else "yellow" if area >= 0.08 else "green"), "default thresholds 0.08 / 0.25"


def severity_section(eval_dir, reps=200):
    f = Path(eval_dir) / "rho_features.csv"
    if not f.exists():
        return {"available": False, "reason": f"{f} not found (run depth_check_rho.py first)"}
    rows = list(csv.DictReader(open(f)))
    true = [r["label"] for r in rows]
    rule, rule_src = current_rule()
    out = {"available": True, "rule_source": rule_src, "labelled_images": len(rows), "rules": {}}
    for col in ("area_mask", "area_box"):
        pred = [("none" if fnum(r, col) is None or r["area_box"] == "" else rule(float(r[col]))) for r in rows]
        out["rules"][f"current rule on {col}"] = severity_metrics(true, pred)
    # hold-out comparison of the features (same splits for every variant)
    try:
        import depth_check_rho as dcr
        labels, cols = [], {k: [] for k in dcr.FEATURES}
        for r in rows:
            if r["area_box"] == "":
                continue
            labels.append(r["label"])
            for k in dcr.FEATURES:
                cols[k].append(float(r[k]) if r[k] != "" else 0.0)
        variants = {k: v for k, v in cols.items() if any(x != 0.0 for x in v)}
        variants["area x rho_t0"] = [a * max(b, 0.0) for a, b in zip(cols["area_mask"], cols["rho_t0"])]
        out["holdout_images"] = len(labels)
        out["holdout_reps"] = reps
        out["holdout_comparison"] = [{k: (num(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
                                     for row in sorted(dcr.compare_variants(labels, variants, reps=reps), key=lambda t: -t["f1_mean"])]
    except Exception as e:  # missing severity_check.py etc.
        out["holdout_comparison_error"] = str(e)
    return out


# ----------------------------------------------------------------------------- tracking / video
def tracking_section(pairs, margin=10):
    import score_tracks as sc
    rows, tot = [], {"confirmed": {"gt": 0, "found": 0, "tracks": 0, "matched": 0}, "all": {"gt": 0, "found": 0, "tracks": 0, "matched": 0}}
    for gt_path, tr_path in pairs:
        if not Path(gt_path).exists() or not Path(tr_path).exists():
            rows.append({"clip": Path(tr_path).name, "note": f"missing file: {gt_path if not Path(gt_path).exists() else tr_path}"})
            continue
        gt = sc.read_gt(gt_path)
        for mode, conf_only in (("confirmed", True), ("all", False)):
            r = sc.score(gt, sc.read_tracks(tr_path, confirmed_only=conf_only), margin)
            rows.append({"clip": Path(tr_path).name.replace("_tracks.csv", ""), "tracks_scored": mode, "real_potholes": r["ground_truth"],
                         "tracks": r["tracks"], "found": r["found"], "recall": num(r["recall"], 2), "precision": num(r["precision"], 2),
                         "fragmentation": num(r["fragmentation"], 2), "count_error": r["count_error"],
                         "missed_ids": " ".join(r["missed"]) or "-", "false_track_ids": " ".join(r["false_tracks"]) or "-"})
            t = tot[mode]
            t["gt"] += r["ground_truth"]; t["found"] += r["found"]; t["tracks"] += r["tracks"]; t["matched"] += r["tracks"] - len(r["false_tracks"])
    overall = {m: {"real_potholes": t["gt"], "found": t["found"], "recall": num(t["found"] / t["gt"], 2) if t["gt"] else None,
                   "precision": num(t["matched"] / t["tracks"], 2) if t["tracks"] else None} for m, t in tot.items()}
    return {"available": bool(pairs), "clips": rows, "overall_micro": overall, "margin_frames": margin}


def run_name_from_weights(w):
    """'runs\\segment\\runs\\seg\\seg-n-s0\\weights\\best.pt' -> 'seg-n-s0' (works for / and \\ paths)."""
    if not w:
        return None
    parts = str(w).replace("\\", "/").split("/")
    return parts[parts.index("weights") - 1] if "weights" in parts and parts.index("weights") > 0 else parts[-1]


def video_runs_section(video_dir):
    rows = []
    for f in sorted(Path(video_dir).rglob("*_summary.json")) if Path(video_dir).exists() else []:
        try:
            s = json.loads(f.read_text())
        except Exception:
            continue
        rows.append({"video": Path(str(s.get("video", f.stem))).name, "folder": f.parent.name, "frames": s.get("frames"),
                     "processing_fps": s.get("processing_fps"), "confirmed": s.get("potholes_confirmed"),
                     "dropped": s.get("dropped_by_persistence_filter"), "conf": s.get("conf"), "min_hits": s.get("min_hits"),
                     "depth": s.get("depth"), "area_stat": s.get("area_stat"), "weights": run_name_from_weights(s.get("weights"))})
    return rows


# ----------------------------------------------------------------------------- environment, tests
def environment_info():
    info = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(), "platform": platform.platform()}
    cpu = platform.processor()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                           capture_output=True, text=True, timeout=15)
        if r.returncode == 0 and r.stdout.strip():
            cpu = r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    info["cpu"] = cpu
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
    except Exception:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    return info


def run_tests():
    f = HERE / "tests" / "run_all.py"
    if not f.exists():
        return {"available": False}
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, timeout=900, cwd=str(HERE))
    out = r.stdout
    ok = sum(1 for l in out.splitlines() if l.startswith("ok "))
    bad = sum(1 for l in out.splitlines() if l.startswith("FAIL"))
    return {"available": True, "passed": ok, "failed": bad, "all_passed": bad == 0 and "ALL PASSED" in out}


# ----------------------------------------------------------------------------- report
def md_table(rows, cols, headers=None):
    if not rows:
        return "_no data_\n"
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def to_markdown(rep):
    L = []
    env = rep.get("environment", {})
    L.append(f"# Pothole Severity System: measured results\n\nGenerated {env.get('timestamp', '')}. "
             f"Python {env.get('python', '?')}, {env.get('gpu', 'no GPU')}, CPU: {env.get('cpu', '?')}.\n")
    m = rep.get("model")
    if m and "box" in m:
        L.append(f"## 1. Model on the clean {m['split']} split ({m['n_images']} images)\n")
        rows = []
        for part in ("box", "mask"):
            if part in m:
                for cname, v in m[part]["per_class"].items():
                    rows.append({"task": part, "class": cname, "AP@50": num(v.get("ap50")), "AP@50-95": num(v.get("ap50_95")),
                                 "precision": num(v.get("precision")), "recall": num(v.get("recall"))})
        L.append(md_table(rows, ["task", "class", "AP@50", "AP@50-95", "precision", "recall"]))
        L.append("Overall (all classes, standard protocol): " + "; ".join(
            f"{p} mAP@50 {num(m[p]['map50'])}, mAP@50-95 {num(m[p]['map50_95'])}" for p in ("box", "mask") if p in m) +
            ". Rare classes pull the overall mAP down; quote the Pothole row.\n")
        op = m.get("operating_point")
        if op:
            rows = [{"class": c, "precision": num(v["precision"]), "recall": num(v["recall"]), "F1": num(v["f1"]),
                     "TP": v["tp"], "FP": v["fp"], "FN": v["fn"]} for c, v in op["per_class"].items()]
            L.append(f"**At the app's confidence {op['conf']}** (box IoU >= {op['iou']}):\n")
            L.append(md_table(rows, ["class", "precision", "recall", "F1", "TP", "FP", "FN"]))
        sp = [("GPU" if m.get("device") not in ("cpu",) else "CPU", m.get("speed"))]
        if rep.get("model_cpu_speed"):
            sp.append(("CPU", rep["model_cpu_speed"]))
        rows = [{"device": d, "preprocess ms": num(s["preprocess_ms"], 1), "inference ms": num(s["inference_ms"], 1),
                 "postprocess ms": num(s["postprocess_ms"], 1), "total ms": num(s["total_ms"], 1), "FPS": num(s["fps"], 1)}
                for d, s in sp if s]
        L.append("**Speed per image (batch size 1, 640 px):**\n")
        L.append(md_table(rows, ["device", "preprocess ms", "inference ms", "postprocess ms", "total ms", "FPS"]))
    elif "model" in rep:
        L.append(f"## 1. Model\n\n{rep['model'].get('note', 'skipped')}\n")
    sv = rep.get("severity")
    if sv:
        L.append("## 2. Severity (green / yellow / red) against my own labels\n")
        if not sv.get("available"):
            L.append(f"{sv.get('reason')}\n")
        else:
            rows = [{"rule": k, "images": v["images"], "no detection": v["no_detection"],
                     "accuracy": v["accuracy_no_detection_counted_wrong"], "accuracy (detected only)": v["accuracy_detected_only"],
                     "macro-F1": v["macro_f1"], "mean error (levels)": v["mean_abs_error_in_levels"], "weighted kappa": v["quadratic_weighted_kappa"]}
                    for k, v in sv["rules"].items() for v in [dict(v, rule=k)]]
            L.append(f"Rule used: {sv['rule_source']}.\n")
            L.append(md_table(rows, ["rule", "images", "no detection", "accuracy", "accuracy (detected only)", "macro-F1", "mean error (levels)", "weighted kappa"]))
            if "holdout_comparison" in sv:
                L.append(f"Hold-out macro-F1 over {sv['holdout_reps']} random half-splits ({sv['holdout_images']} images):\n")
                L.append(md_table(sv["holdout_comparison"], ["variant", "f1_mean", "f1_sd", "gain_vs_baseline", "win_rate", "spearman"],
                                  ["variant", "macro-F1", "sd", "gain vs box area", "win rate", "Spearman"]))
                L.append("A gain smaller than about one sd is noise. Labels come from two people (Cohen kappa 0.20), so they are subjective.\n")
    tr = rep.get("tracking")
    if tr and tr.get("available"):
        L.append("## 3. Video tracking against hand-marked ground truth\n")
        L.append(md_table(tr["clips"], ["clip", "tracks_scored", "real_potholes", "tracks", "found", "recall", "precision", "fragmentation",
                                         "count_error", "missed_ids", "false_track_ids"]))
        L.append("Overall: " + "; ".join(f"{k} tracks: recall {v['recall']}, precision {v['precision']} ({v['found']}/{v['real_potholes']} found)"
                                          for k, v in tr["overall_micro"].items()) + ".\n")
    vr = rep.get("video_runs")
    if vr:
        L.append("### Video runs found\n")
        L.append(md_table(vr, ["video", "folder", "frames", "processing_fps", "confirmed", "dropped", "conf", "min_hits", "depth", "area_stat"]))
    ds = rep.get("dataset")
    if ds:
        L.append("## 4. Dataset and training\n")
        rows = [{"split": s, "images": v["images"], "instances": v["instances"],
                 "classes": ", ".join(f"{k}: {n}" for k, n in v["by_class"].items())} for s, v in ds["splits"].items()]
        L.append(md_table(rows, ["split", "images", "instances", "classes"]))
        for k in ("valid_clean_images", "test_clean_images"):
            if k in ds.get("clean", {}):
                L.append(f"- {k.replace('_', ' ')}: {ds['clean'][k]}")
        if ds.get("clean", {}).get("duplicate_check_summary"):
            L.append("\n```\n" + ds["clean"]["duplicate_check_summary"] + "\n```\n")
    ti = rep.get("training")
    if ti:
        L.append("**Training:** " + ", ".join(f"{k} = {ti[k]}" for k in ("model", "epochs", "batch", "imgsz", "seed", "optimizer", "pretrained")
                                              if k in ti) +
                 (f"; {ti['epochs_completed']} epochs in {ti.get('training_time_minutes')} min; best epoch {ti.get('best_epoch_by_fitness')}"
                  if "epochs_completed" in ti else "") + ".\n")
    ts = rep.get("tests")
    if ts and ts.get("available"):
        L.append(f"## 5. Automated tests\n\n{ts['passed']} passed, {ts['failed']} failed.\n")
    L.append("## Notes\n\n- mAP uses the standard protocol (default confidence); precision/recall at 0.25 come from raw predictions.\n"
             "- Tracking numbers come from the clips listed above; a handful of potholes per clip means one pothole moves recall by many points.\n"
             "- Severity labels were made by one person; the depth residual is experimental and not validated against real depth.\n")
    return "\n".join(L)


def write_tables(rep, tdir):
    tdir.mkdir(parents=True, exist_ok=True)

    def dump(name, rows):
        if not rows:
            return
        cols = list(rows[0].keys())
        with open(tdir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    m = rep.get("model", {})
    rows = [{"task": p, "class": c, **{k: num(v) for k, v in vals.items()}} for p in ("box", "mask") if p in m for c, vals in m[p]["per_class"].items()]
    dump("model_per_class.csv", rows)
    if m.get("operating_point"):
        dump("operating_point.csv", [{"class": c, **{k: num(v) if isinstance(v, float) else v for k, v in vals.items()}}
                                      for c, vals in m["operating_point"]["per_class"].items()])
    sv = rep.get("severity", {})
    if sv.get("available"):
        dump("severity_rules.csv", [{"rule": k, "images": v["images"], "no_detection": v["no_detection"],
                                     "accuracy": v["accuracy_no_detection_counted_wrong"], "accuracy_detected_only": v["accuracy_detected_only"],
                                     "macro_f1": v["macro_f1"], "mean_error_levels": v["mean_abs_error_in_levels"],
                                     "weighted_kappa": v["quadratic_weighted_kappa"]} for k, v in sv["rules"].items()])
        dump("severity_holdout.csv", sv.get("holdout_comparison", []))
    dump("tracking.csv", rep.get("tracking", {}).get("clips", []))
    dump("video_runs.csv", rep.get("video_runs", []))
    ds = rep.get("dataset", {}).get("splits", {})
    dump("dataset.csv", [{"split": s, "images": v["images"], "instances": v["instances"], **v["by_class"]} for s, v in ds.items()])


# ----------------------------------------------------------------------------- main
def find_data_yaml():
    for c in [Path("datasets/pothole_seg_v14/dup_report/data_clean.yaml"), Path("datasets/pothole_seg_v14/data.yaml"), Path("data.yaml")]:
        if c.exists():
            return str(c)
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="")
    ap.add_argument("--data", default="", help="data yaml (default: the clean yaml written by check_duplicates.py)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--task", default="segment", choices=["detect", "segment"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--op-conf", type=float, default=0.25)
    ap.add_argument("--severity-dir", default="severity_eval")
    ap.add_argument("--video-gt", nargs="*", default=[], help="pairs: gt.csv=tracks.csv")
    ap.add_argument("--video-dir", default="results/video")
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--dataset-root", default="")
    ap.add_argument("--run-dir", default="", help="training run folder with args.yaml and results.csv (default: next to the weights)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    import app_logic
    weights = a.weights or app_logic.find_default_weights(".")
    data = a.data or find_data_yaml()
    rep = {"environment": environment_info(), "command": " ".join(sys.argv)}

    # 1) model
    if a.skip_model or not weights or not data:
        rep["model"] = {"note": "skipped (use --weights and --data, or remove --skip-model)"}
    else:
        import evaluate as ev
        print(f"[1/5] Evaluating {weights} on the {a.split} split ...", flush=True)
        rep["model"] = ev.evaluate_model(weights, data, a.split, a.task, a.imgsz, None, a.op_conf, speed=True)
        if rep["model"]["device"] != "cpu":
            print("      measuring CPU speed ...", flush=True)
            rep["model_cpu_speed"] = ev.evaluate_model(weights, data, a.split, a.task, a.imgsz, "cpu", a.op_conf, speed=True, map_eval=False)["speed"]

    # 2) severity
    print("[2/5] Severity ...", flush=True)
    rep["severity"] = severity_section(a.severity_dir, a.reps)

    # 3) tracking
    print("[3/5] Video tracking ...", flush=True)
    pairs = [tuple(p.split("=", 1)) for p in a.video_gt if "=" in p]
    rep["tracking"] = tracking_section(pairs, a.margin) if pairs else {"available": False}
    rep["video_runs"] = video_runs_section(a.video_dir)

    # 4) dataset + training
    print("[4/5] Dataset and training details ...", flush=True)
    root = a.dataset_root
    names = None
    if not root and data and Path(data).exists():
        cfg = read_yaml(data)
        root = cfg.get("path") or str(Path(data).parent)
        names = cfg.get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
    if root and Path(root).exists():
        rep["dataset"] = {"root": str(root), "splits": dataset_stats(root, names), "clean": clean_split_info(Path(root) / "dup_report")}
    run_dir = a.run_dir or (str(Path(weights).parent.parent) if weights else "")
    if run_dir and Path(run_dir).exists():
        rep["training"] = training_info(run_dir)

    # 5) tests
    if not a.skip_tests:
        print("[5/5] Running the automated tests ...", flush=True)
        rep["tests"] = run_tests()

    out = Path(a.out) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    jf, mf = out / f"metrics_{stamp}.json", out / f"metrics_{stamp}.md"
    jf.write_text(json.dumps(rep, indent=2, default=str))
    mf.write_text(to_markdown(rep), encoding="utf-8")
    shutil.copy(jf, out / "latest.json"); shutil.copy(mf, out / "latest.md")
    write_tables(rep, out / "tables")
    print(f"\nSaved:\n  {jf}\n  {mf}\n  {out / 'latest.json'}   {out / 'latest.md'}\n  {out / 'tables'}\\*.csv")
    print("\n" + to_markdown(rep)[:2500])


if __name__ == "__main__":
    main()
