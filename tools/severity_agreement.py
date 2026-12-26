"""
Compare two people's severity labels, resolve disagreements, and build the final labelled folders.

Step 1 - agreement (after both have sorted their folders):
  python tools/severity_agreement.py --a severity_study/rater_A --b severity_study/rater_B
  -> prints raw agreement, Cohen's kappa, weighted kappa, the confusion table, and writes
     severity_study/disagreements.csv  (columns: image,label_A,label_B,final)

Step 2 - sit together, decide each disagreement, type the decision in the 'final' column
         (green / yellow / red / skip), save the CSV, then:
  python tools/severity_agreement.py --a severity_study/rater_A --b severity_study/rater_B --final-dir severity_eval_new

Images both people labelled the same become that label; disagreements use your 'final' column; an image either
person put in skip is left out unless 'final' says otherwise. The result is  <final-dir>/{green,yellow,red}/  which
is the layout depth_check_rho.py and make_results.py read (rename it to severity_eval, keeping the old one as
severity_eval_v1).
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

LEVELS = ["green", "yellow", "red"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_labels(rater_dir):
    out, paths = {}, {}
    for lab in LEVELS + ["skip"]:
        d = Path(rater_dir) / lab
        if d.is_dir():
            for p in d.iterdir():
                if p.suffix.lower() in EXT:
                    out[p.name] = lab
                    paths[p.name] = p
    return out, paths


def cohen_kappa(a, b, labels=LEVELS):
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def weighted_kappa(a, b, labels=LEVELS):
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    if O.sum() == 0:
        return None
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return None if den == 0 else float(1 - (W * O).sum() / den)


def agreement(la, lb):
    common = sorted(set(la) & set(lb))
    both = [n for n in common if la[n] in LEVELS and lb[n] in LEVELS]
    a = [la[n] for n in both]; b = [lb[n] for n in both]
    conf = {x: {y: sum(1 for p, q in zip(a, b) if p == x and q == y) for y in LEVELS} for x in LEVELS}
    return {"images_both_labelled": len(both), "raw_agreement": None if not both else sum(1 for p, q in zip(a, b) if p == q) / len(both),
            "cohen_kappa": cohen_kappa(a, b), "weighted_kappa": weighted_kappa(a, b) if both else None,
            "confusion_A_rows_B_columns": conf,
            "skipped_by_either": sum(1 for n in common if la[n] == "skip" or lb[n] == "skip"),
            "disagreements": [(n, la[n], lb[n]) for n in common if la[n] != lb[n]]}


def interpret(k):
    if k is None:
        return "n/a"
    return ("poor" if k < 0.2 else "fair" if k < 0.4 else "moderate" if k < 0.6 else "substantial" if k < 0.8 else "almost perfect")


def build_final(la, lb, pa, pb, dis_csv, final_dir):
    final = {}
    for n in set(la) & set(lb):
        if la[n] == lb[n] and la[n] in LEVELS:
            final[n] = la[n]
    decided = {}
    if Path(dis_csv).exists():
        for r in csv.DictReader(open(dis_csv)):
            if r["final"].strip():
                decided[r["image"]] = r["final"].strip().lower()
    missing = []
    for n in sorted(set(la) & set(lb)):
        if la[n] != lb[n] or la[n] == "skip":
            if la[n] == lb[n] == "skip":
                continue
            if n in decided:
                if decided[n] in LEVELS:
                    final[n] = decided[n]
            else:
                missing.append(n)
    if missing:
        sys.exit(f"{len(missing)} disagreements have no 'final' label in {dis_csv} (e.g. {missing[:3]}). Fill them in and re-run.")
    counts = {l: 0 for l in LEVELS}
    for n, lab in final.items():
        d = Path(final_dir) / lab
        d.mkdir(parents=True, exist_ok=True)
        src = pa.get(n) or pb.get(n)
        shutil.copy2(src, d / n)
        counts[lab] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="severity_study")
    ap.add_argument("--final-dir", default=None)
    a = ap.parse_args()
    la, pa = read_labels(a.a); lb, pb = read_labels(a.b)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r = agreement(la, lb)
    dis_csv = out / "disagreements.csv"
    if a.final_dir is None:
        with open(dis_csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "label_A", "label_B", "final"])
            for n, x, y in r["disagreements"]:
                w.writerow([n, x, y, ""])
        rep = {k: v for k, v in r.items() if k != "disagreements"}
        rep["n_disagreements"] = len(r["disagreements"])
        (out / "agreement_report.json").write_text(json.dumps(rep, indent=2))
        n = r["images_both_labelled"]
        print(f"Images labelled green/yellow/red by both: {n}   skipped by either: {r['skipped_by_either']}")
        if n:
            print(f"Raw agreement {r['raw_agreement']:.0%}   Cohen's kappa {r['cohen_kappa']:.2f} ({interpret(r['cohen_kappa'])})   "
                  f"weighted kappa {r['weighted_kappa']:.2f} ({interpret(r['weighted_kappa'])})")
        print("\nConfusion (rows = A, columns = B):")
        print(f"{'':>8}" + "".join(f"{l:>8}" for l in LEVELS))
        for x in LEVELS:
            print(f"{x:>8}" + "".join(f"{r['confusion_A_rows_B_columns'][x][y]:>8}" for y in LEVELS))
        print(f"\n{len(r['disagreements'])} disagreements written to {dis_csv}. Fill the 'final' column together, then re-run with --final-dir.")
    else:
        counts = build_final(la, lb, pa, pb, dis_csv, a.final_dir)
        print(f"Final labelled set in {a.final_dir}: {counts}  (total {sum(counts.values())})")


if __name__ == "__main__":
    main()
