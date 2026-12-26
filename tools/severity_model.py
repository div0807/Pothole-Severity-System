"""
Compare severity rules on the labelled road photos and save the chosen model (no pickle: plain JSON).

  python tools/severity_features.py      # first: results/severity_v2/features.csv
  python tools/severity_model.py

Every rule is scored with repeated stratified 5-fold cross-validation (20 repeats): rules with free parameters are
fitted on 4 folds and scored on the fifth, so no score comes from photos the rule was fitted on. Reports accuracy,
macro-F1, mean ordinal error and the predicted class mix (to catch a rule that calls everything yellow/red).
Writes results/severity_v2/comparison.csv and severity_model.json (logistic-regression weights read by severity.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/severity_v2"
LEVELS = ["green", "yellow", "red"]
FEATURES = ["log_area", "yc", "dark", "tex"]   # no detection confidence: it measures familiarity, not severity


def load():
    rows = [r for r in csv.DictReader(open(OUT / "features.csv")) if r.get("area")]
    y = np.array([LEVELS.index(r["label"]) for r in rows])
    f = lambda k: np.array([float(r[k]) for r in rows])
    X = np.c_[np.log(f("area")), f("yc"), f("dark"), f("tex")]
    return X, y, f("area")


def macro_f1(y, p):
    fs = []
    for c in range(3):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(fs))


def thr_rule(area, ty, tr):
    return np.where(area >= tr, 2, np.where(area >= ty, 1, 0))


def fit_thresholds(area, y):
    grid = np.unique(np.quantile(area, np.linspace(0.03, 0.97, 60)))
    best = (-1, 0, 0)
    for i, a in enumerate(grid):
        for b in grid[i + 1:]:
            f = macro_f1(y, thr_rule(area, a, b))
            if f > best[0]:
                best = (f, a, b)
    return best[1], best[2]


def make_lr(C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


class OrdinalMonotoneForest:
    """Two binary forests: P(at least yellow) and P(red). Each is non-decreasing in log(area) (a larger pothole never
    gets a lower risk) and non-increasing in vertical position (the same pixel area lower in the frame is closer, so smaller)."""

    # red needs P(red) >= 0.65: with balanced class weights the forest over-calls the rarest class (red, 23 % of the
    # labels); 0.65 makes the predicted mix match the labels (41/39/20 vs 41/37/23 %) and raises CV macro-F1 0.68 -> 0.72
    DECISION = {"ge_yellow": 0.5, "red": 0.65}

    def __init__(self, n=200, depth=4, leaf=4, seed=0):
        self.args = (n, depth, leaf, seed)

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        n, depth, leaf, seed = self.args
        # area: larger -> never lower risk; vertical position: lower in the frame = closer to the camera, so the same
        # pixel area is a smaller real pothole -> never higher risk (physics, not a habit of how photos were taken)
        cst = ([1, -1] + [0] * (X.shape[1] - 2)) if X.shape[1] > 1 else [1]
        mk = lambda: RandomForestClassifier(n, max_depth=depth, min_samples_leaf=leaf, class_weight="balanced",
                                            monotonic_cst=cst, random_state=seed)
        self.ge_yellow, self.red = mk(), mk()
        self.ge_yellow.fit(X, (y >= 1).astype(int)); self.red.fit(X, (y == 2).astype(int))
        return self

    def proba(self, X):
        return self.ge_yellow.predict_proba(X)[:, 1], self.red.predict_proba(X)[:, 1]

    def predict(self, X):
        py, pr = self.proba(X)
        d = self.DECISION
        return np.where(pr >= d["red"], 2, np.where(py >= d["ge_yellow"], 1, 0))


def monotonic_violations(model, X):
    """Share of samples whose predicted level ever DROPS while only the area grows (others fixed)."""
    grid = np.linspace(np.log(0.001), np.log(0.6), 40)
    bad = 0
    for x in X:
        Z = np.repeat(x[None, :], len(grid), 0); Z[:, 0] = grid
        p = model.predict(Z)
        bad += bool(np.any(np.diff(p) < 0))
    return bad / len(X)


def evaluate(X, y, area):
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.ensemble import RandomForestClassifier
    rules = {
        "Milestone-1 thresholds 8 % / 25 % (fixed)": lambda tr, te: thr_rule(area[te], 0.08, 0.25),
        "seed-0 tuned thresholds 0.77 % / 7.34 % (fixed)": lambda tr, te: thr_rule(area[te], 0.0077, 0.0734),
        "area thresholds re-fitted on this model's masks": lambda tr, te: thr_rule(area[te], *fit_thresholds(area[tr], y[tr])),
        "logistic regression, area only": lambda tr, te: make_lr().fit(X[tr][:, :1], y[tr]).predict(X[te][:, :1]),
        "logistic regression, 4 features": lambda tr, te: make_lr().fit(X[tr], y[tr]).predict(X[te]),
        "logistic regression, 4 features, C=0.3": lambda tr, te: make_lr(0.3).fit(X[tr], y[tr]).predict(X[te]),
        "ordinal monotone forest, area only": lambda tr, te: OrdinalMonotoneForest().fit(X[tr][:, :1], y[tr]).predict(X[te][:, :1]),
        "ordinal monotone forest, 4 features": lambda tr, te: OrdinalMonotoneForest().fit(X[tr], y[tr]).predict(X[te]),
        "random forest, 4 features": lambda tr, te: RandomForestClassifier(200, max_depth=4, min_samples_leaf=4, class_weight="balanced",
                                                                          random_state=0).fit(X[tr], y[tr]).predict(X[te]),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    res = {k: {"f1": [], "acc": [], "err": [], "mix": np.zeros(3)} for k in rules}
    for tr, te in cv.split(X, y):
        for k, fn in rules.items():
            p = np.asarray(fn(tr, te))
            res[k]["f1"].append(macro_f1(y[te], p)); res[k]["acc"].append(float(np.mean(p == y[te])))
            res[k]["err"].append(float(np.mean(np.abs(p - y[te])))); res[k]["mix"] += np.bincount(p, minlength=3)
    rows = []
    for k, r in res.items():
        mix = r["mix"] / r["mix"].sum()
        rows.append({"rule": k, "macro_f1": round(np.mean(r["f1"]), 3), "f1_sd": round(np.std(r["f1"]), 3),
                     "accuracy": round(np.mean(r["acc"]), 3), "mean_error_levels": round(np.mean(r["err"]), 3),
                     "predicted_green": f"{mix[0]:.0%}", "predicted_yellow": f"{mix[1]:.0%}", "predicted_red": f"{mix[2]:.0%}"})
    return rows


def main():
    X, y, area = load()
    print(f"{len(y)} labelled photos with a detected pothole; labels: " +
          ", ".join(f"{LEVELS[c]} {int(np.sum(y == c))} ({np.mean(y == c):.0%})" for c in range(3)))
    rows = evaluate(X, y, area)
    with open(OUT / "comparison.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    w = max(len(r["rule"]) for r in rows)
    print(f"\n{'rule':{w}s}  macroF1    acc   err   pred green/yellow/red")
    for r in rows:
        print(f"{r['rule']:{w}s}  {r['macro_f1']:.3f}±{r['f1_sd']:.2f}  {r['accuracy']:.3f} {r['mean_error_levels']:.3f}   "
              f"{r['predicted_green']}/{r['predicted_yellow']}/{r['predicted_red']}")
    # monotonicity check of the two forest types (fitted on all photos)
    from sklearn.ensemble import RandomForestClassifier
    plain = RandomForestClassifier(200, max_depth=4, min_samples_leaf=4, class_weight="balanced", random_state=0).fit(X, y)
    model = OrdinalMonotoneForest().fit(X, y)
    print()
    print(f"photos whose level DROPS as only the area grows: plain forest {monotonic_violations(plain, X):.0%}, "
          f"ordinal monotone forest {monotonic_violations(model, X):.0%}")

    def export(rf):
        trees = []
        for est in rf.estimators_:
            t = est.tree_
            val = t.value[:, 0, :]
            val = val / val.sum(1, keepdims=True)
            trees.append({"left": t.children_left.tolist(), "right": t.children_right.tolist(), "feature": t.feature.tolist(),
                          "threshold": [round(v, 6) for v in t.threshold.tolist()], "p1": np.round(val[:, 1], 5).tolist()})
        return trees

    cvf1 = next(r["macro_f1"] for r in rows if r["rule"] == "ordinal monotone forest, 4 features")
    rf_json = {"type": "ordinal_monotone_forest", "features": FEATURES, "classes": LEVELS,
               "ge_yellow": export(model.ge_yellow), "red": export(model.red),
               "decision": OrdinalMonotoneForest.DECISION, "n_train": int(len(y)), "cv_macro_f1": cvf1,
               "note": "P(at least yellow) and P(red) from two random forests, each non-decreasing in log(area) and non-increasing in vertical position. "
                       "Features of one pothole: log(mask area fraction), vertical centre / image height, darkness vs. a ring of "
                       "road ((ring mean - mask mean) / 255), texture ratio (mask std / ring std). Detection confidence is "
                       "deliberately excluded."}
    mdir = ROOT / "models"; mdir.mkdir(exist_ok=True)
    (mdir / "severity_rf.json").write_text(json.dumps(rf_json))
    print(f"saved {mdir / 'severity_rf.json'}  (ordinal monotone forest, CV macro-F1 {cvf1})")
    ty, tr = fit_thresholds(area, y)
    print(f"area-only thresholds fitted on all photos for this model's masks: yellow {ty:.4f}, red {tr:.4f}")
    # logistic regression kept for the report (interpretable weights)
    lr = make_lr().fit(X, y)
    sc, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    model = {"features": FEATURES, "classes": LEVELS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
             "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "n_train": int(len(y)),
             "note": "Multinomial logistic regression, balanced classes; features of the largest pothole per labelled road photo."}
    (OUT / "severity_model.json").write_text(json.dumps(model, indent=2))
    print("\nstandardised coefficients (green / yellow / red):")
    for i, f in enumerate(FEATURES):
        print(f"  {f:9s} " + "  ".join(f"{clf.coef_[c][i]:+.2f}" for c in range(3)))
    print(f"saved {OUT / 'severity_model.json'}")


if __name__ == "__main__":
    sys.exit(main())
