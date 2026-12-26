import os, sys
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
for cand in (os.path.join(HERE, ".."),):      # folder that holds the project's severity_check.py
    if os.path.exists(os.path.join(cand, "severity_check.py")):
        sys.path.insert(0, cand); break
import numpy as np
import depth_check_rho as dcr


def test_spearman_and_ranks():
    assert abs(dcr.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(dcr.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert list(dcr.rankdata([5, 5, 1])) == [2.5, 2.5, 1.0]


def test_informative_feature_beats_noise():
    rng = np.random.default_rng(0)
    labels = ["green"] * 25 + ["yellow"] * 23 + ["red"] * 19
    ordinal = np.array([dcr.LEVELS.index(l) for l in labels])
    good = ordinal * 0.03 + rng.normal(0, 0.012, len(labels))          # informative
    noise = rng.normal(0, 1, len(labels))                               # uninformative
    t = {r["variant"]: r for r in dcr.compare_variants(labels, {"area_box": noise, "rho_t0": good}, reps=60)}
    assert t["rho_t0"]["f1_mean"] > t["area_box"]["f1_mean"] + 0.15
    assert t["rho_t0"]["spearman"] > 0.7 and abs(t["area_box"]["spearman"]) < 0.4
    assert t["area_box"]["gain_vs_baseline"] == 0.0


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
