import csv, os, sys, tempfile
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from pathlib import Path
from PIL import Image
import severity_agreement as sa


def make_rater(root, labels):
    for lab in sa.LEVELS + ["skip"]:
        (Path(root) / lab).mkdir(parents=True, exist_ok=True)
    for name, lab in labels.items():
        Image.new("RGB", (8, 8)).save(Path(root) / lab / name)


def test_kappa_values():
    a = ["green", "yellow", "red", "red"]
    assert sa.cohen_kappa(a, a) == 1.0 and sa.weighted_kappa(a, a) == 1.0
    k = sa.cohen_kappa(["green", "green", "red", "red"], ["green", "red", "green", "red"])
    assert abs(k - 0.0) < 1e-9                                     # agreement no better than chance


def test_agreement_and_final_build():
    tmp = Path(tempfile.mkdtemp())
    A = {f"{i}.jpg": l for i, l in enumerate(["green", "green", "yellow", "red", "red", "skip"])}
    B = {f"{i}.jpg": l for i, l in enumerate(["green", "yellow", "yellow", "red", "yellow", "red"])}
    make_rater(tmp / "A", A); make_rater(tmp / "B", B)
    la, pa = sa.read_labels(tmp / "A"); lb, pb = sa.read_labels(tmp / "B")
    r = sa.agreement(la, lb)
    assert r["images_both_labelled"] == 5 and abs(r["raw_agreement"] - 3 / 5) < 1e-9
    assert sorted(n for n, _, _ in r["disagreements"]) == ["1.jpg", "4.jpg", "5.jpg"]
    dis = tmp / "disagreements.csv"
    with open(dis, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label_A", "label_B", "final"])
        w.writerow(["1.jpg", "green", "yellow", "yellow"]); w.writerow(["4.jpg", "red", "yellow", "red"]); w.writerow(["5.jpg", "skip", "red", "skip"])
    counts = sa.build_final(la, lb, pa, pb, dis, tmp / "final")
    assert counts == {"green": 1, "yellow": 2, "red": 2} and (tmp / "final" / "yellow" / "1.jpg").exists()


def test_missing_final_is_rejected():
    tmp = Path(tempfile.mkdtemp())
    make_rater(tmp / "A", {"0.jpg": "green"}); make_rater(tmp / "B", {"0.jpg": "red"})
    la, pa = sa.read_labels(tmp / "A"); lb, pb = sa.read_labels(tmp / "B")
    open(tmp / "d.csv", "w").write("image,label_A,label_B,final\n0.jpg,green,red,\n")
    try:
        sa.build_final(la, lb, pa, pb, tmp / "d.csv", tmp / "final"); assert False
    except SystemExit:
        pass


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
