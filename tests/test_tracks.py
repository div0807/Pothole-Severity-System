import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tracks import TrackAggregator, Observation, summarize


def sev(t):
    r = t.rho_median
    if r is not None:
        return "red" if r >= 0.06 else "yellow" if r >= 0.03 else "green"
    return "red" if t.area_ratio_median >= 0.25 else "yellow" if t.area_ratio_median >= 0.08 else "green"


def test_persistence_filter_drops_flicker():
    agg = TrackAggregator(min_hits=3, min_persistence=0.4)
    for f in range(10, 20):                                   # stable pothole, seen in 10 frames
        agg.update(1, Observation(f, f / 30, 0.8, 1, 0.10 + 0.01 * (f - 10), rho=0.05))
    agg.update(2, Observation(40, 40 / 30, 0.3, 1, 0.5))      # one-frame false alarm
    for f in (60, 75, 90):                                    # 3 hits over 31 frames -> persistence 0.097
        agg.update(3, Observation(f, f / 30, 0.7, 1, 0.1))
    tracks = agg.finalize(sev)
    by_id = {t.track_id: t for t in tracks}
    assert by_id[1].confirmed and not by_id[2].confirmed and not by_id[3].confirmed
    assert by_id[1].severity == "yellow" and by_id[2].severity == "unconfirmed"
    s = summarize(tracks)
    assert s["potholes_confirmed"] == 1 and s["dropped_by_persistence_filter"] == 2


def test_median_of_confident_frames_is_stable_against_one_outlier():
    agg = TrackAggregator(top_k=5)
    for f, (c, r) in enumerate([(0.9, 0.04), (0.85, 0.05), (0.8, 0.045), (0.75, 0.05), (0.7, 0.04), (0.2, 0.9)]):
        agg.update(7, Observation(f, f / 30, c, 1, 0.1, rho=r))
    t = agg.finalize(sev)[0]
    assert abs(t.rho_median - 0.045) < 1e-9                   # the 0.9 outlier has low confidence and is ignored


def test_class_vote_and_area_growth():
    agg = TrackAggregator()
    for f in range(8):                                        # area grows as the car approaches
        agg.update(5, Observation(f, f / 30, 0.7 + 0.01 * f, 1, 0.02 * (f + 1)))
    t = agg.finalize()[0]
    assert t.cls == 1 and t.area_ratio_max > t.area_ratio_median


def test_rho_is_found_even_when_top_confidence_frames_have_no_depth():
    agg = TrackAggregator(top_k=3)
    for f in range(20):                         # depth is only computed every 5th frame, and the most confident
        rho = 0.05 if f % 5 == 0 else None      # sightings (f = 1..4) happen to have no depth
        conf = 0.95 if f in (1, 2, 3, 4) else 0.6
        agg.update(9, Observation(f, f / 30, conf, 1, 0.1, rho=rho))
    t = agg.finalize()[0]
    assert t.rho_median == 0.05


def test_strong_short_track_is_confirmed_weak_one_is_not():
    agg = TrackAggregator(min_hits=3, strong_conf=0.8, strong_min_hits=2)
    agg.update(1, Observation(10, 0.4, 0.9, 1, 0.1)); agg.update(1, Observation(11, 0.44, 0.85, 1, 0.1))   # 2 hits, strong
    agg.update(2, Observation(30, 1.2, 0.5, 1, 0.1)); agg.update(2, Observation(31, 1.24, 0.55, 1, 0.1))  # 2 hits, weak
    by = {t.track_id: t for t in agg.finalize(sev)}
    assert by[1].confirmed and not by[2].confirmed and by[1].max_conf == 0.9


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
