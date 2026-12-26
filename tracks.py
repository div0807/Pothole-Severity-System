"""
Track aggregation with a persistence filter (pure Python, no ML libraries).

A tracker (ByteTrack / BoT-SORT) gives every detection a track id. This module collects the per-frame
observations of each track and turns them into ONE stable record per pothole:

  * persistence filter : a track is confirmed only if it was seen in at least `min_hits` frames and in at
                         least `min_persistence` of the frames between its first and last sighting.
                         One-frame false alarms and flickering detections are dropped.
  * stable measurements: measurements are the MEDIAN over the `top_k` most confident sightings, not a
                         single frame. (The maximum is also stored, because box/mask area grows as the
                         vehicle approaches; prefer `rho` - it does not depend on distance.)
  * severity            : computed once from the stable measurements by a function you pass in.
"""
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional
import statistics


@dataclass
class Observation:
    frame: int
    t: float                      # seconds from the start of the video
    conf: float
    cls: int = 1
    area_ratio: float = 0.0       # mask (or box) area / image area
    rho: Optional[float] = None   # relative depth residual (distance-independent), if depth was computed
    lat: Optional[float] = None
    lon: Optional[float] = None


@dataclass
class TrackSummary:
    track_id: int
    cls: int
    first_frame: int
    last_frame: int
    n_frames: int                 # frames in which the pothole was seen
    persistence: float            # n_frames / (last_frame - first_frame + 1)
    mean_conf: float
    area_ratio_median: float
    area_ratio_max: float
    rho_median: Optional[float]
    severity: str = "unknown"
    confirmed: bool = False
    max_conf: float = 0.0
    lat: Optional[float] = None
    lon: Optional[float] = None
    extra: Dict = field(default_factory=dict)

    def as_dict(self):
        d = asdict(self)
        d.pop("extra", None)
        return d


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


class TrackAggregator:
    def __init__(self, min_hits: int = 3, min_persistence: float = 0.4, top_k: int = 5,
                 strong_conf: float = 0.8, strong_min_hits: int = 2):
        self.min_hits, self.min_persistence, self.top_k = min_hits, min_persistence, top_k
        # a track seen only briefly is still confirmed if one sighting was very confident
        self.strong_conf, self.strong_min_hits = strong_conf, strong_min_hits
        self._obs: Dict[int, List[Observation]] = {}

    def update(self, track_id: int, obs: Observation):
        self._obs.setdefault(int(track_id), []).append(obs)

    def n_tracks(self):
        return len(self._obs)

    def finalize(self, severity_fn: Optional[Callable[[TrackSummary], str]] = None) -> List[TrackSummary]:
        out = []
        for tid, obs in sorted(self._obs.items()):
            obs = sorted(obs, key=lambda o: o.frame)
            frames = {o.frame for o in obs}
            first, last = obs[0].frame, obs[-1].frame
            span = last - first + 1
            persistence = len(frames) / span
            best = sorted(obs, key=lambda o: o.conf, reverse=True)[: self.top_k]
            # class = most frequent class among the confident sightings
            classes = [o.cls for o in best]
            cls = max(set(classes), key=classes.count)
            lats = [o.lat for o in obs if o.lat is not None]
            lons = [o.lon for o in obs if o.lon is not None]
            s = TrackSummary(
                track_id=tid, cls=cls, first_frame=first, last_frame=last, n_frames=len(frames),
                persistence=round(persistence, 3),
                mean_conf=round(sum(o.conf for o in obs) / len(obs), 4),
                area_ratio_median=_median([o.area_ratio for o in best]) or 0.0,
                area_ratio_max=max(o.area_ratio for o in obs),
                rho_median=_median([o.rho for o in sorted([o for o in obs if o.rho is not None], key=lambda o: o.conf, reverse=True)[: self.top_k]]),
                confirmed=((len(frames) >= self.min_hits or (len(frames) >= self.strong_min_hits and max(o.conf for o in obs) >= self.strong_conf))
                           and persistence >= self.min_persistence),
                max_conf=max(o.conf for o in obs),
                lat=_median(lats), lon=_median(lons),
            )
            s.severity = severity_fn(s) if (severity_fn and s.confirmed) else ("unconfirmed" if not s.confirmed else "unknown")
            out.append(s)
        return out


def summarize(tracks: List[TrackSummary]) -> Dict:
    confirmed = [t for t in tracks if t.confirmed]
    by_sev: Dict[str, int] = {}
    for t in confirmed:
        by_sev[t.severity] = by_sev.get(t.severity, 0) + 1
    return {
        "tracks_total": len(tracks),
        "potholes_confirmed": len(confirmed),
        "dropped_by_persistence_filter": len(tracks) - len(confirmed),
        "by_severity": by_sev,
    }
