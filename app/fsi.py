"""Frame Span Interval (FSI) event counting.

One real pothole should become one event, however many frames it is seen in. This module:
  1. follows each pothole from frame to frame, predicting where it will be next (a pothole you drive
     towards slides down and grows in the picture, so matching only the last box splits it in two);
  2. counts overlapping boxes in the same frame as one pothole;
  3. at the end, joins pieces of one pothole that the model lost for a moment and found again
     (MERGE_GAP_S), then drops anything seen in too few frames (MIN_HITS) or never seen confidently
     (MIN_EVENT_CONF).
"""
import math
from dataclasses import dataclass, field

from . import config


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def centre_dist(a, b):
    ax, ay = centre(a)
    bx, by = centre(b)
    return math.hypot(ax - bx, ay - by)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap_small(a, b):
    """Intersection as a share of the smaller box. 1.0 when one box sits inside the other."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    small = min(area(a), area(b))
    return inter / small if small > 0 else 0.0


@dataclass
class Track:
    hits: list = field(default_factory=list)   # (t, box, conf), in time order
    max_area: float = 0.0                      # largest box seen, including duplicates absorbed in the same frame
    best_conf: float = 0.0
    best_frame: object = None

    @property
    def start(self):
        return self.hits[0][0]

    @property
    def end(self):
        return self.hits[-1][0]

    def predict(self, t):
        """Box expected at time t, from the last two sightings (falls back to the last box)."""
        t1, b1, _ = self.hits[-1]
        if len(self.hits) < 2:
            return b1
        t0, b0, _ = self.hits[-2]
        if t1 - t0 < 0.05:
            return b1
        k = (t - t1) / (t1 - t0)
        k = max(-1.0, min(k, 3.0))
        (c0x, c0y), (c1x, c1y) = centre(b0), centre(b1)
        cx, cy = c1x + (c1x - c0x) * k, c1y + (c1y - c0y) * k
        w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
        w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
        w = max(2.0, w1 + (w1 - w0) * k)
        h = max(2.0, h1 + (h1 - h0) * k)
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class FSI:
    def __init__(self, frame_w, frame_h):
        self.diag = math.hypot(frame_w, frame_h)
        self.h = float(frame_h)
        self.area = float(frame_w * frame_h)
        self.tracks = []
        # Where candidates went, so a low count can be explained. These only count; they never change a decision.
        self.stats = {"frames_with_detections": 0, "candidates": 0, "roi_rejected": 0, "same_frame_duplicates": 0,
                      "joined_existing_track": 0, "started_new_track": 0}

    def _score(self, tr, box, t):
        dt = t - tr.end
        if dt > config.MAX_GAP_S:
            return 0.0
        last, pred = tr.hits[-1][1], tr.predict(t)
        gate = config.MATCH_CENTER * max(1.0, dt / 0.4)
        ov = max(iou(box, last), iou(box, pred))
        d = min(centre_dist(box, last), centre_dist(box, pred)) / self.diag
        near = 1 - d / gate
        if ov >= config.MATCH_IOU or near > 0:
            return max(ov, near, 1e-6)
        return 0.0

    def update(self, t, detections, frame):
        """detections: [(x1, y1, x2, y2, conf)] for the sampled frame at video time t."""
        n_in = len(detections)
        detections = [d for d in detections if (d[1] + d[3]) / 2 >= config.ROI_TOP * self.h]
        self.stats["candidates"] += n_in
        self.stats["roi_rejected"] += n_in - len(detections)
        self.stats["frames_with_detections"] += 1 if n_in else 0
        # Boxes on top of a more confident box in the same frame are the same pothole, so drop them first.
        dets, extra_area = [], []
        for d in sorted(detections, key=lambda d: -d[4]):
            k = next((i for i, kept in enumerate(dets) if overlap_small(d[:4], kept[:4]) >= config.DEDUP_OVERLAP), None)
            if k is None:
                dets.append(d)
                extra_area.append(0.0)
            else:
                extra_area[k] = max(extra_area[k], area(d[:4]))
                self.stats["same_frame_duplicates"] += 1
        pairs = []
        for di, d in enumerate(dets):
            for ti, tr in enumerate(self.tracks):
                if tr.end >= t:                        # already updated for this frame
                    continue
                s = self._score(tr, d[:4], t)
                if s > 0:
                    pairs.append((-s, di, ti))
        pairs.sort()                                   # best matches first, ties to the more confident box
        tr_of, taken = {}, set()
        for _, di, ti in pairs:
            if ti in taken or di in tr_of:
                continue
            tr_of[di] = self.tracks[ti]
            taken.add(ti)
        for di, d in enumerate(dets):
            box, conf = tuple(d[:4]), d[4]
            tr = tr_of.get(di)
            if tr is None:
                tr = Track()
                self.tracks.append(tr)
                self.stats["started_new_track"] += 1
            else:
                self.stats["joined_existing_track"] += 1
            tr.hits.append((t, box, conf))
            tr.max_area = max(tr.max_area, area(box), extra_area[di])
            if conf >= tr.best_conf:
                tr.best_conf = conf
                tr.best_frame = frame.copy() if frame is not None else None

    def _moved_forward(self, last, first):
        """Could `first` be the same pothole as `last`, seen again later? Driving towards a pothole moves it down the
        picture and makes it bigger. Reappearing clearly higher, or clearly smaller, means a different pothole (a new
        one coming over the horizon). Optional: config.MERGE_FORWARD_ONLY."""
        higher = centre(last)[1] - centre(first)[1] > 0.03 * self.h
        smaller = (first[2] - first[0]) < 0.6 * (last[2] - last[0]) and (first[3] - first[1]) < 0.6 * (last[3] - last[1])
        return not (higher or smaller)

    def _merged(self, merges=None):
        """Join tracks that look like one pothole that was lost for a moment. merges, if given, collects what was joined."""
        tracks = sorted(self.tracks, key=lambda tr: tr.start)
        out = []
        for tr in tracks:
            target = None
            for prev in reversed(out):
                gap = tr.start - prev.end
                if gap < 0 or gap > config.MERGE_GAP_S:
                    continue
                pred = prev.predict(tr.start)
                near = min(centre_dist(tr.hits[0][1], pred), centre_dist(tr.hits[0][1], prev.hits[-1][1])) / self.diag
                if near <= config.MERGE_CENTER or iou(tr.hits[0][1], pred) >= config.MATCH_IOU:
                    if config.MERGE_FORWARD_ONLY and not self._moved_forward(prev.hits[-1][1], tr.hits[0][1]):
                        continue                   # a pothole you drive towards does not come back higher and smaller: another pothole
                    target = prev
                    break
            if target is None:
                out.append(Track(hits=list(tr.hits), max_area=tr.max_area, best_conf=tr.best_conf, best_frame=tr.best_frame))
            else:
                if merges is not None:
                    merges.append({"t": round(tr.start, 2), "gap_s": round(tr.start - target.end, 2),
                                   "distance": round(min(centre_dist(tr.hits[0][1], target.predict(tr.start)),
                                                         centre_dist(tr.hits[0][1], target.hits[-1][1])) / self.diag, 3)})
                target.hits += tr.hits
                target.max_area = max(target.max_area, tr.max_area)
                if tr.best_conf >= target.best_conf:
                    target.best_conf, target.best_frame = tr.best_conf, tr.best_frame
        return out

    def events(self):
        """Confirmed events, as dicts, in order of appearance. self.report() then explains what was dropped and why."""
        out, merges, rejected = [], [], []
        merged = self._merged(merges)
        for tr in merged:
            few, weak = len(tr.hits) < config.MIN_HITS, tr.best_conf < config.MIN_EVENT_CONF
            if few or weak:
                rejected.append({"t": round(tr.start, 2), "t_end": round(tr.end, 2), "hits": len(tr.hits), "best_conf": round(tr.best_conf, 3),
                                 "reason": "too_few_frames_and_low_confidence" if few and weak else "too_few_frames" if few else "low_confidence"})
                continue
            t, box, conf = max(tr.hits, key=lambda h: (h[2], area(h[1])))   # clearest sighting, for photo and time
            # Severity uses the closest sighting (largest box), because a pothole looks small from far away.
            area_pct = tr.max_area / self.area * 100
            out.append({
                "t": t, "conf": conf, "hits": len(tr.hits), "area_pct": area_pct,
                "severity": severity(area_pct), "box": box, "frame": tr.best_frame,
                "sightings": list(tr.hits),                  # every (t, box, conf), for drawing the event on a video
            })
        out.sort(key=lambda e: e["t"])
        self._last = {"tracks_before_merge": len(self.tracks), "joined_after_gap": len(merges), "tracks_after_merge": len(merged),
                      "rejected": rejected, "merges": merges, "final_events": len(out)}
        return out

    def report(self):
        """What happened to every candidate: counts per stage, the reason for each drop, and what was joined."""
        last = getattr(self, "_last", None)
        if last is None:
            self.events()
            last = self._last
        rej = last["rejected"]
        by = lambda r: sum(1 for x in rej if x["reason"] == r)
        return {
            **self.stats,
            "tracks_before_merge": last["tracks_before_merge"], "joined_after_gap": last["joined_after_gap"],
            "tracks_after_merge": last["tracks_after_merge"],
            "rejected_too_few_frames": by("too_few_frames"), "rejected_low_confidence": by("low_confidence"),
            "rejected_both": by("too_few_frames_and_low_confidence"), "final_events": last["final_events"],
            "settings": {k: getattr(config, k) for k in ("SAMPLE_FPS", "CONF_THRESHOLD", "ROI_TOP", "MIN_HITS", "MIN_EVENT_CONF", "MAX_GAP_S",
                                                          "MATCH_IOU", "MATCH_CENTER", "MERGE_GAP_S", "MERGE_CENTER", "MERGE_FORWARD_ONLY", "DEDUP_OVERLAP")},
            "rejected": rej[:100], "merges": last["merges"][:100],
            # a group dropped by exactly one rule, and close to passing it, is where a threshold deserves a look
            "near_misses": sum(1 for x in rej if (x["reason"] == "too_few_frames" and x["hits"] == config.MIN_HITS - 1)
                               or (x["reason"] == "low_confidence" and x["best_conf"] >= config.MIN_EVENT_CONF - 0.1)),
        }


def regroup(rows, w, h):
    """Group saved detections the same way the website does. rows: [[t, x1, y1, x2, y2, conf], ...] (the dets file).
    Returns (events, report). Used by tools/regroup.py and the tests, so there is one implementation of the grouping."""
    fsi = FSI(w, h)
    by_t = {}
    for t, x1, y1, x2, y2, conf in rows:
        by_t.setdefault(t, []).append((x1, y1, x2, y2, conf))
    for t in sorted(by_t):
        fsi.update(t, by_t[t], None)
    ev = fsi.events()
    return ev, fsi.report()


def severity(area_pct):
    if area_pct > config.LARGE_PCT:
        return "Large"
    if area_pct > config.MEDIUM_PCT:
        return "Medium"
    return "Small"
