"""Read a GPS log (GPX, CSV or JSON), check it, and give a trustworthy position for any moment of the video.

Three ideas run through this file:

* A log is checked before anything expensive happens. Unusable files are refused with a message that says what is wrong.
  Problems that do not make the file useless (a few bad points, a gap) are reported as warnings.
* A track keeps its original timestamps (seconds since its first fix, plus the real clock time of that first fix).
  Matching it to a video is a separate step that adds one offset (see sync.py).
* A position is only given where the track really covers the moment. Inside a gap where the vehicle was moving, or
  outside the track, there is no position, not a guessed one.
"""
import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np

from . import config

LAT_KEYS = ("lat", "latitude")
LON_KEYS = ("lon", "lng", "long", "longitude")
TIME_KEYS = ("t", "time", "timestamp", "ts", "elapsed", "datetime")
MAX_FILE_BYTES = 30 * 1024 * 1024


class GpsError(ValueError):
    """The GPS file cannot be used. The message is written for the person who uploaded it."""


# ---------------------------------------------------------------- time
_ISO = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?\s*(Z|z|[+-]\d{2}(?::?\d{2})?)?\s*$")


_EPOCH0 = datetime(1970, 1, 1, tzinfo=timezone.utc)


def utc_from_epoch(epoch):
    """Epoch seconds -> aware UTC datetime. Unlike datetime.fromtimestamp this works for dates before 1970 on Windows too,
    where fromtimestamp raises OSError for them. Raises OverflowError/ValueError for absurd values."""
    return _EPOCH0 + timedelta(seconds=float(epoch))


def utc_year(epoch):
    """The calendar year of an epoch time, or None if it is not a representable date. Never raises."""
    try:
        return utc_from_epoch(epoch).year
    except (OverflowError, ValueError, OSError, TypeError):
        return None


def parse_time_text(text):
    """ISO 8601 text -> (epoch seconds, has_time_zone), or None.

    Written by hand because datetime.fromisoformat on Python 3.10 cannot read "+0530" (the form iPhones write) and
    behaves differently on newer versions. This gives the same answer everywhere. Text without a zone is read as UTC.
    """
    m = _ISO.match(str(text))
    if not m:
        return None
    y, mo, d, h, mi, s, frac, tz = m.groups()
    try:
        micro = int((frac or "0")[:6].ljust(6, "0"))
        stamp = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s or 0), micro, tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None
    shift = 0
    if tz and tz not in "Zz":
        digits = tz[1:].replace(":", "")
        hh, mm = int(digits[:2]), int(digits[2:4] or 0)
        if hh > 14 or mm > 59:
            return None
        shift = (-1 if tz[0] == "-" else 1) * (hh * 3600 + mm * 60)
    return stamp - shift, bool(tz)


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _to_time(v):
    """A time cell -> (seconds, no_zone). Numbers are seconds, or epoch milliseconds when huge. (None, False) if unreadable."""
    if v is None or str(v).strip() == "":
        return None, False
    x = _num(v)
    if x is not None:
        return (x / 1000.0 if x > 1e11 else x), False
    parsed = parse_time_text(v)
    if parsed is None:
        return None, False
    return parsed[0], not parsed[1]


def _pick(d, keys):
    low = {str(k).strip().lower(): v for k, v in d.items()}
    for k in keys:
        if k in low:
            return low[k]
    return None


# ---------------------------------------------------------------- reading the file
def _rows_gpx(text):
    if "<!ENTITY" in text:                                  # nothing legitimate needs this, and it can be abused
        raise GpsError("This GPX file contains entity definitions, which are not allowed.")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        raise GpsError("This is not a readable GPX file (the XML is broken). Export the track from the logger again.") from None
    pts = [el for el in root.iter() if el.tag.split("}")[-1] == "trkpt"]
    if not pts:
        kinds = {el.tag.split("}")[-1] for el in root.iter()}
        if kinds & {"rtept", "wpt"}:
            raise GpsError("This GPX holds a planned route or waypoints, not a recorded track, so it has no timestamps. "
                           "Export the recorded track instead.")
        raise GpsError("The GPX file has no track points. The logger most likely saved an empty track (it had no movement "
                       "or no location fix). Record again, keep it running while driving, and check the file has <trkpt> entries.")
    rows = []
    for el in pts:
        when = None
        for ch in el:
            if ch.tag.split("}")[-1] == "time":
                when = ch.text
        rows.append((when, el.attrib.get("lat"), el.attrib.get("lon")))
    return rows


def _rows_dicts(items, what):
    rows, seen = [], False
    for d in items:
        if not isinstance(d, dict):
            continue
        seen = True
        rows.append((_pick(d, TIME_KEYS), _pick(d, LAT_KEYS), _pick(d, LON_KEYS)))
    if not seen:
        raise GpsError(f"The {what} file has no rows with lat and lon values.")
    return rows


def read_rows(data: bytes, filename: str = ""):
    """Raw (time, lat, lon) cells from a GPX, CSV or JSON file. Raises GpsError if it cannot be read at all."""
    if not data or not data.strip():
        raise GpsError("The GPS file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise GpsError("The GPS file is larger than 30 MB. A track of a few hours is far smaller than that.")
    text = data.decode("utf-8-sig", errors="replace").strip()
    name = filename.lower()
    if "\x00" in text[:2000]:
        raise GpsError("This does not look like a text GPS file (GPX, CSV or JSON).")
    if name.endswith(".gpx") or text.startswith("<"):
        return _rows_gpx(text)
    if name.endswith(".json") or text[:1] in "[{":
        try:
            obj = json.loads(text)
        except ValueError:
            raise GpsError("This JSON file is not valid JSON.") from None
        if isinstance(obj, dict):
            obj = obj.get("points") or obj.get("trail") or obj.get("track") or []
        if not isinstance(obj, list):
            raise GpsError("The JSON GPS file should be a list of points, or an object with a 'points' list.")
        return _rows_dicts(obj, "JSON")
    try:
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        fields = {str(f).strip().lower() for f in (reader.fieldnames or [])}
    except csv.Error:
        raise GpsError("The CSV file could not be read.") from None
    if not (fields & set(LAT_KEYS)) or not (fields & set(LON_KEYS)):
        raise GpsError("A CSV GPS file needs a header row with lat and lon columns, and a time column. "
                       "A GPX file from a logger app is the easiest option.")
    return _rows_dicts(rows, "CSV")


# ---------------------------------------------------------------- geometry
def haversine_km(a_lat, a_lon, b_lat, b_lon):
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


def length_km(track):
    return sum(haversine_km(track[i][1], track[i][2], track[i + 1][1], track[i + 1][2]) for i in range(len(track) - 1))


def max_gap_s(track):
    """Longest time between two neighbouring fixes."""
    return max((track[i + 1][0] - track[i][0] for i in range(len(track) - 1)), default=0.0)


def shift(track, offset_s):
    """Express the track in video time. A positive offset means the log started after the video."""
    return [(t + offset_s, la, lo) for t, la, lo in track]


def edge_kinds(track):
    """How far each step from one fix to the next can be trusted.

    ok       normal step, safe to draw and to interpolate
    stopped  a long pause with almost no movement: the vehicle stood still, so its position is known
    missing  a long time with real movement: the path in between is unknown
    jump     a position change too fast to be a vehicle: a GPS glitch
    """
    kinds = []
    for i in range(len(track) - 1):
        dt = track[i + 1][0] - track[i][0]
        dist = haversine_km(track[i][1], track[i][2], track[i + 1][1], track[i + 1][2]) * 1000.0
        if dist > 30 and (dt <= 0 or dist / dt > config.GPS_MAX_SPEED_MS):
            kinds.append("jump")
        elif dt <= config.GPS_MAX_INTERP_GAP_S:
            kinds.append("ok")
        elif dist < config.GPS_STOP_M and dt <= config.GPS_STOP_MAX_S:
            kinds.append("stopped")
        else:
            kinds.append("missing")
    return kinds


TRUSTED = ("ok", "stopped")


def fmt_s(x):
    x = int(round(x))
    if x < 90:
        return f"{x} s"
    if x < 3600:
        return f"{x // 60} min {x % 60} s" if x % 60 else f"{x // 60} min"
    return f"{x // 3600} h {x % 3600 // 60} min"


# ---------------------------------------------------------------- checking a log
def analyse(rows):
    """Check raw rows. Returns (track, abs_start, report); raises GpsError if the log cannot be used.

    track is [(seconds since the first fix, lat, lon)] in time order. abs_start is the real clock time of the first fix
    (epoch seconds) when the log has one, else None. Timestamps are never rewritten, only sorted and de-duplicated.
    """
    if not rows:
        raise GpsError("The GPS file has no points.")
    raw_n = len(rows)
    pts, bad_coord, no_time, naive = [], 0, 0, 0
    for traw, la, lo in rows:
        lat, lon = _num(la), _num(lo)
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
            bad_coord += 1
            continue
        t, no_zone = _to_time(traw)
        if t is None:
            no_time += 1
            continue
        naive += bool(no_zone)
        pts.append((t, lat, lon))
    if not pts:
        if bad_coord == raw_n:
            raise GpsError(f"None of the {raw_n} points has a valid latitude and longitude "
                           "(latitude must be between -90 and 90, longitude between -180 and 180).")
        raise GpsError("The GPS points have no readable timestamps. Without time, the track cannot be matched to the video. "
                       "Export a GPX that includes time (almost every logger does), or add a time column to the CSV.")

    reordered = sum(1 for i in range(1, len(pts)) if pts[i][0] < pts[i - 1][0])
    if reordered > 0.2 * len(pts):
        raise GpsError(f"The timestamps are out of order in {reordered} of {len(pts)} places, so the file looks damaged.")
    pts.sort(key=lambda p: p[0])
    keep, dup = [], 0
    for p in pts:
        if keep and p[0] <= keep[-1][0]:
            dup += 1
            continue
        keep.append(p)
    pts = keep

    reasons = ", ".join(x for x in (f"{bad_coord} invalid coordinates" if bad_coord else "", f"{no_time} without a readable time" if no_time else "",
                                    f"{dup} repeated timestamps" if dup else "") if x)
    if len(pts) < config.GPS_MIN_POINTS:
        raise GpsError(f"Only {len(pts)} usable GPS points ({raw_n} in the file{', ' + reasons if reasons else ''}). "
                       f"At least {config.GPS_MIN_POINTS} are needed. Record a longer track.")
    t0 = pts[0][0]
    duration = pts[-1][0] - t0
    if duration < config.GPS_MIN_DURATION_S:
        raise GpsError(f"The GPS track lasts only {duration:.0f} s. Record while driving for the whole video.")
    track = [(t - t0, la, lo) for t, la, lo in pts]
    abs_start = t0 if t0 > 1e8 else None            # a real clock time, not seconds counted from a start

    kinds = edge_kinds(track)
    dists = [haversine_km(track[i][1], track[i][2], track[i + 1][1], track[i + 1][2]) * 1000.0 for i in range(len(track) - 1)]
    steps = [track[i + 1][0] - track[i][0] for i in range(len(track) - 1)]
    path_m = sum(d for d, k in zip(dists, kinds) if k != "jump")
    if path_m < config.GPS_MIN_MOVE_M:
        raise GpsError(f"The GPS track barely moves ({path_m:.0f} m in {duration:.0f} s), so it does not look like a drive. "
                       "Check that the logger was recording while the vehicle was moving and that location access was allowed.")
    speeds = [d / s for d, s, k in zip(dists, steps, kinds) if k == "ok" and s > 0]

    gaps, missing_s, stops = [], 0.0, 0
    for i, k in enumerate(kinds):
        if steps[i] > config.GPS_GAP_WARN_S or k in ("missing", "jump"):
            gaps.append({"at": round(track[i][0], 1), "seconds": round(steps[i], 1), "moved_m": round(dists[i]), "kind": k})
        if k == "missing":
            missing_s += steps[i]
        if k == "stopped":
            stops += 1
    jumps = kinds.count("jump")
    n_missing = kinds.count("missing")
    median_step = float(np.median(steps))
    segments = 1 + sum(1 for k in kinds if k in ("missing", "jump"))
    clock_year = utc_year(abs_start) if abs_start else None
    clock_ok = clock_year is not None and 2015 <= clock_year <= datetime.now(timezone.utc).year + 1

    warnings = []
    if bad_coord:
        warnings.append(f"{bad_coord} point(s) with invalid coordinates were ignored.")
    if no_time:
        warnings.append(f"{no_time} point(s) without a readable time were ignored.")
    if dup:
        warnings.append(f"{dup} point(s) repeated an earlier timestamp and were ignored.")
    if reordered:
        warnings.append(f"{reordered} point(s) were out of time order and were sorted.")
    if naive:
        warnings.append("Some times have no time zone. UTC was assumed.")
    if n_missing:
        warnings.append(f"No GPS for {fmt_s(missing_s)} in {n_missing} place(s) while the vehicle was moving "
                        f"(longest {fmt_s(max(s for s, k in zip(steps, kinds) if k == 'missing'))}). "
                        "Potholes inside those gaps will have no location, and the route is drawn in separate pieces.")
    if jumps:
        warnings.append(f"{jumps} position jump(s) faster than {config.GPS_MAX_SPEED_MS * 3.6:.0f} km/h were found. "
                        "These look like GPS errors. The route is broken there and nothing is placed across them.")
    if median_step > config.GPS_GAP_WARN_S:
        warnings.append(f"The log records a point only every {median_step:.0f} s, which is sparse for a moving vehicle.")
    if path_m < 200:
        warnings.append(f"The track moves only {path_m:.0f} m.")
    if abs_start and not clock_ok:
        warnings.append(f"The GPS clock reads the year {clock_year}, which does not look like a real recording time, "
                        "so it cannot be matched to the video's clock automatically.")
    if not abs_start:
        warnings.append("The log has no real clock time (only elapsed seconds), so it cannot be matched to the video by clock.")

    report = {
        "raw_points": raw_n, "valid_points": len(track),
        "ignored": {"bad_coordinates": bad_coord, "no_time": no_time, "repeated_time": dup, "reordered": reordered},
        "duration_s": round(duration, 1), "distance_km": round(path_m / 1000.0, 3),
        "avg_speed_kmh": round(path_m / duration * 3.6, 1) if duration else 0.0,
        "max_speed_kmh": round(max(speeds) * 3.6, 1) if speeds else 0.0,
        "median_step_s": round(median_step, 2),
        "start_epoch": abs_start, "end_epoch": (abs_start + duration) if abs_start else None,
        "clock_ok": clock_ok, "clock_year": clock_year, "naive_times": bool(naive),
        "gaps": gaps[:60], "gap_count": len(gaps), "missing_s": round(missing_s, 1), "missing_places": n_missing,
        "stops": stops, "jumps": jumps, "segments": segments,
        "start": [track[0][1], track[0][2]], "end": [track[-1][1], track[-1][2]],
        "warnings": warnings,
    }
    return track, abs_start, report


def read_log(data: bytes, filename: str = ""):
    """Read and check a GPS file. Returns (track, abs_start, report) or raises GpsError."""
    return analyse(read_rows(data, filename))


# ---------------------------------------------------------------- using a track
class Interpolator:
    """Position at a moment of the video, only where the track really covers it. Times are video time."""

    def __init__(self, track, edge_tolerance_s=None):
        self.t = np.array([p[0] for p in track], dtype=float)
        self.lat = np.array([p[1] for p in track], dtype=float)
        self.lon = np.array([p[2] for p in track], dtype=float)
        self.kinds = edge_kinds(track)
        self.tol = config.GPS_EDGE_TOLERANCE_S if edge_tolerance_s is None else edge_tolerance_s

    def locate(self, t):
        """(lat, lon, reason). reason is None when the position can be trusted, "outside_track" when the moment is
        before the first fix or after the last one (beyond a small tolerance), or "gap" inside a stretch with no
        usable fixes where the vehicle was moving."""
        if t < self.t[0] - self.tol or t > self.t[-1] + self.tol:
            return None, None, "outside_track"
        if t <= self.t[0]:
            return float(self.lat[0]), float(self.lon[0]), None
        if t >= self.t[-1]:
            return float(self.lat[-1]), float(self.lon[-1]), None
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        if t == self.t[i]:                       # exactly on a real fix: that position is known, even at the edge of a gap
            return float(self.lat[i]), float(self.lon[i]), None
        if self.kinds[i] not in TRUSTED:
            return None, None, "gap"
        f = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        return (float(self.lat[i] + (self.lat[i + 1] - self.lat[i]) * f),
                float(self.lon[i] + (self.lon[i + 1] - self.lon[i]) * f), None)

    def coverage(self, duration):
        """Share of the video (0 to 1) that has a trustworthy position."""
        if duration <= 0:
            return 0.0
        total = 0.0
        for i, k in enumerate(self.kinds):
            if k in TRUSTED:
                total += max(0.0, min(duration, self.t[i + 1]) - max(0.0, self.t[i]))
        return min(1.0, total / duration)

    def blind_intervals(self):
        """Video-time stretches inside the track that have no trustworthy position."""
        return [[round(float(self.t[i]), 2), round(float(self.t[i + 1]), 2)] for i, k in enumerate(self.kinds) if k not in TRUSTED]


def route_segments(track, max_points=3000):
    """The track as separate pieces, broken wherever it cannot be trusted, each as [[t, lat, lon], ...].

    Used to draw the route: nothing is drawn across a gap or a jump. A long piece is thinned evenly.
    """
    pieces, cur = [], [track[0]]
    for i, k in enumerate(edge_kinds(track)):
        if k in TRUSTED:
            cur.append(track[i + 1])
        else:
            pieces.append(cur)
            cur = [track[i + 1]]
    pieces.append(cur)
    total = sum(len(p) for p in pieces)
    if total > max_points:
        out = []
        for p in pieces:
            n = max(2, int(len(p) * max_points / total))
            if len(p) > n:
                idx = np.linspace(0, len(p) - 1, n).astype(int)
                p = [p[j] for j in idx]
            out.append(p)
        pieces = out
    return [[[round(t, 2), round(la, 6), round(lo, 6)] for t, la, lo in p] for p in pieces]
