"""Facts about a video file: its length, and when it was recorded (needs ffprobe, which ships with FFmpeg)."""
import json
import shutil
import subprocess
from datetime import datetime, timezone

import cv2

from .gps import parse_time_text, utc_year

# iPhone files carry the local recording time with its offset (reliable). The generic container time is next
# (often UTC, but some phones write local time into it), so it comes second.
TIME_KEYS = ("com.apple.quicktime.creationdate", "creation_time")


def _epoch(text):
    """Recording time text -> epoch seconds, or None. Dates before 2015 are treated as 'not set' (many files say 1904 or 1970)."""
    parsed = parse_time_text(text) if text else None
    if not parsed:
        return None
    year = utc_year(parsed[0])           # None for dates that cannot be represented; never raises (fromtimestamp fails before 1970 on Windows)
    return parsed[0] if year is not None and 2015 <= year <= datetime.now(timezone.utc).year + 1 else None


def probe(path):
    """{"duration_s", "start_epoch", "start_text", "start_source", "note"}. Missing values are None, never guessed."""
    out = {"duration_s": None, "start_epoch": None, "start_text": None, "start_source": None, "note": None}
    tags = {}
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_entries",
                                "format=duration:format_tags:stream_tags", str(path)], capture_output=True, text=True, timeout=60)
            info = json.loads(r.stdout or "{}")
            tags = {k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()}
            for st in info.get("streams", []):
                for k, v in (st.get("tags") or {}).items():
                    tags.setdefault(k.lower(), v)
            d = float(info.get("format", {}).get("duration") or 0)
            out["duration_s"] = d if d > 0 else None
        except Exception:
            tags = {}
    if out["duration_s"] is None:                      # no ffprobe, or it could not tell: ask the video decoder
        cap = cv2.VideoCapture(str(path))
        try:
            fps, frames = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            if cap.isOpened() and fps > 0 and frames > 0:
                out["duration_s"] = frames / fps
        finally:
            cap.release()
    found = [(k, tags.get(k), _epoch(tags.get(k))) for k in TIME_KEYS if tags.get(k)]
    for k, text, e in found:
        if e:
            out.update(start_epoch=e, start_text=str(text), start_source=k)
            break
    usable = [f for f in found if f[2]]
    if len(usable) == 2 and abs(usable[0][2] - usable[1][2]) > 120:
        out["note"] = (f"The video file gives two different recording times ({usable[0][1]} and {usable[1][1]}). "
                       f"The first one ({usable[0][0]}) is used.")
    if not usable and not shutil.which("ffprobe"):
        out["note"] = "ffprobe is not installed, so the video's recording time cannot be read."
    return out


def video_start_epoch(path):
    """Kept for older callers: the recording start time, or None."""
    return probe(path)["start_epoch"]
