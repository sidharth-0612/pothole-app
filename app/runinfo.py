"""Facts about HOW a clip was analysed: which code, which model, which settings, which video. Safe to show and to compare.

Nothing here contains a file path, a user name or a secret. Two runs that differ somewhere can be compared field by field
(tools/compare_runs.py) to find the first stage where they diverge.
"""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import cv2

from . import config

_cache = {}
SETTING_KEYS = ("DETECTOR", "CONF_THRESHOLD", "IMGSZ", "SAMPLE_FPS", "ROI_TOP", "MIN_HITS", "MIN_EVENT_CONF", "MAX_GAP_S", "MATCH_IOU",
                "MATCH_CENTER", "MERGE_GAP_S", "MERGE_CENTER", "MERGE_FORWARD_ONLY", "DEDUP_OVERLAP", "LARGE_PCT", "MEDIUM_PCT")


def build_id():
    """Short fingerprint of the application's own code. Two installs with the same id run the same code."""
    if "build" not in _cache:
        h = hashlib.sha256()
        for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
            h.update(p.name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))          # the same on Windows and Linux checkouts
        _cache["build"] = h.hexdigest()[:10]
    return _cache["build"]


def settings():
    s = {k: getattr(config, k) for k in SETTING_KEYS}
    s["IMGSZ"] = config.IMGSZ or None
    return s


def settings_id(s=None):
    return hashlib.sha256(json.dumps(s or settings(), sort_keys=True, default=str).encode()).hexdigest()[:10]


def model_info(path=None):
    """File name, size and a content fingerprint of the weights (not the folder they are in)."""
    p = Path(path or config.MODEL_PATH)
    if not p.is_file():
        return {"name": p.name, "found": False}
    st = p.stat()
    key = ("model", str(p), st.st_size, st.st_mtime_ns)
    if key not in _cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _cache[key] = {"name": p.name, "found": True, "bytes": st.st_size, "id": h.hexdigest()[:12]}
    return _cache[key]


def versions():
    out = {"python": platform.python_version(), "opencv": cv2.__version__}
    for pkg in ("ultralytics", "torch"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def video_identity(path, duration=None, fps=None, size=None):
    """Enough to tell whether two runs saw the same video: size and a fingerprint of its first and last megabyte."""
    p = Path(path)
    n = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(1 << 20))
        if n > 2 << 20:
            f.seek(n - (1 << 20))
            h.update(f.read(1 << 20))
    h.update(str(n).encode())
    return {"id": h.hexdigest()[:12], "bytes": n, "duration_s": None if duration is None else round(duration, 2),
            "fps": None if fps is None else round(fps, 3), "frame_size": size}


def run_report(video_path, res, events, det=None):
    """Everything about one analysis run, in one dict: identity, model, settings and the stage-by-stage funnel."""
    s = settings()
    imgsz = getattr(det, "imgsz", None)
    return {
        "run": {"build": build_id(), "model": model_info() if config.DETECTOR != "mock" else {"name": "mock detector", "found": True},
                "settings": s, "settings_id": settings_id(s), "effective_imgsz": imgsz, "versions": versions(),
                "video": video_identity(video_path, res["duration"], res["fps"], [res["w"], res["h"]])},
        "funnel": {**res["fsi"].report(), "frames_sampled": res["sampled"], "frames_in_video": res["frames"], "video_seconds": round(res["duration"], 2),
                   "detections_saved_to_file": len(res["raw"]), "detector": config.DETECTOR},
        "events": [{"t": round(e["t"], 2), "severity": e["severity"], "conf": round(e["conf"], 3), "hits": e["hits"]} for e in events],
    }
