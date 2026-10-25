"""Settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
UPLOADS = DATA / "uploads"
SNAPS = DATA / "snaps"
DB_PATH = DATA / "pothole.db"
for p in (DATA, UPLOADS, SNAPS):
    p.mkdir(parents=True, exist_ok=True)

# "yolo" runs your trained weights. "mock" finds dark blobs, only for testing the pipeline.
DETECTOR = os.getenv("DETECTOR", "yolo")
MODEL_PATH = os.getenv("MODEL_PATH", str(ROOT / "weights" / "v7.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.40"))   # weakest detection kept, so a pothole can be followed while it is still faint
# Inference size. Empty means "use the size the weights were trained at" (read from the .pt file), else 640.
IMGSZ = os.getenv("IMGSZ", "").strip()
AFTER = DATA / "after"       # after-repair photos from vendors
AFTER.mkdir(parents=True, exist_ok=True)
DETS = DATA / "dets"          # raw detections per clip, so FSI settings can be re-tuned without re-running YOLO
DETS.mkdir(parents=True, exist_ok=True)
GPS_EDGE_TOLERANCE_S = 1.5    # an event this far outside the GPS log still gets the nearest fix
# GPS checks. A "gap" is a stretch with no usable fixes. Where the vehicle was moving, nothing is placed inside it.
GPS_MIN_POINTS = int(os.getenv("GPS_MIN_POINTS", "5"))            # fewer usable points than this: the log is refused
GPS_MIN_DURATION_S = float(os.getenv("GPS_MIN_DURATION_S", "5"))  # a shorter log is refused
GPS_MIN_MOVE_M = float(os.getenv("GPS_MIN_MOVE_M", "50"))         # a log that moves less than this is not a drive
GPS_GAP_WARN_S = float(os.getenv("GPS_GAP_WARN_S", "5"))          # a step longer than this is listed as a gap
GPS_MAX_INTERP_GAP_S = float(os.getenv("GPS_MAX_INTERP_GAP_S", "10"))  # a moving step longer than this is not interpolated
GPS_STOP_M = float(os.getenv("GPS_STOP_M", "25"))                 # a long pause that moves less than this is a stop, and is trusted
GPS_STOP_MAX_S = float(os.getenv("GPS_STOP_MAX_S", "600"))        # ...for up to this long
GPS_MAX_SPEED_MS = float(os.getenv("GPS_MAX_SPEED_MS", "70"))     # a faster step (252 km/h) is a GPS glitch
STAGE_KEEP_S = 6 * 3600                                           # an upload that was never started is discarded after this
TOKEN_HOURS = 12

# Frame sampling and FSI event grouping. Tune these on a real test video.
SAMPLE_FPS = float(os.getenv("SAMPLE_FPS", "5"))      # frames analysed per second of video
MIN_HITS = int(os.getenv("MIN_HITS", "3"))            # sampled frames needed to confirm an event
MAX_GAP_S = float(os.getenv("MAX_GAP_S", "0.6"))      # seconds a pothole may vanish and still be the same event
MATCH_IOU = float(os.getenv("MATCH_IOU", "0.10"))
MATCH_CENTER = float(os.getenv("MATCH_CENTER", "0.15"))  # max centre distance, as a share of frame diagonal
MERGE_GAP_S = float(os.getenv("MERGE_GAP_S", "2.0"))    # a pothole that vanishes up to this long and reappears where it should be is still one event
MERGE_CENTER = float(os.getenv("MERGE_CENTER", "0.25"))  # how far from the predicted spot it may reappear, as a share of the frame diagonal
MERGE_FORWARD_ONLY = os.getenv("MERGE_FORWARD_ONLY", "0") == "1"  # 1 = only join a lost pothole to one that reappears lower or bigger, never higher or smaller. Off until tested on real footage
DEDUP_OVERLAP = float(os.getenv("DEDUP_OVERLAP", "0.6"))  # two boxes in one frame overlapping this much (share of the smaller box) are one pothole
MIN_EVENT_CONF = float(os.getenv("MIN_EVENT_CONF", "0.70"))  # an event needs at least one sighting this confident. 0 = off. Tune with tools/regroup.py
ROI_TOP = float(os.getenv("ROI_TOP", "0.35"))            # ignore boxes centred in the top part of the frame (sky, trees). 0 = off

# Severity by bounding box area as a percentage of the frame.
LARGE_PCT = 5.0
MEDIUM_PCT = 2.0

# Demo accounts. Replace for anything beyond the college demo.
DEMO_USERS = [
    ("user", "user123", "user"),
    ("user2", "user123", "user"),
    ("municipal", "municipal123", "municipal"),
    ("vendor1", "vendor123", "vendor"),
    ("vendor2", "vendor123", "vendor"),
]
