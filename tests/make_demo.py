"""Make a synthetic test video (dark boxes standing in for potholes) and a matching GPS log.

Only for testing the pipeline with DETECTOR=mock. It says nothing about real model accuracy.
Usage:  python tests/make_demo.py  [output_dir]
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_data")
out.mkdir(parents=True, exist_ok=True)
W, H, FPS, SECONDS = 640, 360, 30, 40

# (start second, how long it stays in view, final box width, final box height)
POTHOLES = [(5, 1.5, 140, 100), (12, 1.5, 90, 60), (20, 1.5, 45, 30), (31, 1.5, 130, 95)]

rng = np.random.default_rng(1)
vw = cv2.VideoWriter(str(out / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(FPS * SECONDS):
    t = i / FPS
    frame = np.full((H, W, 3), 115, np.uint8)
    frame += rng.integers(0, 12, (H, W, 3), dtype=np.uint8)
    cv2.line(frame, (W // 2, H), (W // 2, 0), (200, 200, 200), 3)
    for start, length, bw, bh in POTHOLES:
        if start <= t <= start + length:
            p = (t - start) / length                      # 0 far away, 1 close to the car
            w, h = int(bw * (0.5 + 0.5 * p)), int(bh * (0.5 + 0.5 * p))
            cx, cy = W // 2 - 90, int(120 + 150 * p)
            cv2.rectangle(frame, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (15, 15, 15), -1)
    vw.write(frame)
vw.release()

# GPS: one point per second, heading from Hyderabad toward Warangal (north-east) at about 40 km/h
t0 = datetime(2026, 10, 17, 9, 0, 0, tzinfo=timezone.utc)
lat, lon = 17.3850, 78.4867
gpx = ['<?xml version="1.0"?><gpx version="1.1" creator="demo"><trk><trkseg>']
for s in range(SECONDS + 1):
    ts = (t0 + timedelta(seconds=s)).isoformat().replace("+00:00", "Z")
    gpx.append(f'<trkpt lat="{lat:.6f}" lon="{lon:.6f}"><time>{ts}</time></trkpt>')
    lat += 0.000065
    lon += 0.000085
gpx.append("</trkseg></trk></gpx>")
(out / "demo.gpx").write_text("".join(gpx))
print("wrote", out / "demo.mp4", "and", out / "demo.gpx")

# ---- extra test files (need ffmpeg) ----
import shutil
import subprocess
if shutil.which("ffmpeg"):
    src = str(out / "demo.mp4")
    run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)
    # variable frame rate: drop 2 of every 5 frames but keep the original timestamps
    run("-i", src, "-vf", "select='lt(mod(n,5),3)'", "-fps_mode", "passthrough", "-c:v", "libx264", str(out / "demo_vfr.mp4"))
    # video whose own clock says it started 2 s after the GPS log did (GPS starts 09:00:00, video 09:00:02)
    run("-i", src, "-c", "copy", "-metadata", "creation_time=2026-10-17T09:00:02Z", str(out / "demo_clock.mp4"))
    print("wrote demo_vfr.mp4 and demo_clock.mp4")
# a GPS log that stops 21 s into a 40 s video
pts = gpx[1:-1][:22]
(out / "demo_short.gpx").write_text(gpx[0] + "".join(pts) + gpx[-1])
print("wrote demo_short.gpx")
