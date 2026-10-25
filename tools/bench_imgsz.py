"""Compare YOLO inference sizes on your own footage before choosing IMGSZ.

    python tools/bench_imgsz.py weights/v7.pt my_video.mp4 [640 960] [--frames 150]

For every size it prints detections, frames with a detection, milliseconds per frame and peak GPU memory.
Look at the same video with the detections drawn (see --save) before deciding which size is better:
more detections is not automatically better.
"""
import sys
import time
from pathlib import Path

import cv2

import argparse
ap = argparse.ArgumentParser(description="Compare YOLO inference sizes on your own footage.")
ap.add_argument("weights")
ap.add_argument("video")
ap.add_argument("sizes", nargs="*", type=int, default=[640, 960])
ap.add_argument("--frames", type=int, default=150)
ap.add_argument("--save", action="store_true", help="write annotated frames to bench_<size>/")
args = ap.parse_args()
weights, video, sizes, n_frames, save = args.weights, args.video, args.sizes, args.frames, args.save
conf = 0.25

from ultralytics import YOLO       # noqa: E402

model = YOLO(weights)
trained = ((getattr(model, "ckpt", None) or {}).get("train_args") or {}).get("imgsz")
print(f"weights trained at imgsz={trained}")

# take frames spread through the video, not just the start
cap = cv2.VideoCapture(video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
step = max(1, total // n_frames) if total else 6
frames = []
for i in range(0, total or 10**9, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
    if len(frames) >= n_frames:
        break
print(f"{len(frames)} frames sampled from {video}\n")

try:
    import torch
    cuda = torch.cuda.is_available()
except Exception:
    cuda = False

print(f"{'imgsz':>6} {'detections':>11} {'frames hit':>11} {'ms/frame':>9} {'peak GPU MB':>12}")
for sz in sizes:
    model.predict(frames[0], imgsz=sz, conf=conf, verbose=False)      # warm-up
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0, dets, hit = time.time(), 0, 0
    for k, f in enumerate(frames):
        r = model.predict(f, imgsz=sz, conf=conf, verbose=False)[0]
        n = len(r.boxes)
        dets += n
        hit += n > 0
        if save and n:
            out = Path(f"bench_{sz}"); out.mkdir(exist_ok=True)
            cv2.imwrite(str(out / f"{k:04d}.jpg"), r.plot())
    if cuda:
        torch.cuda.synchronize()
    ms = (time.time() - t0) / len(frames) * 1000
    mem = f"{torch.cuda.max_memory_allocated() / 1e6:.0f}" if cuda else "cpu"
    print(f"{sz:>6} {dets:>11} {hit:>11} {ms:>9.1f} {mem:>12}")
