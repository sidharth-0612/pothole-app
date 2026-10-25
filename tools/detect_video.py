"""Run the pothole model on one video and write an annotated copy, a CSV and a photo per pothole.

This is the stand-alone version of what the website does. It calls the same frame loop (app/analysis.py), the same
grouping (app/fsi.py) and the same settings (app/config.py), so for the same video, weights and settings the counts match.
It also writes <name>_run.json, the same report the website keeps for each clip, so the two can be compared.

Run it from the pothole-app folder, with the conda environment active:

    python tools/detect_video.py --video C:\\path\\to\\IMG_5594.MOV

Writes next to the video:  <name>_detected.mp4,  <name>_potholes.csv,  <name>_potholes\\1.jpg, 2.jpg ...
Only potholes that count as events are drawn, each with its number, so the video matches the CSV.
"""
import argparse
import bisect
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config                      # noqa: E402
from app import analysis, runinfo            # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default=config.MODEL_PATH)
    ap.add_argument("--stride", type=int, help="REMOVED: frames are now chosen by time exactly as on the website. Use --sample-fps to experiment.")
    ap.add_argument("--sample-fps", type=float, help="frames analysed per second of video (default: SAMPLE_FPS from app/config.py, the website's value)")
    ap.add_argument("--out", help="output folder (default: next to the video)")
    ap.add_argument("--mock", action="store_true", help="test with the dark-blob detector instead of YOLO")
    a = ap.parse_args()
    if a.stride:
        sys.exit("--stride was removed. It made this tool analyse different frames from the website, so the counts differed.\n"
                 f"Frames are now chosen by time, {config.SAMPLE_FPS:g} per second, the same as the website. Use --sample-fps N to experiment.")
    if a.sample_fps:
        config.SAMPLE_FPS = a.sample_fps
        print(f"NOTE: --sample-fps {a.sample_fps:g} differs from the website's {os.getenv('SAMPLE_FPS', '5')}. Counts will not match the website.")

    video = Path(a.video)
    if not video.is_file():
        sys.exit(f"Video not found: {video}")
    out_dir = Path(a.out) if a.out else video.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    snaps = out_dir / f"{stem}_potholes"
    snaps.mkdir(exist_ok=True)

    if a.mock:
        config.DETECTOR = "mock"
    config.MODEL_PATH = a.weights
    from app import detector                 # noqa: E402
    det = detector.get_detector()

    # Pass 1: the same frame loop the website uses (app/analysis.py).
    t0 = time.time()

    def progress(idx, total, sampled):
        done = idx / total if total else 0
        eta = (time.time() - t0) / done * (1 - done) if done else 0
        print(f"  {idx}/{total or '?'} frames, about {eta / 60:.1f} min left", flush=True)

    try:
        res = analysis.analyse(video, det, progress)
    except analysis.VideoError as exc:
        sys.exit(str(exc))
    fsi, w, h, fps = res["fsi"], res["w"], res["h"], res["fps"]
    slot_of_t = res["slots"]
    sampled_idx = sorted(slot_of_t.values())

    # Same grouping as the website. Number the events in the order they happen.
    events = fsi.events()
    for n, e in enumerate(events, 1):
        e["n"] = n
    draw_at = {}                             # frame index -> [(number, box, conf)]
    for e in events:
        for t, box, conf in e["sightings"]:
            draw_at.setdefault(slot_of_t.get(round(t, 4), -1), []).append((e["n"], box, conf))
    snap_slot = {slot_of_t.get(round(e["t"], 4), -1): e for e in events}

    # Pass 2: write the video with only the real events drawn. A box is held until the next analysed frame.
    cap = cv2.VideoCapture(str(video))
    raw_path = out_dir / f"{stem}_detected_raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = bisect.bisect_right(sampled_idx, idx) - 1          # the last analysed frame at or before this one
        slot = sampled_idx[k] if k >= 0 else -1
        for n, box, conf in draw_at.get(slot, []):
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"#{n} {conf:.2f}", (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if idx == slot and slot in snap_slot and snap_slot[slot]["n"] == n:
                cv2.imwrite(str(snaps / f"{n}.jpg"), frame)
        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()

    final = out_dir / f"{stem}_detected.mp4"
    if shutil.which("ffmpeg"):               # H.264 plays in every browser and player
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", str(final)])
        if r.returncode == 0:
            raw_path.unlink()
        else:
            raw_path.replace(final)
    else:
        raw_path.replace(final)

    csv_path = out_dir / f"{stem}_potholes.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "severity_estimate", "frames_seen", "max_conf", "first_s", "last_s", "best_s",
                     "area_pct", "x1", "y1", "x2", "y2"])
        for e in events:
            s = e["sightings"]
            wr.writerow([e["n"], e["severity"], e["hits"], round(e["conf"], 2), round(s[0][0], 2), round(s[-1][0], 2),
                         round(e["t"], 2), round(e["area_pct"], 2), *(round(v) for v in e["box"])])

    report = runinfo.run_report(video, res, events, det)
    run_path = out_dir / f"{stem}_run.json"
    run_path.write_text(json.dumps(report, indent=1))
    f = report["funnel"]
    print(f"\nFrames {w}x{h}, {res['sampled']} of {res['frames']} frames analysed ({config.SAMPLE_FPS:g} per second, the website's way)")
    print(f"Build {report['run']['build']}, model {report['run']['model'].get('name')} {report['run']['model'].get('id', '')}, settings {report['run']['settings_id']}, video {report['run']['video']['id']}")
    print(f"Candidate boxes {f['candidates']} -> groups {f['tracks_before_merge']} -> after joining {f['tracks_after_merge']} -> "
          f"dropped {f['rejected_too_few_frames'] + f['rejected_low_confidence'] + f['rejected_both']} -> events {f['final_events']}")
    print(f"Run report (compare with the website's: python tools/compare_runs.py a.json b.json): {run_path}")
    print(f"Groups before the filters: {len(fsi.tracks)} (the old 'candidate events' number)")
    print(f"Confirmed potholes: {len(events)}")
    print(Counter(e["severity"] for e in events))
    print(f"Video: {final}\nCSV:   {csv_path}\nPhotos: {snaps}")


main()
