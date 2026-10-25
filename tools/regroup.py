"""Tune the event grouping on real footage without running YOLO again.

1. Upload a clip. The app saves every detection to data/dets/clip_<id>.json.
2. Watch the video and write down when each real pothole is visible, one time in seconds per line, in truth.csv.
3. Run:   python tools/regroup.py data/dets/clip_1.json truth.csv
   (without truth.csv it only prints what each stage did to this clip)

It tries many MIN_HITS / MAX_GAP_S / MERGE_GAP_S / MIN_EVENT_CONF values and prints how many real potholes were found (TP),
how many events were false alarms (FP) and how many real potholes were missed (FN).
A confirmed event counts as correct when its time is within TOL seconds of a truth time.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config                       # noqa: E402
from app.fsi import regroup                  # noqa: E402

TOL = 2.0


def load_truth(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip().split(",")[0]
        try:
            out.append(float(line))
        except ValueError:
            continue                          # header or blank line
    return sorted(out)


def run(dets, w, h):
    ev, _ = regroup(dets, w, h)               # the same grouping code the website uses
    return [e["t"] for e in ev]


def score(events, truth):
    used, tp = set(), 0
    for t in events:
        best = min((i for i in range(len(truth)) if i not in used), key=lambda i: abs(truth[i] - t), default=None)
        if best is not None and abs(truth[best] - t) <= TOL:
            used.add(best)
            tp += 1
    fp, fn = len(events) - tp, len(truth) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return tp, fp, fn, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = json.loads(Path(sys.argv[1]).read_text())
    # What the current settings do to this clip, stage by stage. This needs no truth file.
    ev, rep = regroup(d["dets"], d["w"], d["h"])
    print("Current settings, stage by stage (the same numbers the website shows under 'Processing details'):")
    for k in ("candidates", "roi_rejected", "same_frame_duplicates", "tracks_before_merge", "joined_after_gap", "tracks_after_merge",
              "rejected_too_few_frames", "rejected_low_confidence", "rejected_both", "final_events", "near_misses"):
        print(f"  {k:26} {rep[k]}")
    print("  settings:", rep["settings"])
    if len(sys.argv) < 3:
        print("\nGive a truth file to compare settings:  python tools/regroup.py clip.json truth.csv")
        return
    truth = load_truth(sys.argv[2])
    current = (config.MIN_HITS, config.MAX_GAP_S, config.MERGE_GAP_S, config.MIN_EVENT_CONF, config.MERGE_FORWARD_ONLY)
    rows = []
    grid = itertools.product(sorted({2, 3, 4, 6, config.MIN_HITS}), sorted({0.6, 1.0, config.MAX_GAP_S}), sorted({0.0, 1.0, 2.0, 3.0, config.MERGE_GAP_S}),
                             sorted({0.0, 0.35, 0.5, 0.6, 0.7, config.MIN_EVENT_CONF}), [False, True])
    for mh, gap, merge, conf, fwd in grid:
        config.MIN_HITS, config.MAX_GAP_S, config.MERGE_GAP_S, config.MIN_EVENT_CONF, config.MERGE_FORWARD_ONLY = mh, gap, merge, conf, fwd
        e = run(d["dets"], d["w"], d["h"])
        rows.append(((mh, gap, merge, conf, fwd), len(e), *score(e, truth)))
    rows.sort(key=lambda r: (-r[5], r[3] + r[4]))
    print(f"\n{len(truth)} real potholes in truth.  Settings are MIN_HITS, MAX_GAP_S, MERGE_GAP_S, MIN_EVENT_CONF, MERGE_FORWARD_ONLY")
    print(f"{'settings':36} events  found  false  missed   F1")
    for s_, n, tp, fp, fn, f1 in rows[:10]:
        mark = "  <- current" if s_ == current else ""
        print(f"{str(s_):36} {n:6} {tp:6} {fp:6} {fn:7} {f1:5.2f}{mark}")
    cur = next((r for r in rows if r[0] == current), None)
    if cur:
        print(f"\ncurrent {current}: found {cur[2]}, false {cur[3]}, missed {cur[4]}, F1 {cur[5]:.2f}")
    print("\nA setting that looks best here is only as good as the truth file. Use truth from a different video than the one you tuned on.")
    print("If events are mostly false alarms at every setting, the model itself is the cause, not the grouping.")


main()
