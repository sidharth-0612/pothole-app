"""Compare two analysis runs of the same video, stage by stage, and say where they first differ.

    python tools/compare_runs.py local_run.json hosted_run.json

Get the two files like this:
  local   python tools/detect_video.py --video my.mp4          -> my_run.json next to the video
  website log in, open the survey, then open  /api/clips/<clip id>/run-report  in the browser (add ?token=... from the page, or use
          the "Download run report" link under Processing details) and save the page as hosted_run.json

Stages are checked in the order the data flows. The first stage that differs is where the two runs part ways; everything after it
may differ only because of that. If the inputs differ (code build, model, settings, video), fix that first.
"""
import json
import sys
from pathlib import Path


def load(p):
    d = json.loads(Path(p).read_text())
    if "run" not in d or "funnel" not in d:
        sys.exit(f"{p} is not a run report (no 'run' and 'funnel' sections).")
    return d


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ra, rb, fa, fb = a["run"], b["run"], a["funnel"], b["funnel"]
    steps = []                                  # (stage, what, a, b)

    def add(stage, what, x, y):
        steps.append((stage, what, x, y))

    add("1 code", "build id", ra["build"], rb["build"])
    ma, mb = ra["model"], rb["model"]
    add("2 model", "weights file", ma.get("name"), mb.get("name"))
    add("2 model", "weights content id", ma.get("id"), mb.get("id"))
    add("2 model", "inference image size", ra.get("effective_imgsz"), rb.get("effective_imgsz"))
    for k in sorted(set(ra["settings"]) | set(rb["settings"])):
        add("3 settings", k, ra["settings"].get(k), rb["settings"].get(k))
    va, vb = ra["video"], rb["video"]
    add("4 video", "content id", va["id"], vb["id"])
    add("4 video", "frame size", va.get("frame_size"), vb.get("frame_size"))
    add("4 video", "duration (s)", va.get("duration_s"), vb.get("duration_s"))
    add("5 sampling", "frames sampled", fa["frames_sampled"], fb["frames_sampled"])
    for k, label in (("candidates", "candidate boxes from the model"), ("roi_rejected", "left out above the road area"),
                     ("same_frame_duplicates", "overlapping duplicates"), ("tracks_before_merge", "groups followed"),
                     ("joined_after_gap", "joined after a gap"), ("rejected_too_few_frames", "dropped: too few frames"),
                     ("rejected_low_confidence", "dropped: low confidence"), ("rejected_both", "dropped: both"),
                     ("final_events", "events kept")):
        add("6 detection & grouping", label, fa[k], fb[k])
    ta, tb = [e["t"] for e in a["events"]], [e["t"] for e in b["events"]]
    same_times = len(ta) == len(tb) and all(abs(x - y) <= 0.25 for x, y in zip(ta, tb))
    add("7 event times", "events at the same moments (within 0.25 s)", "yes" if same_times else f"{len(ta)} events", "yes" if same_times else f"{len(tb)} events")

    first = None
    print(f"{'stage':24} {'what':44} {'run A':>16} {'run B':>16}")
    for stage, what, x, y in steps:
        differs = x != y
        if differs and first is None:
            first = (stage, what, x, y)
        print(f"{stage:24} {what:44} {str(x):>16} {str(y):>16}{'   <-- differs' if differs else ''}")
    print()
    if first is None:
        print("The two runs are identical at every stage.")
        return
    stage, what, x, y = first
    print(f"First difference: [{stage}] {what}: {x} vs {y}")
    if stage.startswith(("1", "2", "3", "4")):
        print("The two runs did not start from the same code, model, settings and video, so different counts are expected.\n"
              "Make these the same, run both again and compare again.")
    elif stage.startswith("5"):
        print("The two runs looked at different frames. Check SAMPLE_FPS and that both read the same video file.")
    elif stage.startswith("6") and what.startswith("candidate"):
        print("The model produced different boxes from the same frames: a model/weights, image size or threshold difference, not FSI.")
    else:
        print("Same boxes in, different groups out: the grouping settings or code differ.")
    sys.exit(1)


main()
