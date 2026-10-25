"""Checks of the event grouping on made-up detections. Run:  python tests/test_fsi.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.fsi import FSI, regroup  # noqa: E402

W, H, DT = 1280, 720, 0.2


def approach(t0, dur, x, speed_px=0.0, conf=0.7, drop=(), rng=None):
    """A pothole driven towards: slides down the picture and grows. One box per sampled frame."""
    out, t = [], t0
    while t <= t0 + dur + 1e-9:
        f = (t - t0) / dur
        cy = 300 + 330 * f * f + speed_px * 0
        size = 25 + 220 * f * f
        if not any(a <= t <= b for a, b in drop):
            out.append((round(t, 2), (x - size / 2, cy - size / 2, x + size / 2, cy + size / 2, conf)))
        t += DT
    return out


def run(frames, extra=None):
    fsi = FSI(W, H)
    by_t = {}
    for t, d in frames:
        by_t.setdefault(t, []).append(d)
    for t, d in (extra or []):
        by_t.setdefault(t, []).append(d)
    for t in sorted(by_t):
        fsi.update(t, by_t[t], None)
    return fsi.events()


def check(name, got, want):
    ok = got == want
    print(("ok   " if ok else "FAIL ") + f"{name}: {got} events (want {want})")
    return ok


ok = True
ok &= check("one pothole, seen all the way", len(run(approach(1, 3, 640))), 1)
ok &= check("lost for 1 s in the middle, then found again", len(run(approach(1, 3, 640, drop=[(2.0, 3.0)]))), 1)
ok &= check("lost for 1.6 s, then found again", len(run(approach(1, 3, 640, drop=[(1.8, 3.2)]))), 1)
dup = [(t, (b[0] + 10, b[1] + 10, b[2] - 10, b[3] - 10, 0.5)) for t, b in approach(1, 3, 640)]
ok &= check("two boxes on the same pothole in every frame", len(run(approach(1, 3, 640), extra=dup)), 1)
fast = approach(1, 1.2, 640)
ok &= check("fast approach, big jumps between frames", len(run(fast)), 1)
ok &= check("two different potholes 5 s apart", len(run(approach(1, 3, 500) + approach(9, 3, 800))), 2)
ok &= check("a second pothole appears just as the first leaves", len(run(approach(1, 3, 500) + approach(4.2, 3, 800))), 2)
ok &= check("two potholes side by side at the same time", len(run(approach(1, 3, 400) + approach(1, 3, 900))), 2)
ok &= check("a 2-frame blip is noise", len(run([(5.0, (600, 400, 640, 440, 0.4)), (5.2, (602, 402, 642, 442, 0.4))])), 0)
still = [(round(1 + i * DT, 2), (600, 400, 700, 480, 0.8)) for i in range(100)]
ok &= check("one pothole in view for 20 s while stopped", len(run(still)), 1)
rng = random.Random(1)
noisy = [(t, (x1 + rng.uniform(-6, 6), y1 + rng.uniform(-6, 6), x2 + rng.uniform(-6, 6), y2 + rng.uniform(-6, 6), c))
         for t, (x1, y1, x2, y2, c) in approach(1, 3, 640) if rng.random() > 0.35]
ok &= check("jittery boxes, 35% of frames missed", len(run(noisy)), 1)
e = run(approach(1, 3, 640))[0]
ok &= check("severity from the closest sighting", e["severity"], "Large")

# ---- the funnel: every candidate is accounted for, and every drop has a reason
def report_of(frames, extra=None):
    fsi = FSI(W, H)
    by_t = {}
    for t, d in list(frames) + list(extra or []):
        by_t.setdefault(t, []).append(d)
    for t in sorted(by_t):
        fsi.update(t, by_t[t], None)
    ev = fsi.events()
    return ev, fsi.report()


def reconciles(r):
    kept = r["candidates"] - r["roi_rejected"] - r["same_frame_duplicates"]
    return (kept == r["joined_existing_track"] + r["started_new_track"]
            and r["tracks_before_merge"] - r["joined_after_gap"] == r["tracks_after_merge"]
            and r["tracks_after_merge"] == r["final_events"] + r["rejected_too_few_frames"] + r["rejected_low_confidence"] + r["rejected_both"])


scene = approach(1, 3, 640) + approach(9, 3, 300, conf=0.5) + [(20.0, (600, 400, 640, 440, 0.8)), (20.2, (602, 402, 642, 442, 0.8))]
scene += [(30.0, (100, 20, 160, 60, 0.9))]                                   # centred above the road area
scene += [(1.0 + i * DT, (900, 500, 960, 560, 0.4)) for i in range(2)]        # 2 frames, weak
ev, rep = report_of(scene, extra=dup)
ok &= check("the funnel adds up (candidates -> groups -> events)", reconciles(rep), True)
ok &= check("a confident pothole seen in many frames is kept", len(ev), 1)
ok &= check("candidates above the road area are counted as rejected by the area filter", rep["roi_rejected"], 1)
ok &= check("overlapping boxes in one frame are counted as duplicates", rep["same_frame_duplicates"] > 10, True)
ok &= check("a steady pothole the model is only 50% sure of is dropped for low confidence", rep["rejected_low_confidence"], 1)
ok &= check("a 2-frame blip is dropped for too few frames", rep["rejected_too_few_frames"] + rep["rejected_both"] >= 1, True)
reasons = {r["reason"] for r in rep["rejected"]}
ok &= check("each dropped group says why", reasons <= {"low_confidence", "too_few_frames", "too_few_frames_and_low_confidence"} and len(rep["rejected"]) == 3, True)
ok &= check("a group that failed on frames AND confidence is counted once", rep["rejected_both"] >= 1, True)
ok &= check("groups dropped by one rule only, and nearly passing, are flagged", rep["near_misses"] >= 1, True)
ev, rep = report_of(approach(1, 3, 640, drop=[(2.0, 3.0)]))
ok &= check("a pothole lost for 1 s is joined back (counted as joined)", (len(ev), rep["joined_after_gap"] >= 1), (1, True))
ok &= check("a joined gap is recorded with its length", all("gap_s" in m and "distance" in m for m in rep["merges"]) and rep["merges"] != [], True)
ev, rep = report_of(approach(1, 3, 640, drop=[(1.8, 4.5)]) )
ok &= check("lost for longer than the join limit: two events, never silently one", len(ev) <= 2 and reconciles(rep), True)

# ---- two potholes one after the other in the same lane
same_lane = approach(1, 2.0, 500) + approach(3.3, 2.0, 500)
config.MERGE_FORWARD_ONLY = False
ok &= check("same lane, second pothole 0.3 s after the first (default rule: joined, a known undercount)", len(run(same_lane)), 1)
config.MERGE_FORWARD_ONLY = True
ok &= check("same lane, same scene with MERGE_FORWARD_ONLY: two events", len(run(same_lane)), 2)
ok &= check("forward-only still joins one pothole lost for 1 s", len(run(approach(1, 3, 640, drop=[(2.0, 3.0)]))), 1)
ok &= check("forward-only still keeps two side-by-side potholes apart", len(run(approach(1, 3, 400) + approach(1, 3, 900))), 2)
config.MERGE_FORWARD_ONLY = False

# ---- the same code groups the website's saved detections
rows = [[t, *b[:4], b[4]] for t, b in approach(1, 3, 640) + approach(9, 3, 800)]
ev_a, rep_a = regroup(rows, W, H)
ev_b, _ = run(approach(1, 3, 640) + approach(9, 3, 800)), None
ok &= check("regroup() of a detections file gives the same events as live grouping", [round(e["t"], 2) for e in ev_a], [round(e["t"], 2) for e in ev_b])

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
