"""Stress the event grouping on MADE-UP approaching potholes, to see how each setting behaves.

    python tools/fsi_synthetic.py

This shows mechanisms (what a rule does to clustered potholes, to faint ones, to ones the model keeps losing). It says nothing
about how accurate the grouping is on your road. For that, use tools/regroup.py with a truth file from your own video.
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config, fsi  # noqa: E402


def scene(rng, n, gap_lo, gap_hi, conf_mu, miss):
    rows, truth, t0 = [], [], 2.0
    for _ in range(n):
        x, dur = rng.uniform(150, 1130), rng.uniform(1.5, 3.5)
        peak = min(.98, max(.42, rng.gauss(conf_mu, .12)))
        t = t0
        while t <= t0 + dur:
            if rng.random() > miss:
                f = (t - t0) / dur
                cy, sz = 300 + 330 * f * f + rng.uniform(-8, 8), 25 + 220 * f * f
                c = round(max(.41, min(.99, peak * (0.6 + 0.4 * f) + rng.uniform(-.05, .05))), 2)
                rows.append((round(t, 2), x - sz / 2, cy - sz / 2, x + sz / 2, cy + sz / 2, c))
            t += 0.2
        truth.append(t0 + dur * 0.85)
        t0 += dur + rng.uniform(gap_lo, gap_hi)
    return rows, truth


def evaluate(rows, truth):
    ev, rep = fsi.regroup(rows, 1280, 720)
    used, tp = set(), 0
    for e in ev:
        b = min((i for i in range(len(truth)) if i not in used), key=lambda i: abs(truth[i] - e["t"]), default=None)
        if b is not None and abs(truth[b] - e["t"]) <= 2.0:
            used.add(b)
            tp += 1
    return len(ev), tp, rep


def main():
    print(f"current settings: MIN_HITS={config.MIN_HITS} MIN_EVENT_CONF={config.MIN_EVENT_CONF} MERGE_GAP_S={config.MERGE_GAP_S} MERGE_FORWARD_ONLY={config.MERGE_FORWARD_ONLY}")
    print("(made-up potholes: 20 runs x 30 potholes. 'events' = what the grouping reports, 'right' = events that match a real one, 'false' = events with no real pothole)\n")
    for fwd in (False, True):
        config.MERGE_FORWARD_ONLY = fwd
        print(f"MERGE_FORWARD_ONLY={'1' if fwd else '0'}")
        for name, (lo, hi) in {"spread out (3-10 s apart)": (3, 10), "clustered (0.2-1.5 s apart)": (0.2, 1.5)}.items():
            for mu in (0.85, 0.65):
                tot = [0, 0, 0, 0]
                for seed in range(20):
                    n, tp, rep = evaluate(*scene(random.Random(seed), 30, lo, hi, mu, 0.25))
                    tot[0] += n; tot[1] += tp; tot[2] += rep["rejected_low_confidence"]; tot[3] += 30
                print(f"  {name:30} model confidence ~{mu}: events {tot[0]:4} of {tot[3]} real, right {tot[1]:4}, false {tot[0]-tot[1]:3}, dropped by MIN_EVENT_CONF {tot[2]:4}")
    config.MERGE_FORWARD_ONLY = False


if __name__ == "__main__":
    main()
