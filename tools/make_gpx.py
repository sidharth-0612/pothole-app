"""Make a rough GPX file for a video when you have no real GPS log.

The route is a straight line from START to END, spread evenly over the video length,
so markers are only approximate. Use it to test the app, not for the real demo.

  python tools/make_gpx.py --start 17.3850,78.4867 --end 17.9784,79.5941 --duration 6:09 --out fake.gpx
"""
import argparse
from datetime import datetime, timedelta, timezone


def secs(s):
    if ":" in s:
        m, sec = s.split(":")[-2:]
        h = s.split(":")[0] if s.count(":") == 2 else 0
        return int(h) * 3600 + int(m) * 60 + float(sec)
    return float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="lat,lon")
    ap.add_argument("--end", required=True, help="lat,lon")
    ap.add_argument("--duration", required=True, help="video length, e.g. 6:09 or 369")
    ap.add_argument("--out", default="fake.gpx")
    a = ap.parse_args()
    la0, lo0 = map(float, a.start.split(","))
    la1, lo1 = map(float, a.end.split(","))
    total = secs(a.duration)
    n = max(int(total), 2)
    t0 = datetime(2000, 1, 1, tzinfo=timezone.utc)  # fake clock, so no auto-alignment is attempted
    pts = []
    for i in range(n + 1):
        f = i / n
        t = t0 + timedelta(seconds=total * f)
        pts.append('<trkpt lat="%.6f" lon="%.6f"><time>%s</time></trkpt>' % (
            la0 + (la1 - la0) * f, lo0 + (lo1 - lo0) * f, t.strftime("%Y-%m-%dT%H:%M:%SZ")))
    with open(a.out, "w") as f:
        f.write('<?xml version="1.0"?><gpx version="1.1" creator="make_gpx" xmlns="http://www.topografix.com/GPX/1/1">'
                "<trk><trkseg>" + "".join(pts) + "</trkseg></trk></gpx>")
    print("wrote", a.out, len(pts), "points,", round(total), "s")


if __name__ == "__main__":
    main()
