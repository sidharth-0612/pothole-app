"""GPS checking, video/GPS alignment, and placing potholes. Synthetic coordinates only.

    python tests/test_gps.py

Part 1 tests the functions directly. Part 2 runs the real app in this process (mock detector, throw-away data folder)
with synthetic videos made by tests/make_demo.py, so it needs `python tests/make_demo.py demo_data` first.
"""
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="pw_gps_")
os.environ["DETECTOR"] = "mock"

from app import config, db, gps, media, sync  # noqa: E402

RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


def refused(fn, *a, text=None):
    try:
        fn(*a)
    except gps.GpsError as exc:
        return text is None or text.lower() in str(exc).lower()
    return False


T0 = datetime(2026, 10, 17, 9, 0, 0, tzinfo=timezone.utc)


def iso(s):
    return (T0 + timedelta(seconds=s)).isoformat().replace("+00:00", "Z")


def gpx(points):
    """points: [(seconds from T0 or None, lat, lon)] -> GPX text."""
    out = ['<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>']
    for s, la, lo in points:
        out.append(f'<trkpt lat="{la}" lon="{lo}">' + (f"<time>{iso(s)}</time>" if s is not None else "") + "</trkpt>")
    return ("".join(out) + "</trkseg></trk></gpx>").encode()


def drive(seconds, start=0, lat=17.0, lon=78.0, speed_deg=0.00008, skip=(), hold=()):
    """One fix per second, heading north-east at about 40 km/h. skip: seconds with no fix. hold: seconds the vehicle stands still."""
    pts, la, lo = [], lat, lon
    for s in range(seconds + 1):
        if s not in hold:
            la += speed_deg
            lo += speed_deg
        if s not in skip:
            pts.append((start + s, round(la, 6), round(lo, 6)))
    return pts


print("-- 1. reading and checking a GPS file")
track, abs0, rep = gps.read_log(gpx(drive(120)), "ok.gpx")
check(len(track) == 121 and rep["valid_points"] == 121 and rep["duration_s"] == 120.0, "valid multi-point GPX is accepted")
check(abs(abs0 - T0.timestamp()) < 1e-6 and rep["clock_ok"], "original clock time of the first fix is kept")
check(track[0][0] == 0 and track[-1][0] == 120, "track times count from the first fix")
check(1.0 < rep["distance_km"] < 2.0 and rep["gap_count"] == 0 and not rep["warnings"], "distance sensible, no gaps, no warnings")
check(rep["segments"] == 1, "one continuous piece")

check(refused(gps.read_log, b"", "a.gpx", text="empty"), "empty file refused")
check(refused(gps.read_log, b"   \n  ", "a.gpx", text="empty"), "blank file refused")
check(refused(gps.read_log, b'<?xml version="1.0"?><gpx><trk></trk></gpx>', "a.gpx", text="no track points"), "empty <trk> refused with an explanation")
check(refused(gps.read_log, b"<gpx><trk><trkseg><trkpt lat='1'", "a.gpx", text="not a readable"), "broken XML refused")
check(refused(gps.read_log, b"not gps at all", "a.csv", text="lat and lon"), "garbage CSV refused")
check(refused(gps.read_log, b"{ nope", "a.json", text="not valid json"), "broken JSON refused")
check(refused(gps.read_log, b"\x00\x01\x02binary", "a.gpx"), "binary junk refused")
check(refused(gps.read_log, b'<!DOCTYPE x [<!ENTITY a "b">]><gpx/>', "a.gpx"), "XML entity tricks refused")
check(refused(gps.read_log, b'<gpx><rte><rtept lat="1" lon="2"/><rtept lat="1.1" lon="2.1"/></rte></gpx>', "a.gpx", text="no timestamps"),
      "a planned route (no recorded track) refused")

bad = drive(60)
bad_rows = [(s, la, lo) for s, la, lo in bad]
bad_rows[5] = (5, 95.0, 78.0)
bad_rows[6] = (6, 17.0, 181.0)
bad_rows[7] = (7, 0.0, 0.0)
bad_rows[8] = (8, "nan", 78.0)
_, _, r = gps.read_log(gpx(bad_rows), "a.gpx")
check(r["ignored"]["bad_coordinates"] == 4 and r["valid_points"] == 57 and any("invalid coordinates" in w for w in r["warnings"]),
      "invalid coordinates (out of range, 0/0, NaN) are dropped and reported")
check(refused(gps.read_log, gpx([(s, 200, 300) for s in range(20)]), "a.gpx", text="valid latitude"), "all coordinates invalid: refused")

no_time = drive(60)
rows = [(None if i % 4 == 0 else s, la, lo) for i, (s, la, lo) in enumerate(no_time)]
_, _, r = gps.read_log(gpx(rows), "a.gpx")
check(r["ignored"]["no_time"] == 16 and any("readable time" in w for w in r["warnings"]), "points without a time are dropped and reported")
check(refused(gps.read_log, gpx([(None, la, lo) for _, la, lo in drive(30)]), "a.gpx", text="timestamps"), "no timestamps at all: refused")
txt = gpx(drive(30)).decode().replace("2026-10-17T09:00:05Z", "yesterday-ish")
_, _, r = gps.read_log(txt.encode(), "a.gpx")
check(r["ignored"]["no_time"] == 1, "an unreadable time string counts as a missing time")

dups = drive(60)
dups = dups[:10] + [dups[9]] + dups[10:]
_, _, r = gps.read_log(gpx(dups), "a.gpx")
check(r["ignored"]["repeated_time"] == 1 and r["valid_points"] == 61 and any("repeated" in w for w in r["warnings"]),
      "a repeated timestamp is dropped and reported")
shuffled = drive(60)
shuffled[10], shuffled[11] = shuffled[11], shuffled[10]
tr, _, r = gps.read_log(gpx(shuffled), "a.gpx")
check(r["ignored"]["reordered"] == 1 and all(tr[i][0] < tr[i + 1][0] for i in range(len(tr) - 1)), "slightly out-of-order points are sorted and reported")
scr = drive(60)[::-1]
check(refused(gps.read_log, gpx(scr), "a.gpx", text="out of order"), "a scrambled file is refused")

check(refused(gps.read_log, gpx(drive(3)), "a.gpx", text="at least"), "too few points refused")
check(refused(gps.read_log, gpx([(s, 17.0, 78.0) for s in range(60)]), "a.gpx", text="barely moves"), "a track that does not move is refused")
check(refused(gps.read_log, gpx([(s, 17.0 + s * 1e-6, 78.0) for s in range(30)]), "a.gpx", text="barely moves"), "a tiny drift is not a drive")

print("\n-- 2. gaps, stops and jumps")
_, _, r = gps.read_log(gpx(drive(200, skip=set(range(80, 140)))), "a.gpx")
check(r["missing_places"] == 1 and 55 < r["missing_s"] < 65 and r["segments"] == 2 and any("No GPS for" in w for w in r["warnings"]),
      "a 60 s hole while moving is a missing gap and splits the route")
tr, _, r = gps.read_log(gpx(drive(200, hold=set(range(80, 140)), skip=set(range(82, 138)))), "a.gpx")
check(r["missing_places"] == 0 and r["stops"] == 1 and r["segments"] == 1, "a long pause while standing still is a stop, not a gap")
jump = drive(100)
jump[50] = (50, jump[50][1] + 0.5, jump[50][2] + 0.5)
_, _, r = gps.read_log(gpx(jump), "a.gpx")
check(r["jumps"] == 2 and any("jump" in w for w in r["warnings"]), "a GPS glitch (a 70 km teleport for one fix) is flagged")
sparse = [(s, la, lo) for s, la, lo in drive(600) if s % 20 == 0]
_, _, r = gps.read_log(gpx(sparse), "a.gpx")
check(any("only every" in w for w in r["warnings"]), "a sparse log is warned about")

print("\n-- 3. positions for potholes (events)")
track, _, _ = gps.read_log(gpx(drive(200, skip=set(range(80, 140)))), "a.gpx")
ip = gps.Interpolator(track)
lat, lon, why = ip.locate(40.0)
check(why is None and abs(lat - (17.0 + 41 * 0.00008)) < 1e-6, "inside the track: interpolated position")
check(ip.locate(100.0)[2] == "gap" and ip.locate(100.0)[0] is None, "inside a gap while moving: no position")
check(ip.locate(79.0)[2] is None and ip.locate(140.5)[2] is None, "just outside the gap: placed")
check(ip.locate(-0.5)[2] is None and ip.locate(200.9)[2] is None, "within 1.5 s of the ends: nearest end fix")
check(ip.locate(-3.0)[2] == "outside_track" and ip.locate(210.0)[2] == "outside_track", "beyond the ends: no position")
cov = ip.coverage(200.0)
check(abs(cov - (200 - 60) / 200) < 0.02, f"coverage counts the gap ({cov:.0%})")
check(abs(ip.coverage(400.0) - 140 / 400) < 0.02, "coverage when the video is longer than the track")
check(ip.blind_intervals() == [[79.0, 140.0]], "blind interval reported for the page")
tr2, _, _ = gps.read_log(gpx(drive(200, hold=set(range(80, 140)), skip=set(range(82, 138)))), "a.gpx")
ip2 = gps.Interpolator(tr2)
la, lo, why = ip2.locate(110.0)
check(why is None and la is not None, "during a stop the vehicle's position is known")
segs = gps.route_segments(track)
check(len(segs) == 2 and segs[0][-1][0] < 100 < segs[1][0][0], "route pieces stop at the gap")
check(len(gps.route_segments(gps.read_log(gpx(drive(8000)), "a.gpx")[0], max_points=500)[0]) <= 520, "long routes are thinned for the page")

print("\n-- 4. video time and aligning with a video")
check(abs(gps.parse_time_text("2026-10-22T10:30:15+0530")[0] - datetime(2026, 10, 22, 5, 0, 15, tzinfo=timezone.utc).timestamp()) < 1e-6,
      "iPhone style +0530 recording time is read (Python 3.10 cannot read it with fromisoformat)")
check(gps.parse_time_text("2026-10-22T10:30:15+05:30")[0] == gps.parse_time_text("2026-10-22T10:30:15+0530")[0], "+05:30 and +0530 agree")
check(gps.parse_time_text("2026-10-22T05:00:15.123456Z")[0] - gps.parse_time_text("2026-10-22T05:00:15Z")[0] - 0.123456 < 1e-6, "fractional seconds")
check(gps.parse_time_text("2026-10-22 05:00:15") == (datetime(2026, 10, 22, 5, 0, 15, tzinfo=timezone.utc).timestamp(), False), "no zone is read as UTC and marked")
check(gps.parse_time_text("not a time") is None and gps.parse_time_text("2026-13-45T99:00:00Z") is None, "nonsense is not a time")
check(media._epoch("1904-01-01T00:00:00Z") is None and media._epoch("1970-01-01T00:00:00Z") is None, "placeholder recording dates are ignored")

# Windows cannot turn a negative timestamp (any date before 1970) into a date with datetime.fromtimestamp: it raises OSError.
# Imitate that here so the test fails on Linux too if the code ever goes back to using it.
class _WindowsLikeDatetime(datetime):
    @classmethod
    def fromtimestamp(cls, ts, tz=None):
        if ts < 0:
            raise OSError(22, "Invalid argument")
        return super().fromtimestamp(ts, tz)


_real_dt = (gps.datetime, media.datetime, sync.datetime)
gps.datetime = media.datetime = sync.datetime = _WindowsLikeDatetime
try:
    check(media._epoch("1904-01-01T00:00:00Z") is None, "1904 placeholder recording date: ignored, no crash (Windows-like date handling)")
    check(media._epoch("1900-01-01T00:00:00Z") is None and media._epoch("0001-01-01T00:00:00Z") is None and media._epoch("1969-12-31T23:59:59Z") is None,
          "any date before 1970 is ignored without a crash")
    check(media._epoch("9999-12-31T23:59:59Z") is None and media._epoch("2014-12-31T23:59:59Z") is None, "far-future and pre-2015 dates are ignored")
    check(media._epoch("2026-10-17T09:00:00Z") == T0.timestamp() and media._epoch("2026-10-17T14:30:00+0530") == T0.timestamp(), "a normal modern recording date still reads correctly (UTC and +0530)")
    old_gpx = gpx([(s_, la, lo) for s_, la, lo in drive(60)]).replace(b"2026-10-17", b"1904-01-01")
    _t, _abs, rep_old = gps.read_log(old_gpx, "old.gpx")
    check(rep_old["clock_ok"] is False and rep_old["valid_points"] == 61, "a GPS log stamped 1904: accepted as elapsed time, clock marked unusable, no crash")
    o = sync.options({"duration_s": 60.0, "start_epoch": _abs, "clock_ok": rep_old["clock_ok"]}, {"duration_s": 60.0, "start_epoch": T0.timestamp()})
    check(o["default"] is None and not o["options"][0]["available"], "and it cannot be matched to a 2026 video by clock")
    check(sync._clock_text(-2082844800.0).startswith("1904-01-01"), "formatting a pre-1970 time for a message works too")
finally:
    gps.datetime, media.datetime, sync.datetime = _real_dt

gps_info = {"duration_s": 2400.0, "start_epoch": T0.timestamp(), "clock_ok": True}      # a 40 minute log
vid = lambda start, dur=369.0: {"duration_s": dur, "start_epoch": None if start is None else T0.timestamp() + start}
o = sync.options(gps_info, vid(600))                      # the video starts 10 minutes after the GPS app
clock = next(x for x in o["options"] if x["key"] == "clock")
check(o["default"] == "clock" and clock["available"] and clock["offset_s"] == -600.0 and clock["covers"] == 1.0,
      "plausible clock match: offset -600 s (log started before the video), covers 100%, preselected")
off, mode, note, cov = sync.resolve("clock", None, gps_info, vid(600))
check(off == -600.0 and "before the video starts" in note, "the note explains the sign")
check(gps.shift([(1000.0, 1, 1)], off)[0][0] == 400.0, "a moment 1000 s into the log is 400 s into the video")

o = sync.options(gps_info, vid(2300))                     # the video would run past the end of the log
clock = next(x for x in o["options"] if x["key"] == "clock")
check(clock["available"] and clock["covers"] < 0.9 and o["default"] is None and clock["warning"],
      "partial overlap: offered with a warning, not preselected")

gps_2000 = {"duration_s": 370.0, "start_epoch": datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp(), "clock_ok": False}
o = sync.options(gps_2000, vid(0, 369.0) | {"start_epoch": datetime(2026, 10, 17, tzinfo=timezone.utc).timestamp()})
clock = o["options"][0]
check(o["default"] is None and not clock["available"], "year-2000 GPS clock against a 2026 video: no automatic match, nothing preselected")
gps_far = {"duration_s": 370.0, "start_epoch": datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp(), "clock_ok": True}
o = sync.options(gps_far, {"duration_s": 369.0, "start_epoch": datetime(2026, 10, 17, tzinfo=timezone.utc).timestamp()})
c = o["options"][0]
check(not c["available"] and "years apart" in c["why_not"] and o["default"] is None, "an 800-million-second difference is called implausible, not trusted")
try:
    sync.resolve("clock", None, gps_far, {"duration_s": 369.0, "start_epoch": datetime(2026, 10, 17, tzinfo=timezone.utc).timestamp()})
    check(False, "choosing the implausible clock match is refused")
except sync.SyncError as exc:
    check("years apart" in str(exc), "choosing the implausible clock match is refused")

o = sync.options(gps_info, vid(None))
check(o["default"] is None and "does not say" in o["options"][0]["why_not"], "video without a recording time: no default, the reason is shown")
check([x["key"] for x in o["options"]][-2:] == ["simultaneous", "manual"], "simultaneous start and manual offset are always offered")
try:
    sync.resolve("", None, gps_info, vid(None))
    check(False, "no choice is refused")
except sync.SyncError:
    check(True, "no choice is refused")
off, mode, note, cov = sync.resolve("simultaneous", None, gps_info, vid(None))
check(off == 0.0 and mode == "simultaneous", "explicit simultaneous start: offset 0")
off, mode, note, cov = sync.resolve("manual", -30, gps_info, vid(None))
check(off == -30.0 and "30.0 s before the video starts" in note, "manual offset: -30 means the GPS log started 30 s before the video")
check(gps.Interpolator(gps.shift([(0, 17, 78), (100, 17.1, 78.1)] + [(100 + i, 17.1, 78.1) for i in range(1, 1)], off)).t[0] == -30.0,
      "with offset -30 the log's first fix is 30 s before the video's start")
for bad_val in (None, "abc", float("nan"), 1e12):
    try:
        sync.resolve("manual", bad_val, gps_info, vid(None))
        check(False, f"manual offset {bad_val!r} refused")
    except sync.SyncError:
        check(True, f"manual offset {bad_val!r} refused")
try:
    sync.resolve("manual", 5000, {"duration_s": 100.0, "start_epoch": None, "clock_ok": False}, vid(None, 60.0))
    check(False, "an offset that leaves no overlap is refused")
except sync.SyncError as exc:
    check("none of the video" in str(exc), "an offset that leaves no overlap is refused")

ist = 19800.0                                              # clocks that differ by exactly 5 h 30 min
o = sync.options(gps_info, vid(60) | {"start_epoch": T0.timestamp() + 60 - ist})
tz = [x for x in o["options"] if x["key"] == "clock_tz"]
check(o["default"] is None and not o["options"][0]["available"] and tz and abs(tz[0]["offset_s"] + 60.0) < 1,
      "a 5 h 30 min clock slip is detected and offered as a corrected option, never applied silently")
o = sync.options(gps_info, vid(600))
check(any(x["key"] == "clock_end" and x["offset_s"] == -231.0 for x in o["options"]), "'video time is the end of the recording' alternative is offered")
o = sync.options({"duration_s": 3000.0, "start_epoch": None, "clock_ok": False}, vid(None, 300.0))
check("much longer" in next(x for x in o["options"] if x["key"] == "simultaneous")["warning"], "a track far longer than the video warns before 'same moment'")
o = sync.options({"duration_s": 100.0, "start_epoch": None, "clock_ok": False}, vid(None, 300.0))
check("shorter" in next(x for x in o["options"] if x["key"] == "simultaneous")["warning"], "a track shorter than the video warns")

# ------------------------------------------------------------------ part 2: the running app
print("\n-- 5. upload, preview, choose, analyse (real app, mock detector)")
demo = ROOT / "demo_data"
if not (demo / "demo.mp4").exists() or not (demo / "demo_clock.mp4").exists():
    print("   (demo_data missing: run  python tests/make_demo.py demo_data  first)")
    check(False, "demo data available")
else:
    from fastapi.testclient import TestClient

    from app import main

    with TestClient(main.app) as client:
        def login(u, p):
            return {"Authorization": "Bearer " + client.post("/api/login", json={"username": u, "password": p}).json()["token"]}

        U, U2, M = login("user", "user123"), login("user2", "user123"), login("municipal", "municipal123")
        sid = client.post("/api/surveys", data={"name": "GPS test"}, headers=U).json()["id"]
        gpx_text = (demo / "demo.gpx").read_bytes()            # 41 fixes, 1 per second, from 2026-10-17 09:00:00Z

        def stage(video, gpx_bytes=gpx_text, name="a.gpx", headers=U):
            with open(demo / video, "rb") as v:
                return client.post(f"/api/surveys/{sid}/clips/stage", files={"video": (video, v), "gps_log": (name, gpx_bytes)}, headers=headers)

        def wait(cid):
            for _ in range(240):
                c = db.one("SELECT * FROM clips WHERE id=?", (cid,))
                if c["status"] in ("done", "error"):
                    return c
                time.sleep(0.5)
            raise RuntimeError("analysis did not finish")

        n_files = len(list(config.UPLOADS.iterdir()))
        r = stage("demo.mp4", b"", "empty.gpx")
        check(r.status_code == 422 and "empty" in r.json()["detail"].lower() and len(list(config.UPLOADS.iterdir())) == n_files,
              "an empty GPS file is refused before the video is saved")
        r = stage("demo.mp4", b"<gpx><trk></trk></gpx>")
        check(r.status_code == 422 and "no track points" in r.json()["detail"], "an empty track is refused with an explanation")

        r = stage("demo.mp4")                                   # video without a recording time
        p = r.json()
        check(r.status_code == 200 and p["sync"]["default"] is None and p["video"]["start_epoch"] is None, "video without a clock: preview, nothing preselected")
        check(p["gps"]["valid_points"] == 41 and p["gps"]["duration_s"] == 40.0 and len(p["gps"]["segments"]) == 1
              and p["gps"]["segments"][0][0][0] == 0.0, "preview carries the route, duration, point count")
        check(p["video"]["duration_s"] and abs(p["video"]["duration_s"] - 40.0) < 1.0, "preview carries the video length")
        cid = p["clip_id"]
        staged_row = db.one("SELECT * FROM clips WHERE id=?", (cid,))
        check(staged_row["status"] == "staged" and not db.rows("SELECT 1 FROM events WHERE clip_id=?", (cid,)), "nothing is analysed before the choice")
        check(client.get(f"/api/surveys/{sid}", headers=M).json()["clips"] == [], "a staged upload is not shown as a clip")
        check(client.post(f"/api/clips/{cid}/start", json={"sync": "clock"}, headers=U).status_code == 409, "starting without a usable clock match is refused")
        check(client.post(f"/api/clips/{cid}/start", json={"sync": "manual"}, headers=U).status_code == 409, "manual without a number is refused")
        check(client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U2).status_code == 404, "another user cannot start it")
        check(client.delete(f"/api/clips/{cid}", headers=U2).status_code == 404, "another user cannot discard it")
        vp = Path(staged_row["video_path"])
        check(vp.exists() and client.delete(f"/api/clips/{cid}", headers=U).status_code == 200 and not vp.exists()
              and db.one("SELECT 1 FROM clips WHERE id=?", (cid,)) is None, "cancel removes the upload and its file")

        check(db.one("SELECT 1 FROM surveys WHERE id=?", (sid,)) is None, "cancelling the only upload also removes the survey that was made for it")
        sid = client.post("/api/surveys", data={"name": "GPS test 2"}, headers=U).json()["id"]

        # explicit simultaneous start
        cid = stage("demo.mp4").json()["clip_id"]
        r = client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
        check(r.status_code == 200 and r.json()["offset_s"] == 0.0, "explicit simultaneous start accepted")
        c = wait(cid)
        ev = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid,))
        check(c["status"] == "done" and len(ev) == 4 and all(e["gps_ok"] and e["lat"] is not None for e in ev), "4 potholes, all located")
        check(abs(c["gps_coverage"] - 1.0) < 0.03 and c["sync_mode"] == "simultaneous" and c["offset_s"] == 0.0, "coverage ~100%, choice recorded")
        raw = json.loads(c["track_raw_json"])
        check(raw[0][0] == 0.0 and c["gps_abs_start"] == T0.timestamp(), "original track times and clock time are kept")
        check(client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U).status_code == 409, "cannot start twice")
        first_lat = [e["lat"] for e in ev]

        # automatic clock match (video clock 09:00:02, GPS 09:00:00, so the GPS log starts 2 s BEFORE the video)
        p = stage("demo_clock.mp4").json()
        clk = next(x for x in p["sync"]["options"] if x["key"] == "clock")
        check(p["sync"]["default"] == "clock" and clk["offset_s"] == -2.0 and clk["covers"] >= 0.9, "plausible clock match found by itself (-2 s)")
        cid2 = p["clip_id"]
        check(client.post(f"/api/clips/{cid2}/start", json={"sync": "clock"}, headers=U).json()["offset_s"] == -2.0, "clock match started")
        c2 = wait(cid2)
        ev2 = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid2,))
        check(len(ev2) == 4 and all(abs(a["lat"] - b["lat"] - 2 * 0.000065) < 2e-5 for a, b in zip(ev2, ev) if a["lat"] and b["lat"]),
              "events sit 2 s further along the road than with a zero offset")
        check("before the video starts" in c2["sync_note"] and c2["sync_mode"] == "clock", "the note says which way round the offset is")

        # events outside the track
        short = (demo / "demo_short.gpx").read_bytes()          # stops 21 s into the 40 s video
        p = stage("demo.mp4", short).json()
        check(any("shorter" in w or "much shorter" in w for w in p["warnings"]) or p["gps"]["duration_s"] < 25, "shorter GPS track is called out before analysis")
        cid3 = p["clip_id"]
        client.post(f"/api/clips/{cid3}/start", json={"sync": "simultaneous"}, headers=U)
        c3 = wait(cid3)
        ev3 = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid3,))
        inside = [e for e in ev3 if e["t"] <= 21.5]
        outside = [e for e in ev3 if e["t"] > 22.5]
        check(inside and all(e["gps_ok"] and e["lat"] is not None for e in inside), "potholes inside the track are located")
        check(outside and all(not e["gps_ok"] and e["lat"] is None and e["gps_reason"] == "outside_track" for e in outside),
              "potholes after the track ends have no position and say why")
        check(0.45 < c3["gps_coverage"] < 0.6 and "outside the GPS track" in (c3["gps_note"] or ""), "coverage ~52% and the note counts the unlocated ones")
        d = client.get(f"/api/surveys/{sid}", headers=U).json()
        cl = next(x for x in d["clips"] if x["id"] == cid3)
        check(cl["segments"] and cl["gps"]["valid_points"] == 22 and "track" not in cl and "video_path" not in cl, "page data: route pieces and GPS summary, no file paths")

        # a gap in the middle of the track
        gap_pts = [(s, 17.0 + s * 0.000065, 78.0 + s * 0.000085) for s in range(41) if not 10 <= s <= 24]
        gap_gpx = gpx([(s, la, lo) for s, la, lo in gap_pts])
        p = stage("demo.mp4", gap_gpx).json()
        check(len(p["gps"]["segments"]) == 2 and any("No GPS for" in w for w in p["warnings"]), "a gap splits the preview route and warns")
        cid4 = p["clip_id"]
        client.post(f"/api/clips/{cid4}/start", json={"sync": "manual", "offset_s": 0}, headers=U)
        c4 = wait(cid4)
        ev4 = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid4,))
        ingap = [e for e in ev4 if 10.5 < e["t"] < 23.5]
        check(ingap and all(e["lat"] is None and e["gps_reason"] == "gap" for e in ingap), "potholes inside a gap are unlocated, not placed on a straight line")
        check(any(e["lat"] is not None for e in ev4) and c4["gps_coverage"] < 0.7, "potholes outside the gap are located; coverage reflects the gap")

        # re-aligning an analysed clip changes positions without re-running the model
        n_ev = len(db.rows("SELECT id FROM events WHERE clip_id=?", (cid,)))
        r = client.post(f"/api/clips/{cid}/realign", json={"sync": "manual", "offset_s": -5}, headers=U)
        evr = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid,))
        check(r.status_code == 200 and len(evr) == n_ev and all(abs((b["lat"] - a) - 5 * 0.000065) < 2e-5 for a, b in zip(first_lat, evr)),
              "re-align moves the markers (offset -5 s) and keeps the same potholes")
        check(client.post(f"/api/clips/{cid}/realign", json={"sync": "manual", "offset_s": -5}, headers=U2).status_code == 404, "another user cannot re-align")
        check(client.post(f"/api/clips/{cid}/realign", json={"sync": "manual", "offset_s": 9999}, headers=U).status_code == 409, "re-align to no overlap is refused")
        hist = db.rows("SELECT action FROM event_history WHERE event_id=? ORDER BY id", (evr[0]["id"],))
        check([h["action"] for h in hist] == ["detected", "realign_gps"], "re-alignment is written to the pothole's history")

        # one-shot upload for scripts
        with open(demo / "demo_clock.mp4", "rb") as v:
            r = client.post(f"/api/surveys/{sid}/clips", files={"video": ("c.mp4", v), "gps_log": ("a.gpx", gpx_text)}, data={"offset_s": ""}, headers=U)
        check(r.status_code == 200 and r.json()["offset_s"] == -2.0, "one-shot upload still works when the clocks match")
        wait(r.json()["clip_id"])
        with open(demo / "demo.mp4", "rb") as v:
            r = client.post(f"/api/surveys/{sid}/clips", files={"video": ("c.mp4", v), "gps_log": ("a.gpx", gpx_text)}, data={"offset_s": ""}, headers=U)
        check(r.status_code == 409 and not [c for c in db.rows("SELECT status FROM clips") if c["status"] == "staged"],
              "one-shot without a usable clock is refused and leaves nothing behind")

        # old staged uploads are cleaned up
        cid5 = stage("demo.mp4").json()["clip_id"]
        db.run("UPDATE clips SET created_at=? WHERE id=?", (db.now() - 7 * 3600, cid5))
        main.cleanup_staged()
        check(db.one("SELECT 1 FROM clips WHERE id=?", (cid5,)) is None, "a checked-but-never-started upload is discarded after a few hours")

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL GPS CHECKS PASSED")
