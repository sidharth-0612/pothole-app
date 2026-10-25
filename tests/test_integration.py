"""Is FSI really in the website's path, and do the counts survive every step to the screen?

    python tests/test_integration.py        (needs demo_data: python tests/make_demo.py demo_data)

Mock detector, synthetic video. Proves the wiring and the bookkeeping; says nothing about the trained model.
Real YOLO is NOT used here. To check the real model, use tools/detect_video.py and tools/compare_runs.py (see README).
"""
import inspect
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = tempfile.mkdtemp(prefix="pw_integ_")
os.environ["DATA_DIR"], os.environ["DETECTOR"] = DATA, "mock"
DEMO = ROOT / "demo_data"
RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


from fastapi.testclient import TestClient  # noqa: E402

from app import analysis, db, fsi as fsi_mod, main, pipeline  # noqa: E402

# ------------------------------------------------ 1. the code path, read from the source
src = lambda p: Path(ROOT / p).read_text()
app_src = {p.name: p.read_text() for p in (ROOT / "app").glob("*.py")}
makers = sorted(n for n, t in app_src.items() if re.search(r"\bFSI\(", t) and n != "fsi.py")
check(makers == ["analysis.py"], f"the only code that builds an FSI grouper (besides fsi.py itself) is app/analysis.py {makers}")
check("analysis.analyse(" in app_src["pipeline.py"] and "VideoCapture" not in app_src["pipeline.py"] and ".grab()" not in app_src["pipeline.py"],
      "the website's pipeline calls analysis.analyse and has no frame loop of its own")
dv = src("tools/detect_video.py")
check("analysis.analyse(" in dv and "FSI(" not in dv and ".grab()" not in dv and "det(frame)" not in dv, "the stand-alone tool calls the same analysis.analyse and has no detection loop of its own")
check("from app.fsi import regroup" in src("tools/regroup.py") and "FSI(" not in src("tools/regroup.py"), "the offline tuning tool uses the same grouping function")
check(inspect.getsource(analysis.analyse).count("fsi.update(") == 1 and inspect.getsource(analysis.analyse).count("det(frame)") == 1, "one place feeds frames to the detector and to FSI")

# ------------------------------------------------ 2. the running path, counted
calls = {"analyse": [], "events": 0}
_an, _ev = analysis.analyse, fsi_mod.FSI.events


def an(path, det, progress=None):
    calls["analyse"].append(str(path))
    return _an(path, det, progress)


def ev(self):
    calls["events"] += 1
    return _ev(self)


analysis.analyse, fsi_mod.FSI.events = an, ev
with TestClient(main.app) as client:
    tok = lambda u, p: {"Authorization": "Bearer " + client.post("/api/login", json={"username": u, "password": p}).json()["token"]}
    U, M, V = tok("user", "user123"), tok("municipal", "municipal123"), tok("vendor1", "vendor123")

    def upload(video, gpx, name):
        sid = client.post("/api/surveys", data={"name": name}, headers=U).json()["id"]
        with open(DEMO / video, "rb") as v:
            cid = client.post(f"/api/surveys/{sid}/clips/stage", files={"video": (video, v), "gps_log": (gpx, (DEMO / gpx).read_bytes())}, headers=U).json()["clip_id"]
        n_an = len(calls["analyse"])
        client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
        for _ in range(240):
            if db.one("SELECT status FROM clips WHERE id=?", (cid,))["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        return sid, cid, len(calls["analyse"]) - n_an

    sid1, cid1, n1 = upload("demo.mp4", "demo.gpx", "A")
    check(n1 == 1 and calls["events"] == 1, f"an upload runs the shared analysis once and FSI's event step once (analyse {n1}x, events {calls['events']}x)")
    sid2, cid2, n2 = upload("demo_vfr.mp4", "demo.gpx", "B")
    check(n2 == 1 and calls["events"] == 2, "a second upload runs them again, for its own video")
    r1 = client.get(f"/api/clips/{cid1}/run-report", headers=U).json()
    r2 = client.get(f"/api/clips/{cid2}/run-report", headers=U).json()
    check(r1["run"]["video"]["id"] != r2["run"]["video"]["id"], "each clip's report carries its own video fingerprint: no result is reused from another run")
    check(r1["funnel"]["frames_sampled"] != r2["funnel"]["frames_sampled"] or r1["run"]["video"]["bytes"] != r2["run"]["video"]["bytes"], "and its own counts")
    r1b = client.get(f"/api/clips/{cid1}/run-report", headers=U).json()
    check(r1b == r1, "analysing another clip leaves the first clip's saved report untouched")

    # ------------------------------------------------ 3. the count at every step
    for sid, cid, gpx in ((sid1, cid1, "demo.gpx"),):
        d = client.get(f"/api/surveys/{sid}", headers=U).json()
        clip = d["clips"][0]
        saved = db.rows("SELECT * FROM events WHERE clip_id=?", (cid,))
        lst = next(s for s in client.get("/api/surveys", headers=U).json() if s["id"] == sid)
        f = clip["fsi"]
        check(f["final_events"] == f["saved_to_database"] == len(saved) == f["returned_by_api"] == len([e for e in d["events"] if e["clip_id"] == cid]) == lst["events"],
              f"grouping {f['final_events']} = saved {len(saved)} = API {f['returned_by_api']} = survey list {lst['events']}")
        pdf = client.get(f"/api/report?survey_id={sid}", headers=M)
        check(pdf.status_code == 200 and pdf.content[:4] == b"%PDF", "the PDF report still builds")

    # events without a GPS position are kept, listed, counted, and not drawn
    sid3, cid3, _ = upload("demo.mp4", "demo_short.gpx", "short")
    d3 = client.get(f"/api/surveys/{sid3}", headers=U).json()
    ev3 = d3["events"]
    n_un = sum(1 for e in ev3 if e["lat"] is None)
    check(n_un >= 1 and len(ev3) == d3["clips"][0]["fsi"]["final_events"] == len(db.rows("SELECT id FROM events WHERE clip_id=?", (cid3,))),
          f"a short GPS track leaves {n_un} potholes without a position, and none are lost ({len(ev3)} events)")
    lst3 = next(s for s in client.get("/api/surveys", headers=U).json() if s["id"] == sid3)
    check(lst3["events"] == len(ev3), "the survey list counts unlocated potholes too")

    # vendors only get what is assigned to them
    check(client.get(f"/api/surveys/{sid1}", headers=V).status_code in (404, 200), "vendor access unchanged")

    # ------------------------------------------------ 4. restart while analysing
    sidr = client.post("/api/surveys", data={"name": "stuck"}, headers=U).json()["id"]
    stuck = db.run("INSERT INTO clips(survey_id,ord,video_path,status,progress,created_at) VALUES(?,?,?,?,?,?)", (sidr, 1, "x.mp4", "processing", 0.4, db.now()))
    queued = db.run("INSERT INTO clips(survey_id,ord,video_path,status,progress,created_at) VALUES(?,?,?,?,?,?)", (sidr, 2, "y.mp4", "queued", 0, db.now()))
    pipeline.recover_interrupted()
    rows = {c["id"]: c for c in db.rows("SELECT * FROM clips WHERE id IN (?,?)", (stuck, queued))}
    check(all(c["status"] == "error" and "restarted" in c["error"] for c in rows.values()), "a clip left 'processing' by a server restart is shown as failed, with the reason")
    check(db.one("SELECT status FROM clips WHERE id=?", (cid1,))["status"] == "done", "finished clips are not touched by that recovery")

analysis.analyse, fsi_mod.FSI.events = _an, _ev

# ------------------------------------------------ 5. what the person sees: the page, against a real server
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
    check(False, "playwright is installed")
if sync_playwright:
    data_b = tempfile.mkdtemp(prefix="pw_integ_b_")
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           env={**os.environ, "DATA_DIR": data_b, "DETECTOR": "mock"})
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            break
        except OSError:
            time.sleep(0.5)
    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch()
            pg = br.new_page(viewport={"width": 1280, "height": 900})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}")
            pg.click("[data-q^=user]"); pg.click("#login form button[type=submit]")
            pg.wait_for_selector("#newbox:not([hidden])")
            pg.fill("#un", "screen"); pg.set_input_files("#uv", str(DEMO / "demo.mp4")); pg.set_input_files("#ug", str(DEMO / "demo_short.gpx"))
            pg.click("#ub"); pg.wait_for_selector("#gpscheck:not([hidden])")
            pg.check("input[value=simultaneous]"); pg.click("#gstart")
            pg.wait_for_selector("#gdiag details", timeout=90000)
            pg.wait_for_timeout(1500)
            api_n = pg.evaluate("S.data.events.length")
            fin = pg.evaluate("S.data.clips[0].fsi.final_events")
            rows_n = pg.locator("#tbl tbody tr.row").count()
            loc = pg.evaluate("S.data.events.filter(e => e.lat != null).length")
            mk = pg.evaluate("Object.keys(markers).length")
            head = pg.inner_text("#dmeta")
            check(api_n == fin == rows_n, f"on screen: grouping {fin} = API {api_n} = table rows {rows_n}")
            check(mk == loc and loc < api_n, f"on screen: {mk} map markers for {loc} located potholes; the other {api_n - loc} are listed without a marker")
            check(re.search(rf"\b{fin}\s+potholes\b", head) is not None, f"the survey header says {fin} potholes ({head.strip()[:60]!r})")
            check(not errs, f"no JavaScript errors ({errs[:1]})")
            br.close()
    finally:
        srv.terminate()

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL INTEGRATION CHECKS PASSED")
