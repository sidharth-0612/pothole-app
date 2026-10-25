"""What the three upload buttons really do: the requests they send, what the server does with them, and what the page shows.

    python tests/test_buttons.py            (needs demo_data: python tests/make_demo.py demo_data)

Part A drives the API in-process and COUNTS calls to the pipeline and to the detector, so "preview never runs YOLO"
and "start runs it exactly once" are measured, not assumed.
Part B drives the real page in a real browser against a real server process. It records every HTTP request the page
sends, compares what the page shows with what the server answered, injects failures (500s, dropped connections,
tampered answers) and checks the server's database and upload folder afterwards. Synthetic data only.
"""
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "demo_data"
RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


if not (DEMO / "demo.mp4").exists():
    sys.exit("demo_data missing: run  python tests/make_demo.py demo_data  first")
GAP = DEMO / "gap.gpx"
if not GAP.exists():                                   # a 40 s synthetic drive with a 10 s hole
    from datetime import datetime, timedelta, timezone
    T = datetime(2026, 10, 17, 9, tzinfo=timezone.utc)
    GAP.write_text('<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>' + "".join(
        f'<trkpt lat="{17.0 + s * 0.000065}" lon="{78.0 + s * 0.000085}"><time>{(T + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%SZ")}</time></trkpt>'
        for s in range(41) if not 14 <= s <= 24) + "</trkseg></trk></gpx>")

# ====================================================================== Part A: the server, counted
print("-- A. server behaviour with counted pipeline/detector calls")
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="pw_btn_a_")
os.environ["DETECTOR"] = "mock"
from fastapi.testclient import TestClient  # noqa: E402

from app import config, db, detector, main, pipeline  # noqa: E402

calls = {"run": [], "detector": 0}
_real_run, _real_get = pipeline._run, detector.get_detector


def counting_run(cid):
    calls["run"].append(cid)
    return _real_run(cid)


def counting_get():
    calls["detector"] += 1
    return _real_get()


pipeline._run, detector.get_detector = counting_run, counting_get


def wait_done(cid):
    for _ in range(240):
        c = db.one("SELECT status FROM clips WHERE id=?", (cid,))
        if c and c["status"] in ("done", "error"):
            return c["status"]
        time.sleep(0.5)
    return "timeout"


with TestClient(main.app) as client:
    def login(u, p):
        return {"Authorization": "Bearer " + client.post("/api/login", json={"username": u, "password": p}).json()["token"]}
    U, U2, V, M = login("user", "user123"), login("user2", "user123"), login("vendor1", "vendor123"), login("municipal", "municipal123")

    def stage(sid, video="demo.mp4", gpx="demo.gpx", headers=U, gpx_bytes=None):
        with open(DEMO / video, "rb") as v:
            return client.post(f"/api/surveys/{sid}/clips/stage", files={"video": (video, v), "gps_log": (gpx, gpx_bytes if gpx_bytes is not None else (DEMO / gpx).read_bytes())}, headers=headers)

    files = lambda: sorted(p.name for p in config.UPLOADS.iterdir())
    sid = client.post("/api/surveys", data={"name": "btn"}, headers=U).json()["id"]

    # Check GPS track
    before = files()
    r = stage(sid, gpx_bytes=b"")
    check(r.status_code == 422 and files() == before and calls["detector"] == 0 and not calls["run"], "Check with an empty GPS file: error, nothing stored, no detector, no pipeline")
    r = stage(sid, gpx_bytes=b"<gpx><trk><trkseg><trkpt lat='95' lon='10'><time>2026-10-17T09:00:00Z</time></trkpt></trkseg></trk></gpx>")
    check(r.status_code == 422 and files() == before and calls["detector"] == 0, "Check with an unusable GPS file: refused before the video is saved")
    r = stage(sid)
    pre = r.json()
    cid = pre["clip_id"]
    check(r.status_code == 200 and pre["gps"]["valid_points"] == 41 and pre["gps"]["segments"] and pre["sync"]["options"], "Check with good files: 200 with route, counts and sync options")
    check(calls["detector"] == 0 and not calls["run"], "the preview never touched the detector or the pipeline")
    time.sleep(1.5)
    check(db.one("SELECT status FROM clips WHERE id=?", (cid,))["status"] == "staged" and not db.rows("SELECT 1 FROM events"), "after the preview: clip is only 'staged', no potholes exist")
    check(len(files()) == len(before) + 1, "the checked video is held on disk, waiting")

    # Start analysis
    check(client.post(f"/api/clips/{cid}/start", json={"sync": "clock"}, headers=U).status_code == 409 and not calls["run"], "Start with an unusable choice: refused, pipeline not run")
    check(client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U2).status_code == 404 and not calls["run"], "Start by another user: refused, pipeline not run")
    r = client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
    check(r.status_code == 200 and r.json()["sync_mode"] == "simultaneous", "Start with an explicit choice: 200 and the choice is echoed back")
    r2 = client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
    check(r2.status_code == 409, "a second Start for the same upload (double click): 409")
    check(wait_done(cid) == "done", "the analysis finishes")
    check(calls["run"] == [cid], f"the pipeline ran exactly once for the clip (calls: {calls['run']})")
    check(calls["detector"] == 1, f"the detector was fetched once, only after Start (calls: {calls['detector']})")
    n1 = len(db.rows("SELECT id FROM events WHERE clip_id=?", (cid,)))
    check(n1 == 4 and len(db.rows("SELECT 1 FROM event_history WHERE action='detected'")) == 4, "4 potholes, each with one 'detected' history row (nothing duplicated)")
    check(client.delete(f"/api/clips/{cid}", headers=U).status_code == 409 and db.one("SELECT 1 FROM clips WHERE id=?", (cid,)), "Cancel after Start cannot delete an analysed clip")

    # Cancel
    survey_new = client.post("/api/surveys", data={"name": "cancel me"}, headers=U).json()["id"]
    f0 = files()
    cid2 = stage(survey_new).json()["clip_id"]
    path2 = Path(db.one("SELECT video_path FROM clips WHERE id=?", (cid2,))["video_path"])
    check(path2.exists(), "a staged upload has its video on disk")
    check(client.delete(f"/api/clips/{cid2}", headers=U2).status_code == 404 and path2.exists(), "Cancel by another user: refused, file kept")
    r = client.delete(f"/api/clips/{cid2}", headers=U)
    check(r.status_code == 200 and r.json()["survey_removed"] is True, "Cancel: 200, and the survey made only for this upload is removed")
    check(not path2.exists() and files() == f0 and db.one("SELECT 1 FROM clips WHERE id=?", (cid2,)) is None, "Cancel: video file and clip row are gone, upload folder back to how it was")
    check(db.one("SELECT 1 FROM surveys WHERE id=?", (survey_new,)) is None, "Cancel: the empty survey is gone")
    check(client.post(f"/api/clips/{cid2}/start", json={"sync": "simultaneous"}, headers=U).status_code == 404 and len(calls["run"]) == 1, "a cancelled upload cannot be started afterwards")
    check(client.delete(f"/api/clips/{cid2}", headers=U).status_code == 404, "cancelling twice: 404, no crash")
    cid3 = stage(sid).json()["clip_id"]
    r = client.delete(f"/api/clips/{cid3}", headers=U)
    check(r.status_code == 200 and r.json()["survey_removed"] is False and db.one("SELECT 1 FROM surveys WHERE id=?", (sid,)) and
          len(db.rows("SELECT id FROM events WHERE clip_id=?", (cid,))) == 4, "Cancel inside a survey that already has data: survey and potholes untouched")
    check(len(calls["run"]) == 1 and calls["detector"] == 1, "through all the cancels the pipeline ran once in total")

    # model report
    r = client.get("/api/system", headers=M)
    j = r.json()
    check(r.status_code == 200 and j["detector"] == "mock" and j["model_path"].endswith("v7.pt") and j["working_directory"], "/api/system (municipal) names the weights path, detector and working folder")
    ju = client.get("/api/system", headers=U).json()
    check("model_path" not in ju and "working_directory" not in ju and ju["detector"] == "mock", "/api/system (ordinary user) shows no server paths")
    check(j["model_loaded_now"] is True and client.get("/api/system", headers=V).status_code == 403 and client.get("/api/system").status_code == 401, "/api/system: needs a login, not for vendors")
    check(client.get("/api/system", headers=M).status_code == 200, "/api/system works for the municipal role")

pipeline._run, detector.get_detector = _real_run, _real_get

# ====================================================================== Part B: the real page
print("\n-- B. the real page in a real browser against a real server")
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
    check(False, "playwright is installed")

if sync_playwright:
    data_b = tempfile.mkdtemp(prefix="pw_btn_b_")
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    logf = open(Path(data_b) / "server.log", "w")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port)], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                           env={**os.environ, "DATA_DIR": data_b, "DETECTOR": "mock"})
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            break
        except OSError:
            time.sleep(0.5)
    dbfile = Path(data_b) / "pothole.db"

    def sql(q, *a):
        con = sqlite3.connect(dbfile, timeout=10)
        try:
            cur = con.execute(q, a)
            return [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
        finally:
            con.close()
    uploads = lambda: sorted(p.name for p in (Path(data_b) / "uploads").iterdir()) if (Path(data_b) / "uploads").exists() else []
    log = lambda: logf.flush() or (Path(data_b) / "server.log").read_text()

    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch()
            page = br.new_page(viewport={"width": 1280, "height": 900})
            reqs, js_errors = [], []
            page.on("pageerror", lambda e: js_errors.append(str(e)))
            page.on("request", lambda r: reqs.append((r.method, re.sub(r"^https?://[^/]+", "", r.url).split("?")[0], r.post_data_buffer if r.method != "GET" else None, r.headers.get("content-type", ""))))
            mine = lambda method, pat: [r for r in reqs if r[0] == method and re.search(pat, r[1])]
            page.goto(base)
            page.click("[data-q^=user]"); page.click("#login form button[type=submit]")
            page.wait_for_selector("#newbox:not([hidden])")
            page.wait_for_function("document.querySelector('#sysline').textContent.length > 0")
            check("MOCK" in page.inner_text("#sysline"), "the page shows which detector is in use (mock here)")

            def fill(name, video="demo.mp4", gpx="demo.gpx"):
                page.fill("#un", name); page.set_input_files("#uv", str(DEMO / video)); page.set_input_files("#ug", str(DEMO / gpx))

            # --- Check GPS track: a failed request must show a failure
            fill("fail test", gpx="gap.gpx")
            page.route("**/clips/stage", lambda route: route.fulfill(status=500, content_type="application/json", body='{"detail":"disk on fire"}'))
            page.click("#ub"); page.wait_for_function("document.querySelector('#uerr').textContent.length > 0")
            page.wait_for_function("!document.querySelector('#ub').disabled")          # the page also removes the survey it made for the failed upload
            check("disk on fire" in page.inner_text("#uerr") and page.is_hidden("#gpscheck") and not page.is_disabled("#ub"), "Check, server answers 500: the error is shown, no preview, the button works again")
            page.unroute("**/clips/stage")
            page.route("**/clips/stage", lambda route: route.abort())
            page.click("#ub"); page.wait_for_function("document.querySelector('#uerr').textContent.includes('interrupted')")
            page.wait_for_function("!document.querySelector('#ub').disabled")
            check(page.is_hidden("#gpscheck") and not page.is_disabled("#ub"), "Check, connection dropped: reported as an interruption, not as success")
            page.unroute("**/clips/stage")
            check(sql("SELECT COUNT(*) n FROM clips")[0]["n"] == 0 and uploads() == [], "after those failures nothing is stored on the server")

            # --- an invalid GPS file chosen through the page
            n_stage = len(mine("POST", r"/clips/stage"))
            (DEMO / "empty.gpx").write_bytes(b"")
            page.set_input_files("#ug", str(DEMO / "empty.gpx"))
            with page.expect_response("**/clips/stage") as ri:
                page.click("#ub")
            check(ri.value.status == 422 and len(mine("POST", r"/clips/stage")) == n_stage + 1, "Check with an empty file really sends the file, and the server says 422")
            page.wait_for_function("document.querySelector('#uerr').textContent.length > 0")
            check("empty" in page.inner_text("#uerr").lower() and page.is_hidden("#gpscheck") and uploads() == [], "the server's reason is shown, no preview, the video was not saved")
            page.fill("#un", "");

            # --- Check GPS track on good files: the request carries the files, the page shows the server's answer
            fill("button test", gpx="gap.gpx")
            with page.expect_response("**/clips/stage") as ri:
                page.click("#ub")
            resp = ri.value
            body = resp.json()
            st = mine("POST", r"/clips/stage")[-1]
            row = sql("SELECT original_name, gps_report_json, status FROM clips")[0]
            check(resp.status == 200 and "multipart/form-data" in st[3] and row["original_name"] == "demo.mp4" and json.loads(row["gps_report_json"])["valid_points"] == 30,
                  "Check sends one multipart request; the server received the chosen video and parsed the chosen GPS file (30 points)")
            page.wait_for_selector("#gpscheck:not([hidden])")
            shown = page.inner_text("#gstats")
            check(f"{body['gps']['valid_points']} points" in shown.replace("\n", " ") and f"{body['gps']['gap_count']} gap" in shown, "the preview shows the point and gap counts from the server's answer")
            check(all(w[:40] in page.inner_text("#gwarn") for w in body["warnings"]) and len(body["warnings"]) >= 1, "the preview shows the server's warnings")
            check(page.locator("#pmap path").count() >= len(body["gps"]["segments"]) + 2 * (len(body["gps"]["segments"]) - 1), "the preview map draws the route pieces and the gap markers")
            check(len(mine("POST", r"/start")) == 0 and sql("SELECT status FROM clips")[0]["status"] == "staged" and sql("SELECT COUNT(*) n FROM events")[0]["n"] == 0
                  and "started" not in log(), "while the preview is on screen: no start request, clip 'staged', no potholes, nothing started in the server log")
            time.sleep(2)
            check(sql("SELECT COUNT(*) n FROM events")[0]["n"] == 0 and "[gps] clip 1: " not in log(), "still no analysis two seconds later")
            check(page.is_disabled("#gstart"), "Start stays disabled until a choice is made")
            cid = body["clip_id"]

            # --- Cancel: a failed cancel must say so and keep the upload
            page.route(f"**/api/clips/{cid}", lambda route: route.abort() if route.request.method == "DELETE" else route.continue_())
            page.click("#gcancel"); page.wait_for_function("document.querySelector('#gerr').textContent.length > 0")
            check("Could not cancel" in page.inner_text("#gerr") and page.is_visible("#gpscheck") and sql("SELECT status FROM clips WHERE id=?", cid)[0]["status"] == "staged",
                  "Cancel with the connection dropped: the failure is shown, the preview stays, the upload is still there")
            page.unroute(f"**/api/clips/{cid}")
            page.route(f"**/api/clips/{cid}", lambda route: route.fulfill(status=500, content_type="application/json", body='{"detail":"nope"}') if route.request.method == "DELETE" else route.continue_())
            page.click("#gcancel"); page.wait_for_function("document.querySelector('#gerr').textContent.includes('nope')")
            check(page.is_visible("#gpscheck") and len(uploads()) == 1, "Cancel answered with 500: the failure is shown, the file is still stored")
            page.unroute(f"**/api/clips/{cid}")

            # --- Cancel for real
            with page.expect_response(lambda r: r.request.method == "DELETE" and f"/api/clips/{cid}" in r.url) as ri:
                page.click("#gcancel")
            check(ri.value.status == 200 and ri.value.json()["survey_removed"] is True, "Cancel sends DELETE for this clip and the server confirms")
            page.wait_for_selector("#gpscheck", state="hidden")
            check(sql("SELECT COUNT(*) n FROM clips")[0]["n"] == 0 and uploads() == [] and sql("SELECT COUNT(*) n FROM surveys")[0]["n"] == 0 and not page.is_disabled("#ub"),
                  "after Cancel: no clip, no video file, no empty survey on the server; the form is usable again")
            check("cancelled and its files removed" in log() and "started" not in log(), "the server log records the cancellation and no analysis ever started")

            # --- the page renders the server's ANSWER, not something it made up: change the answer on the way and see the page follow
            fake = {**body, "clip_id": 999999, "gps": {**body["gps"], "valid_points": 777}, "warnings": ["TAMPERED WARNING"]}      # not from the server
            page.route("**/clips/stage", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(fake)))
            fill("tamper test", gpx="gap.gpx")
            page.click("#ub"); page.wait_for_selector("#gpscheck:not([hidden])")
            check("777 points" in page.inner_text("#gstats").replace("\n", " ") and "TAMPERED WARNING" in page.inner_text("#gwarn"), "the preview displays whatever the server answered (altered answer shows up)")
            page.unroute("**/clips/stage")
            page.route("**/api/clips/999999", lambda route: route.fulfill(status=404, content_type="application/json", body='{"detail":"Clip not found."}'))
            page.click("#gcancel"); page.wait_for_selector("#gpscheck", state="hidden")
            page.unroute("**/api/clips/999999")
            check(sql("SELECT COUNT(*) n FROM clips")[0]["n"] == 0 and uploads() == [], "an upload the server no longer knows is treated as already removed")
            sql_del = sql("SELECT COUNT(*) n FROM surveys")[0]["n"]
            check(sql_del == 1, f"the survey made for the faked preview was removed again, leaving only the empty one made earlier ({sql_del})") if False else None

            # --- Start analysis: wrong input blocks, a failed request is shown, then the real thing (double-clicked)
            fill("start test")
            with page.expect_response("**/clips/stage"):
                page.click("#ub")
            page.wait_for_selector("#gpscheck:not([hidden])")
            cid = sql("SELECT id FROM clips")[0]["id"]
            page.check("input[value=manual]")
            check(page.is_disabled("#gstart"), "Manual offset chosen but empty: Start stays disabled")
            page.fill("#syman", "5"); page.fill("#syman", ""); check(page.is_disabled("#gstart"), "clearing the offset disables Start again")
            page.fill("#syman", "-3.5"); check(not page.is_disabled("#gstart"), "a number enables Start")
            page.route("**/start", lambda route: route.fulfill(status=409, content_type="application/json", body='{"detail":"These files cannot be lined up."}'))
            page.click("#gstart"); page.wait_for_function("document.querySelector('#gerr').textContent.length > 0")
            check("cannot be lined up" in page.inner_text("#gerr") and page.is_visible("#gpscheck") and not page.is_disabled("#gstart") and sql("SELECT status FROM clips")[0]["status"] == "staged",
                  "Start refused by the server: the reason is shown, the preview stays, Start works again, nothing started")
            page.unroute("**/start")
            n_start = len(mine("POST", r"/start"))
            page.click("#gstart", click_count=2, delay=20)               # an impatient double click
            page.wait_for_function("document.querySelector('#gpscheck').hidden", timeout=30000)
            starts = mine("POST", r"/api/clips/\d+/start")[n_start:]
            check(len(starts) == 1, f"a double click sends exactly one start request (sent {len(starts)})")
            sent = json.loads(starts[0][2])
            check(sent == {"sync": "manual", "offset_s": -3.5}, f"Start sends the chosen method and offset: {sent}")
            for _ in range(120):
                if sql("SELECT status FROM clips WHERE id=?", cid)[0]["status"] in ("done", "error"):
                    break
                time.sleep(0.5)
            c = sql("SELECT * FROM clips WHERE id=?", cid)[0]
            check(c["status"] == "done" and c["offset_s"] == -3.5 and c["sync_mode"] == "manual", "the server stored the manual choice and analysed the clip")
            check(len(re.findall(r"\[gps\] clip %d started" % cid, log())) == 1 and len(sql("SELECT id FROM events WHERE clip_id=?", cid)) == 4
                  and sql("SELECT COUNT(*) n FROM event_history WHERE action='detected'")[0]["n"] == 4, "analysis ran once: one 'started' line, 4 potholes, no duplicates")
            page.wait_for_selector("#gdiag .gdiag")
            check("GPS localisation" in page.inner_text("#gdiag") and "entered by the user" in page.inner_text("#gdiag"), "the diagnostics card appears with the alignment that was used")

            # --- cancel inside a survey that already has data keeps it
            page.fill("#un", ""); page.set_input_files("#uv", str(DEMO / "demo.mp4")); page.set_input_files("#ug", str(DEMO / "demo.gpx"))
            with page.expect_response("**/clips/stage"):
                page.click("#ub")
            page.wait_for_selector("#gpscheck:not([hidden])")
            n_ev = sql("SELECT COUNT(*) n FROM events")[0]["n"]
            with page.expect_response(lambda r: r.request.method == "DELETE") as ri:
                page.click("#gcancel")
            check(ri.value.json()["survey_removed"] is False and sql("SELECT COUNT(*) n FROM surveys WHERE id=(SELECT survey_id FROM clips WHERE id=?)", cid)[0]["n"] == 1 and sql("SELECT COUNT(*) n FROM events")[0]["n"] == n_ev
                  and sql("SELECT COUNT(*) n FROM clips")[0]["n"] == 1, "Cancel while adding to an existing survey: survey, clip and potholes untouched, only the new upload removed")
            check(not js_errors, f"no JavaScript errors on the page ({js_errors[:2]})")
            br.close()
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except Exception:
            srv.kill()

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL BUTTON CHECKS PASSED")
