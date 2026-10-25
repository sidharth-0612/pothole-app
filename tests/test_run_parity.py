"""Do the website and the stand-alone tool analyse a video the same way, and can two runs be compared?

    python tests/test_run_parity.py        (needs demo_data: python tests/make_demo.py demo_data)

Mock detector and a synthetic video: this proves the PLUMBING is shared and consistent. It says nothing about the trained model.
Real YOLO is not used anywhere in this file.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = tempfile.mkdtemp(prefix="pw_parity_")
os.environ["DATA_DIR"], os.environ["DETECTOR"] = DATA, "mock"
DEMO = ROOT / "demo_data"
RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


import cv2  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import analysis, config, db, detector, main, pipeline, runinfo  # noqa: E402

work = Path(tempfile.mkdtemp(prefix="pw_parity_out_"))
# ---------------------------------------------------------------- the old local-run difference
r = subprocess.run([sys.executable, str(ROOT / "tools/detect_video.py"), "--video", str(DEMO / "demo.mp4"), "--stride", "3", "--mock", "--out", str(work / "x")],
                   capture_output=True, text=True, env={**os.environ, "DETECTOR": "mock"})
check(r.returncode != 0 and "--stride was removed" in (r.stdout + r.stderr), "the local tool no longer accepts --stride (it analysed different frames from the website)")

r = subprocess.run([sys.executable, str(ROOT / "tools/detect_video.py"), "--video", str(DEMO / "demo.mp4"), "--mock", "--out", str(work / "local")],
                   capture_output=True, text=True, env={**os.environ, "DETECTOR": "mock"})
local_json = work / "local" / "demo_run.json"
check(r.returncode == 0 and local_json.exists(), "the local tool runs and writes a run report")

with TestClient(main.app) as client:
    tok = lambda u, p: {"Authorization": "Bearer " + client.post("/api/login", json={"username": u, "password": p}).json()["token"]}
    U, U2, M, V = tok("user", "user123"), tok("user2", "user123"), tok("municipal", "municipal123"), tok("vendor1", "vendor123")
    sid = client.post("/api/surveys", data={"name": "parity"}, headers=U).json()["id"]

    def upload(video="demo.mp4", gpx="demo.gpx", sid_=None):
        with open(DEMO / video, "rb") as v:
            cid = client.post(f"/api/surveys/{sid_ or sid}/clips/stage", files={"video": (video, v), "gps_log": (gpx, (DEMO / gpx).read_bytes())}, headers=U).json()["clip_id"]
        client.start = client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
        for _ in range(240):
            if db.one("SELECT status FROM clips WHERE id=?", (cid,))["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        return cid

    cid = upload()
    web = client.get(f"/api/clips/{cid}/run-report", headers=U)
    web_json = work / "web_run.json"
    web_json.write_text(web.text)
    check(web.status_code == 200 and {"run", "funnel", "events"} <= set(web.json()), "the website serves a run report for the clip")

    # same video, same code: the two paths agree at every stage
    cmp = subprocess.run([sys.executable, str(ROOT / "tools/compare_runs.py"), str(local_json), str(web_json)], capture_output=True, text=True)
    check(cmp.returncode == 0 and "identical at every stage" in cmp.stdout, "local tool and website give identical results at every stage for the same video")
    if cmp.returncode:
        print(cmp.stdout)
    L, W = json.loads(local_json.read_text()), web.json()
    check(L["run"]["build"] == W["run"]["build"] == runinfo.build_id() and L["run"]["video"]["id"] == W["run"]["video"]["id"], "same build id and same video fingerprint")
    check(L["funnel"]["frames_sampled"] == W["funnel"]["frames_sampled"] > 100, f"both sampled the same frames ({W['funnel']['frames_sampled']})")

    # the comparer finds the FIRST difference
    mut = json.loads(web_json.read_text())
    mut["funnel"]["frames_sampled"] += 40
    mut["funnel"]["candidates"] += 3
    p2 = work / "mut.json"
    p2.write_text(json.dumps(mut))
    c2 = subprocess.run([sys.executable, str(ROOT / "tools/compare_runs.py"), str(local_json), str(p2)], capture_output=True, text=True)
    check(c2.returncode == 1 and "First difference: [5 sampling] frames sampled" in c2.stdout, "compare_runs names the first stage where two runs differ (sampling)")
    mut = json.loads(web_json.read_text())
    mut["run"]["settings"]["MIN_EVENT_CONF"] = 0.5
    mut["run"]["model"]["id"] = "deadbeef0000"
    p3 = work / "mut2.json"
    p3.write_text(json.dumps(mut))
    c3 = subprocess.run([sys.executable, str(ROOT / "tools/compare_runs.py"), str(local_json), str(p3)], capture_output=True, text=True)
    check("First difference: [2 model] weights content id" in c3.stdout and "MIN_EVENT_CONF" in c3.stdout, "different weights are reported before different settings")

    # the old stride-3 sampling really did analyse different frames
    config.SAMPLE_FPS = 10.0
    other = subprocess.run([sys.executable, str(ROOT / "tools/detect_video.py"), "--video", str(DEMO / "demo.mp4"), "--mock", "--sample-fps", "10", "--out", str(work / "l10")],
                           capture_output=True, text=True, env={**os.environ, "DETECTOR": "mock"})
    config.SAMPLE_FPS = 5.0
    c4 = subprocess.run([sys.executable, str(ROOT / "tools/compare_runs.py"), str(work / "l10" / "demo_run.json"), str(web_json)], capture_output=True, text=True)
    check("NOTE: --sample-fps 10 differs" in other.stdout and "[3 settings] SAMPLE_FPS" in c4.stdout, "a different sampling rate is caught as a settings difference, and the tool warns about it")

    # ---- no private data in anything the page or the report shows
    blob = web.text + json.dumps(client.get("/api/build").json())
    check(DATA not in blob and str(ROOT) not in blob and "weights" not in json.dumps(client.get("/api/build").json()).lower().replace("weights file", ""), "reports and /api/build contain no server paths")
    b = client.get("/api/build")
    check(b.status_code == 200 and b.json()["build"] == runinfo.build_id() and "settings" in b.json() and "password" not in b.text.lower(), "/api/build works without a login and shows build, detector, model and settings")
    su, sm = client.get("/api/system", headers=U).json(), client.get("/api/system", headers=M).json()
    check("model_path" not in su and "data_dir" not in su and "model_path" in sm, "server paths are shown to the municipal role only")
    check(client.get(f"/api/clips/{cid}/run-report", headers=U2).status_code == 404 and client.get(f"/api/clips/{cid}/run-report", headers=V).status_code == 403
          and client.get(f"/api/clips/{cid}/run-report", headers=M).status_code in (200, 404), "run reports: not for other users or vendors")

    # ---- the same events in the report, the database, and the API
    d = client.get(f"/api/surveys/{sid}", headers=U).json()
    api_t = sorted(round(e["t"], 2) for e in d["events"] if e["clip_id"] == cid)
    check(api_t == sorted(e["t"] for e in W["events"]) == sorted(round(r_["t"], 2) for r_ in db.rows("SELECT t FROM events WHERE clip_id=?", (cid,))), "report, database and API list the same events")

    # ---- GPS never changes how many potholes there are
    counts = {}
    for gpx in ("demo.gpx", "demo_short.gpx", "gap.gpx"):
        s2 = client.post("/api/surveys", data={"name": gpx}, headers=U).json()["id"]
        c_ = upload(gpx=gpx, sid_=s2)
        counts[gpx] = (len(db.rows("SELECT id FROM events WHERE clip_id=?", (c_,))), json.loads(db.one("SELECT fsi_report_json FROM clips WHERE id=?", (c_,))["fsi_report_json"])["funnel"]["final_events"])
    check(len({v[0] for v in counts.values()}) == 1 and all(a == b_ for a, b_ in counts.values()), f"same video with three different GPS tracks: same number of events {counts}")

    # ---- repeated processing creates nothing and changes nothing
    n0 = len(db.rows("SELECT id FROM events"))
    pipeline._run(cid)
    c_row = db.one("SELECT status, error FROM clips WHERE id=?", (cid,))
    check(len(db.rows("SELECT id FROM events")) == n0 and c_row["status"] == "done" and not c_row["error"], "analysing a finished clip again creates no events and does not mark it as failed")
    check(client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U).status_code == 409, "starting it again through the website is refused")

    # ---- failures are reported, not hidden
    real = analysis.analyse
    analysis.analyse = lambda *a, **k: (_ for _ in ()).throw(analysis.VideoError("The video could not be opened."))
    s3 = client.post("/api/surveys", data={"name": "fail1"}, headers=U).json()["id"]
    c_fail = upload(sid_=s3)
    analysis.analyse = real
    row = db.one("SELECT status, error FROM clips WHERE id=?", (c_fail,))
    api_clip = client.get(f"/api/surveys/{s3}", headers=U).json()["clips"][0]
    check(row["status"] == "error" and "could not be opened" in row["error"] and not db.rows("SELECT 1 FROM events WHERE clip_id=?", (c_fail,)), "a failed analysis: clip marked as error with the reason, no events")
    check(api_clip["status"] == "error" and api_clip["error"] and api_clip["fsi"] is None, "the API reports the failure and carries no processing report that could pass for a result")

    real_ann = detector.annotate
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_ann(*a, **k)
    detector.annotate = flaky
    pipeline.detector.annotate = flaky
    s4 = client.post("/api/surveys", data={"name": "fail2"}, headers=U).json()["id"]
    c_part = upload(sid_=s4)
    detector.annotate = pipeline.detector.annotate = real_ann
    row = db.one("SELECT status, error FROM clips WHERE id=?", (c_part,))
    check(row["status"] == "error" and "disk full" in row["error"] and "stopped part-way" in row["error"], "a failure half-way through saving says so, and says the list is incomplete")

    # ---- rotated phone video: the grouping uses the size of the decoded frame
    rot = work / "rot.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-display_rotation", "90", "-i", str(DEMO / "demo.mp4"), "-c", "copy", str(rot)], check=False)
    if rot.exists():
        res = analysis.analyse(rot, detector.get_detector())
        cap = cv2.VideoCapture(str(rot))
        _, fr = cap.read()
        cap.release()
        check((res["h"], res["w"]) == fr.shape[:2], f"frame size used for grouping equals the decoded frame ({res['w']}x{res['h']})")
    else:
        print("SKIP  rotated video (ffmpeg not available)")

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL RUN PARITY CHECKS PASSED")
