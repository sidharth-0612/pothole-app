"""The grouping inside the real upload flow: what the website uploads, what is saved, what the API returns.

    python tests/test_fsi_pipeline.py        (needs demo_data: python tests/make_demo.py demo_data)

Uses a throw-away data folder and the MOCK detector (dark blobs in the synthetic demo video), so it tests the plumbing and the
bookkeeping, not how good the trained model is. Real YOLO inference is not part of this test.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="pw_fsi_")
os.environ["DETECTOR"] = "mock"
DEMO = ROOT / "demo_data"
RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


from fastapi.testclient import TestClient  # noqa: E402

from app import config, db, main  # noqa: E402
from app.fsi import regroup  # noqa: E402

with TestClient(main.app) as client:
    tok = lambda u, p: {"Authorization": "Bearer " + client.post("/api/login", json={"username": u, "password": p}).json()["token"]}
    U, M, V = tok("user", "user123"), tok("municipal", "municipal123"), tok("vendor1", "vendor123")
    sid = client.post("/api/surveys", data={"name": "fsi"}, headers=U).json()["id"]

    def upload(gpx):
        with open(DEMO / "demo.mp4", "rb") as v:
            cid = client.post(f"/api/surveys/{sid}/clips/stage", files={"video": ("d.mp4", v), "gps_log": (gpx, (DEMO / gpx).read_bytes())}, headers=U).json()["clip_id"]
        client.post(f"/api/clips/{cid}/start", json={"sync": "simultaneous"}, headers=U)
        for _ in range(240):
            if db.one("SELECT status FROM clips WHERE id=?", (cid,))["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        return cid

    cid = upload("demo.gpx")
    d = client.get(f"/api/surveys/{sid}", headers=U).json()
    clip = next(c for c in d["clips"] if c["id"] == cid)
    f = clip["fsi"]
    rows = db.rows("SELECT * FROM events WHERE clip_id=? ORDER BY t", (cid,))
    api_ev = [e for e in d["events"] if e["clip_id"] == cid]

    check(clip["status"] == "done" and f is not None, "the clip carries a processing funnel")
    check(f["frames_sampled"] > 100 and f["candidates"] > 0, f"frames sampled and candidates counted ({f['frames_sampled']} frames, {f['candidates']} candidates)")
    kept = f["candidates"] - f["roi_rejected"] - f["same_frame_duplicates"]
    check(kept == f["joined_existing_track"] + f["started_new_track"], "every candidate is accounted for: area filter, duplicate, joined a group, or started one")
    check(f["tracks_before_merge"] - f["joined_after_gap"] == f["tracks_after_merge"], "groups before and after joining add up")
    check(f["tracks_after_merge"] == f["final_events"] + f["rejected_too_few_frames"] + f["rejected_low_confidence"] + f["rejected_both"], "every group is either an event or has a recorded reason for being dropped")
    check(f["final_events"] == f["saved_to_database"] == f["saved_now"] == len(rows) == len(api_ev) == f["returned_by_api"],
          f"events kept = saved = returned by the API ({f['final_events']} / {f['saved_to_database']} / {len(rows)} / {len(api_ev)})")
    check({e["id"] for e in api_ev} == {r["id"] for r in rows} and all(a["t"] == b["t"] and a["severity"] == b["severity"] for a, b in zip(api_ev, rows)),
          "the events the API returns are exactly the saved ones, with the same times and severity")
    check(f["with_map_position"] == sum(1 for e in api_ev if e["lat"] is not None), "the map-position count matches the events that have coordinates")

    # the same grouping, run again from the saved detections, gives the same events: one implementation, tunable offline
    saved = json.loads((config.DETS / f"clip_{cid}.json").read_text())
    ev2, rep2 = regroup(saved["dets"], saved["w"], saved["h"])
    check(len(saved["dets"]) == f["candidates"], "the detections file holds every candidate the model produced")
    check([round(e["t"], 2) for e in ev2] == [round(r["t"], 2) for r in rows] and [e["severity"] for e in ev2] == [r["severity"] for r in rows],
          "regrouping the saved detections offline reproduces the saved events")
    check(rep2["final_events"] == f["final_events"] and rep2["rejected_low_confidence"] == f["rejected_low_confidence"], "and the same drop counts")
    check(saved["fsi_settings"]["MIN_HITS"] == config.MIN_HITS, "the settings used are stored with the detections")

    # unlocated events are kept, listed, and have no invented position
    cid2 = upload("demo_short.gpx")
    d2 = client.get(f"/api/surveys/{sid}", headers=U).json()
    f2 = next(c for c in d2["clips"] if c["id"] == cid2)["fsi"]
    ev_b = [e for e in d2["events"] if e["clip_id"] == cid2]
    un = [e for e in ev_b if e["lat"] is None]
    check(un and f2["returned_by_api"] == f2["final_events"] == len(ev_b), "events outside the GPS track are still saved and returned")
    check(all(e["lon"] is None and e["gps_ok"] == 0 and e["gps_reason"] for e in un), "unlocated events carry no coordinates and say why")
    check(f2["with_map_position"] == len(ev_b) - len(un) and f2["final_events"] == f["final_events"], "the funnel counts them: same events, fewer map positions")

    # rejecting a detection keeps it in the funnel counts
    first = api_ev[0]["id"]
    r = client.post(f"/api/events/{first}/reject-detection", json={"reason_code": "shadow", "note": "just a shadow on the road"}, headers=M)
    check(r.status_code == 200, f"a municipal reviewer can reject a detection ({r.status_code})")
    f3 = next(c for c in client.get(f"/api/surveys/{sid}", headers=U).json()["clips"] if c["id"] == cid)["fsi"]
    check(f3["returned_by_api"] == f["returned_by_api"] and f3["rejected_by_reviewer"] == 1 and f3["saved_now"] == f["saved_now"], "a reviewer's rejection is visible in the funnel and no record is lost")

    # who sees the funnel
    rv = client.get(f"/api/surveys/{sid}", headers=V)
    check(rv.status_code == 404 or (rv.status_code == 200 and rv.json()["clips"] == []), "vendors get no clips and no funnel")
    check("fsi_report_json" not in json.dumps(d), "the raw database column is not leaked in the API")

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL FSI PIPELINE CHECKS PASSED")
