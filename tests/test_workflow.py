"""Review and repair workflow: transitions, permissions, history, and the upgrade of an older database.

    python tests/test_workflow.py

Runs the real FastAPI app in this process with a throw-away data folder. No video, no model and no server needed.
"""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = tempfile.mkdtemp(prefix="pw_workflow_")
os.environ["DATA_DIR"] = DATA
os.environ["DETECTOR"] = "mock"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config, db, main, workflow  # noqa: E402

RESULTS = []


def check(ok, name):
    RESULTS.append((bool(ok), name))
    print(("PASS  " if ok else "FAIL  ") + name)


def jpeg(colour=120):
    return cv2.imencode(".jpg", np.full((240, 320, 3), colour, np.uint8))[1].tobytes()


def raises_db(sql, args=()):
    try:
        with db.conn() as c:
            c.execute(sql, args)
        return False
    except sqlite3.DatabaseError:
        return True


with TestClient(main.app) as client:
    def login(u, p):
        r = client.post("/api/login", json={"username": u, "password": p})
        assert r.status_code == 200, r.text
        return {"Authorization": "Bearer " + r.json()["token"]}

    H = {"user": login("user", "user123"), "user2": login("user2", "user123"),
         "muni": login("municipal", "municipal123"), "v1": login("vendor1", "vendor123"),
         "v2": login("vendor2", "vendor123")}

    sid = db.run("INSERT INTO surveys(owner,name,created_at) VALUES('user','Synthetic road',?)", (db.now(),))

    def new_event(sev="Medium"):
        eid = db.run("INSERT INTO events(survey_id,clip_id,t,lat,lon,conf,hits,area_pct,severity,gps_ok,updated_at)"
                     " VALUES(?,?,?,?,?,?,?,?,?,1,?)", (sid, 1, 10.0, 17.40, 78.40, 0.9, 6, 3.0, sev, db.now()))
        workflow.log_system(eid, "detected", "new")
        (config.SNAPS / f"{eid}.jpg").write_bytes(jpeg(200))
        return eid

    def post(path, who, **kw):
        return client.post(path, headers=H[who], **kw)

    def ev(eid):
        return db.one("SELECT * FROM events WHERE id=?", (eid,))

    def actions(eid):
        return [h["action"] for h in db.rows("SELECT action FROM event_history WHERE event_id=? ORDER BY id", (eid,))]

    # ---------------------------------------------------------------- A. reject a false detection
    print("\n-- A. reject detection (false positive)")
    a = new_event()
    check(post(f"/api/events/{a}/reject-detection", "muni", json={"reason_code": "", "note": ""}).status_code == 400,
          "reject needs a reason")
    check(post(f"/api/events/{a}/reject-detection", "muni", json={"reason_code": "nonsense", "note": ""}).status_code == 400,
          "reject refuses an unknown reason")
    check(post(f"/api/events/{a}/reject-detection", "muni", json={"reason_code": "other", "note": ""}).status_code == 400,
          "'other' needs an explanation")
    for who in ("user", "v1", "v2"):
        check(post(f"/api/events/{a}/reject-detection", who, json={"reason_code": "shadow", "note": ""}).status_code == 403,
              f"{who} cannot reject a detection")
    check(ev(a)["status"] == "new", "refused attempts changed nothing")
    r = post(f"/api/events/{a}/reject-detection", "muni", json={"reason_code": "manhole", "note": "closed cover, left lane"})
    e = ev(a)
    check(r.status_code == 200 and e["status"] == "rejected", "municipal rejects a detection")
    check(e["reject_code"] == "manhole" and e["reject_note"] == "closed cover, left lane" and e["rejected_by"] == "municipal"
          and e["rejected_at"], "reason, note, reviewer and time are kept on the record")
    check(e["lat"] == 17.40 and e["severity"] == "Medium" and (config.SNAPS / f"{a}.jpg").exists(),
          "location, severity and detection image are kept")
    check(client.get(f"/api/events/{a}/snap", headers=H["muni"]).status_code == 200
          and client.get(f"/api/events/{a}/snap", headers=H["user"]).status_code == 200, "image still readable")
    surveys = client.get("/api/surveys", headers=H["muni"]).json()
    mine = next(s for s in surveys if s["id"] == sid)
    check(mine["events"] == 0 and mine["rejected"] == 1, "not counted as an active pothole, counted as rejected")
    detail = client.get(f"/api/surveys/{sid}", headers=H["muni"]).json()
    check(any(x["id"] == a and x["status"] == "rejected" for x in detail["events"]), "rejected detection is still listed")
    check(post(f"/api/events/{a}/reject-detection", "muni", json={"reason_code": "shadow", "note": ""}).status_code == 409,
          "cannot reject twice")
    check(post(f"/api/events/{a}/assign", "muni", json={"vendor": "vendor1"}).status_code == 409,
          "cannot assign a rejected detection")
    h = db.rows("SELECT * FROM event_history WHERE event_id=? ORDER BY id", (a,))[-1]
    check(h["action"] == "reject_detection" and h["from_status"] == "new" and h["to_status"] == "rejected"
          and h["actor"] == "municipal" and h["reason_code"] == "manhole" and h["at"], "history row has who, when, from, to, why")
    check(raises_db("DELETE FROM events WHERE id=?", (a,)), "database refuses to delete a reviewed pothole")
    check(raises_db("UPDATE event_history SET reason='x' WHERE event_id=?", (a,)), "history cannot be edited")
    check(raises_db("DELETE FROM event_history WHERE event_id=?", (a,)), "history cannot be deleted")
    check(post(f"/api/events/{a}/restore-detection", "muni", json={"reason": ""}).status_code == 400, "restore needs a reason")
    check(post(f"/api/events/{a}/restore-detection", "v1", json={"reason": "mistake"}).status_code == 403, "vendor cannot restore")
    r = post(f"/api/events/{a}/restore-detection", "muni", json={"reason": "Pressed by mistake"})
    check(r.status_code == 200 and ev(a)["status"] == "new", "municipal restores a rejected detection")
    check(actions(a) == ["detected", "reject_detection", "restore_detection"], "history keeps all three steps")

    # reject something a vendor already has: the vendor stays recorded, the job is cancelled
    b = new_event()
    post(f"/api/events/{b}/assign", "muni", json={"vendor": "vendor1"})
    post(f"/api/events/{b}/start", "v1")
    r = post(f"/api/events/{b}/reject-detection", "muni", json={"reason_code": "road_patch", "note": "already patched"})
    check(r.status_code == 200 and ev(b)["status"] == "rejected" and ev(b)["vendor"] == "vendor1",
          "rejecting an assigned pothole keeps the vendor on record")
    check(post(f"/api/events/{b}/start", "v1").status_code == 409, "vendor cannot work on a rejected detection")
    post(f"/api/events/{b}/restore-detection", "muni", json={"reason": "Re-checked, it is real"})
    check(ev(b)["status"] == "in_progress" and ev(b)["vendor"] == "vendor1", "restore returns to the earlier status")

    # ---------------------------------------------------------------- B. rework, then approval
    print("\n-- B. repair, rework, approval")
    c = new_event("Large")
    check(post(f"/api/events/{c}/verify", "v1").status_code == 403, "vendor cannot verify a detection")
    check(post(f"/api/events/{c}/verify", "muni").status_code == 200 and ev(c)["status"] == "verified", "verify detection")
    check(post(f"/api/events/{c}/verify", "muni").status_code == 409, "cannot verify twice")
    check(post(f"/api/events/{c}/assign", "v1", json={"vendor": "vendor1"}).status_code == 403, "vendor cannot assign")
    check(post(f"/api/events/{c}/assign", "muni", json={"vendor": "nobody"}).status_code == 400, "unknown vendor refused")
    check(post(f"/api/events/{c}/assign", "muni", json={"vendor": "vendor1"}).status_code == 200
          and ev(c)["status"] == "assigned" and ev(c)["vendor"] == "vendor1", "assign vendor")
    n_before = len(actions(c))
    post(f"/api/events/{c}/assign", "muni", json={"vendor": "vendor1"})
    check(len(actions(c)) == n_before, "assigning the same vendor again changes and logs nothing")
    check(post(f"/api/events/{c}/start", "v2").status_code == 403, "another vendor cannot start it")
    check(post(f"/api/events/{c}/repair", "v2", files={"photo": ("a.jpg", jpeg())}).status_code == 403,
          "another vendor cannot submit a repair")
    check(post(f"/api/events/{c}/review", "muni", json={"decision": "approve"}).status_code == 409,
          "nothing to approve before a repair is submitted")
    check(post(f"/api/events/{c}/start", "v1").status_code == 200 and ev(c)["status"] == "in_progress", "vendor starts work")
    check(post(f"/api/events/{c}/repair", "v1").status_code == 422, "repair needs a photo")
    check(post(f"/api/events/{c}/repair", "v1", files={"photo": ("a.jpg", b"not an image")}).status_code == 400,
          "repair refuses a file that is not a photo")
    check(post(f"/api/events/{c}/repair", "muni", files={"photo": ("a.jpg", jpeg())}).status_code == 403,
          "municipality cannot submit a repair for the vendor")
    r1 = post(f"/api/events/{c}/repair", "v1", files={"photo": ("a.jpg", jpeg(60))}, data={"note": "Filled with asphalt"})
    check(r1.status_code == 200 and ev(c)["status"] == "submitted", "vendor submits the repair for verification")
    rid1 = r1.json()["repair_id"]
    check(post(f"/api/events/{c}/review", "v1", json={"decision": "approve"}).status_code == 403,
          "vendor cannot approve their own repair")
    check(post(f"/api/events/{c}/assign", "muni", json={"vendor": "vendor2"}).status_code == 409,
          "vendor cannot be changed while a repair awaits verification")
    check(post(f"/api/events/{c}/repair", "v1", files={"photo": ("b.jpg", jpeg())}).status_code == 409,
          "cannot submit twice while waiting")
    check(post(f"/api/events/{c}/review", "muni", json={"decision": "rework", "note": "  "}).status_code == 400,
          "rework needs a reason")
    check(post(f"/api/events/{c}/review", "muni", json={"decision": "maybe"}).status_code == 400, "unknown decision refused")
    r = post(f"/api/events/{c}/review", "muni", json={"decision": "rework", "note": "Edges still loose"})
    e = ev(c)
    check(r.status_code == 200 and e["status"] == "rework" and e["vendor"] == "vendor1" and e["review_note"] == "Edges still loose",
          "municipality requests rework, vendor stays assigned, reason stored")
    tv = client.get(f"/api/events/{c}/trail", headers=H["v1"]).json()
    check(any(h["reason"] == "Edges still loose" for h in tv["history"]), "the assigned vendor can see the rework reason")
    check(client.get(f"/api/repairs/{rid1}/photo", headers=H["v1"]).status_code == 200, "first repair photo readable")
    check(post(f"/api/events/{c}/start", "v1").status_code == 200 and ev(c)["status"] == "in_progress",
          "vendor resumes work after rework")
    r2 = post(f"/api/events/{c}/repair", "v1", files={"photo": ("c.jpg", jpeg(30))}, data={"note": "Redone"})
    rid2 = r2.json()["repair_id"]
    check(rid2 != rid1 and client.get(f"/api/repairs/{rid1}/photo", headers=H["muni"]).status_code == 200
          and client.get(f"/api/repairs/{rid2}/photo", headers=H["muni"]).status_code == 200,
          "second submission is a new record, the first photo is not overwritten")
    check(post(f"/api/events/{c}/review", "muni", json={"decision": "approve", "note": "Good"}).status_code == 200
          and ev(c)["status"] == "repaired" and ev(c)["vendor"] == "vendor1", "approval completes the repair, vendor stays recorded")
    reps = db.rows("SELECT * FROM repairs WHERE event_id=? ORDER BY id", (c,))
    check([r["decision"] for r in reps] == ["rework", "approved"] and reps[0]["decision_note"] == "Edges still loose",
          "both submissions and both decisions are kept")
    check(actions(c) == ["detected", "verify_detection", "assign_vendor", "start_work", "submit_repair", "request_rework",
                         "start_work", "submit_repair", "approve_repair"], "full history in order")
    check(post(f"/api/events/{c}/review", "muni", json={"decision": "approve"}).status_code == 409, "cannot approve twice")
    check(post(f"/api/events/{c}/reject-detection", "muni", json={"reason_code": "shadow", "note": ""}).status_code == 409,
          "a completed repair cannot be 'rejected' (reopen it instead)")

    # ---------------------------------------------------------------- C. reopen a completed repair
    print("\n-- C. reopen a completed repair")
    check(post(f"/api/events/{c}/reopen", "muni", json={"reason": ""}).status_code == 400, "reopen needs a reason")
    check(post(f"/api/events/{c}/reopen", "v1", json={"reason": "x y z"}).status_code == 403, "vendor cannot reopen")
    check(post(f"/api/events/{c}/reopen", "user", json={"reason": "x y z"}).status_code == 403, "user cannot reopen")
    check(post(f"/api/events/{a}/reopen", "muni", json={"reason": "not completed"}).status_code == 409,
          "only a completed repair can be reopened")
    r = post(f"/api/events/{c}/reopen", "muni", json={"reason": "Pothole is back after the rain"})
    e = ev(c)
    check(r.status_code == 200 and e["status"] == "rework" and e["cycle"] == 2 and e["vendor"] == "vendor1",
          "reopen starts repair cycle 2, vendor kept")
    reps = db.rows("SELECT * FROM repairs WHERE event_id=? ORDER BY id", (c,))
    check(len(reps) == 2 and reps[1]["decision"] == "approved" and reps[1]["photo"], "earlier approval and photo are untouched")
    r3 = post(f"/api/events/{c}/repair", "v1", files={"photo": ("d.jpg", jpeg(90))}, data={"note": "Second visit"})
    check(r3.status_code == 200 and db.one("SELECT cycle FROM repairs WHERE id=?", (r3.json()["repair_id"],))["cycle"] == 2,
          "new repair is recorded as cycle 2")
    post(f"/api/events/{c}/review", "muni", json={"decision": "approve"})
    check(ev(c)["status"] == "repaired" and actions(c).count("approve_repair") == 2 and "reopen_repair" in actions(c),
          "completed again; both approvals are in the history")

    # ---------------------------------------------------------------- D. who can see what
    print("\n-- D. visibility")
    d = new_event()
    post(f"/api/events/{d}/assign", "muni", json={"vendor": "vendor2"})
    check(client.get(f"/api/events/{d}/trail", headers=H["v1"]).status_code == 404, "another vendor cannot read the history")
    check(client.get(f"/api/events/{d}/trail", headers=H["user2"]).status_code == 404, "another user cannot read the history")
    check(client.get(f"/api/events/{d}/trail", headers=H["user"]).status_code == 200, "survey owner can read the history")
    check(client.get(f"/api/repairs/{rid1}/photo", headers=H["v2"]).status_code == 404, "vendor cannot read others' repair photos")
    check(client.get(f"/api/repairs/{rid1}/photo", headers=H["user2"]).status_code == 404, "other user cannot read repair photos")
    # vendor2 is assigned after vendor1 on the same pothole: vendor2 must not see vendor1's repair evidence
    e2 = new_event()
    post(f"/api/events/{e2}/assign", "muni", json={"vendor": "vendor1"})
    r = post(f"/api/events/{e2}/repair", "v1", files={"photo": ("e.jpg", jpeg())})
    post(f"/api/events/{e2}/review", "muni", json={"decision": "rework", "note": "Not flat"})
    post(f"/api/events/{e2}/assign", "muni", json={"vendor": "vendor2"})
    tv2 = client.get(f"/api/events/{e2}/trail", headers=H["v2"]).json()
    check(not tv2["repairs"] and all(h["vendor"] in (None, "vendor2") for h in tv2["history"]),
          "a newly assigned vendor does not see the previous vendor's evidence")
    check(actions(e2)[-1] == "change_vendor" and ev(e2)["status"] == "assigned", "changing vendor is logged and restarts the job")
    pdfs = [client.get(f"/api/report?survey_id={sid}", headers=H[w]) for w in ("user", "muni", "v1")]
    check(all(p.status_code == 200 and p.content[:4] == b"%PDF" for p in pdfs), "PDF reports build with rejected detections present")

print("\n-- E. upgrading an older database")


def old_db(path, intermediate):
    """The first-version schema, optionally with the columns of the previous (repair review) version."""
    c = sqlite3.connect(path)
    c.executescript("""
    CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, role TEXT);
    CREATE TABLE surveys(id INTEGER PRIMARY KEY, owner TEXT, name TEXT, created_at REAL);
    CREATE TABLE clips(id INTEGER PRIMARY KEY, survey_id INTEGER, ord INTEGER, video_path TEXT, original_name TEXT,
      status TEXT DEFAULT 'queued', progress REAL DEFAULT 0, error TEXT, duration_s REAL, track_json TEXT,
      distance_km REAL, gps_note TEXT, sync_note TEXT, gps_gap_s REAL);
    CREATE TABLE events(id INTEGER PRIMARY KEY, survey_id INTEGER, clip_id INTEGER, t REAL, lat REAL, lon REAL,
      conf REAL, hits INTEGER, area_pct REAL, severity TEXT, status TEXT DEFAULT 'new', vendor TEXT,
      gps_ok INTEGER DEFAULT 1, updated_at REAL);""")
    if intermediate:
        for col in ("repair_note TEXT", "review_note TEXT", "submitted_at REAL", "reviewed_at REAL"):
            c.execute(f"ALTER TABLE events ADD COLUMN {col}")
    rows = [(1, "new", None), (2, "assigned", "vendor1"), (3, "rejected", None), (4, "repaired", "vendor2"),
            (5, "in_progress", "vendor1")]
    for i, st, v in rows:
        c.execute("INSERT INTO events(id,survey_id,clip_id,t,lat,lon,conf,hits,area_pct,severity,status,vendor,updated_at)"
                  " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (i, 1, 1, i * 5.0, 17.0 + i / 1000, 78.0, 0.9, 5, 3.0, "Medium", st, v, 1000.0))
    c.commit()
    c.close()


for label, inter in (("first version", False), ("previous version", True)):
    d = tempfile.mkdtemp(prefix="pw_old_")
    config.DB_PATH = Path(d) / "old.db"
    old_db(config.DB_PATH, inter)
    if inter:                                     # the previous version had approved #4 and kept its photo
        c = sqlite3.connect(config.DB_PATH)
        c.execute("UPDATE events SET submitted_at=900, reviewed_at=950, review_note='ok' WHERE id=4")
        c.commit()
        c.close()
        (config.AFTER / "4.jpg").write_bytes(jpeg())
    db.init()
    after_first = db.rows("SELECT id,status,vendor,lat FROM events ORDER BY id")
    db.init()
    after_second = db.rows("SELECT id,status,vendor,lat FROM events ORDER BY id")
    check(after_first == after_second, f"{label}: running the upgrade twice changes nothing more")
    check(len(after_first) == 5 and [r["vendor"] for r in after_first] == [None, "vendor1", None, "vendor2", "vendor1"]
          and abs(after_first[0]["lat"] - 17.001) < 1e-9, f"{label}: events, vendors and locations kept")
    st4 = next(r for r in after_first if r["id"] == 4)["status"]
    check(st4 == ("repaired" if inter else "submitted"),
          f"{label}: 'repaired' " + ("kept (it had been approved)" if inter else "moved to the review queue (never approved)"))
    n_hist = db.one("SELECT COUNT(*) n FROM event_history WHERE action='baseline'")["n"]
    check(n_hist == 5 and db.one("SELECT COUNT(*) n FROM event_history")["n"] == 5, f"{label}: every pothole got one starting history entry")
    if inter:
        rp = db.rows("SELECT * FROM repairs WHERE event_id=4")
        check(len(rp) == 1 and rp[0]["photo"] == "4.jpg" and rp[0]["decision"] == "approved",
              f"{label}: the old after-photo became a repair record")
    check(db.one("SELECT COUNT(*) n FROM users")["n"] >= 5, f"{label}: demo users present")
    cols = {r["name"] for r in db.rows("SELECT name FROM pragma_table_info('clips')")}
    check({"offset_s", "track_raw_json", "gps_report_json"} <= cols, f"{label}: new clip columns added")

failed = [n for ok, n in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("ALL WORKFLOW CHECKS PASSED")
