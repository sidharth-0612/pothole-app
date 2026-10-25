"""Pothole survey API. Run with:  uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import json
import os
from datetime import datetime, timezone
import secrets
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, gps, media, pipeline, reports, sync, workflow

TOKENS = {}   # token -> {"username", "role"}. Lost on restart, which is fine for the demo.


@asynccontextmanager
async def lifespan(_app):
    db.init()
    pipeline.recover_interrupted()
    cleanup_staged()
    mp = Path(config.MODEL_PATH)
    from . import runinfo
    print(f"[startup] build={runinfo.build_id()} settings={runinfo.settings_id()} detector={config.DETECTOR} weights={mp.resolve()} (setting: {config.MODEL_PATH}) "
          f"exists={mp.is_file()} cwd={os.getcwd()} root={config.ROOT}")
    if mp.is_file() and config.DETECTOR != "mock":
        print(f"[startup] model {runinfo.model_info()}")
    yield


app = FastAPI(title="Pothole Watch", lifespan=lifespan)


# ---------- auth ----------
def current(request: Request):
    token = request.query_params.get("token")
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:]
    u = TOKENS.get(token or "")
    if not u or u["exp"] < time.time():
        TOKENS.pop(token or "", None)
        raise HTTPException(401, "Please sign in.")
    return u


def need(user, *roles):
    if user["role"] not in roles:
        raise HTTPException(403, "Your role cannot do this.")


# ---------- which model is the website using ----------
@app.get("/api/build")
def build_info():
    """Which code, model and settings this server is running. No login needed, and nothing secret: no paths, no users."""
    from . import runinfo
    m = runinfo.model_info() if config.DETECTOR != "mock" else {"name": "mock detector", "found": True}
    return {"build": runinfo.build_id(), "detector": config.DETECTOR, "model": m, "settings_id": runinfo.settings_id(), "settings": runinfo.settings(),
            "versions": runinfo.versions()}


@app.get("/api/system")
def system_info(u=Depends(current)):
    """The same, plus (municipal role only) where on the server the weights and data live. Does not load the model."""
    need(u, "user", "municipal")
    from . import detector
    info = build_info() | {"model_loaded_now": detector._cached is not None, "conf_threshold": config.CONF_THRESHOLD}
    if u["role"] == "municipal":
        mp = Path(config.MODEL_PATH)
        info |= {"model_path": str(mp.resolve()), "model_path_setting": config.MODEL_PATH, "model_exists": mp.is_file(), "project_root": str(config.ROOT),
                 "data_dir": str(config.DATA), "working_directory": os.getcwd()}
    return info


@app.get("/api/clips/{cid}/run-report")
def run_report(cid: int, u=Depends(current)):
    """How this clip was analysed: build, model, settings, video identity, funnel and event times. For comparing runs."""
    need(u, "user", "municipal")
    c = db.one("SELECT * FROM clips WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404, "Clip not found.")
    get_survey(u, c["survey_id"])
    rep = json.loads(c["fsi_report_json"] or "null")
    if rep is None:
        raise HTTPException(404, "This clip has no processing report (it was analysed before reports existed, or it failed).")
    return rep


class Login(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def login(b: Login):
    row = db.one("SELECT * FROM users WHERE username=?", (b.username,))
    if not row or not db.check_pw(b.password, row["password"]):
        raise HTTPException(401, "Wrong username or password.")
    token = secrets.token_urlsafe(24)
    TOKENS[token] = {"username": row["username"], "role": row["role"], "exp": time.time() + config.TOKEN_HOURS * 3600}
    return {"token": token, "username": row["username"], "role": row["role"]}


@app.get("/api/vendors")
def vendors(u=Depends(current)):
    need(u, "municipal")
    return [r["username"] for r in db.rows("SELECT username FROM users WHERE role='vendor' ORDER BY username")]


# ---------- visibility rules ----------
def survey_visible(u, s):
    if u["role"] == "municipal":
        return True
    if u["role"] == "user":
        return s["owner"] == u["username"]
    return db.one("SELECT 1 FROM events WHERE survey_id=? AND vendor=?", (s["id"], u["username"])) is not None


def events_for(u, survey_id):
    sql, args = "SELECT * FROM events WHERE survey_id=?", [survey_id]
    if u["role"] == "vendor":
        sql, args = sql + " AND vendor=?", args + [u["username"]]
    return db.rows(sql + " ORDER BY t", args)


def get_survey(u, sid):
    s = db.one("SELECT * FROM surveys WHERE id=?", (sid,))
    if not s or not survey_visible(u, s):
        raise HTTPException(404, "Survey not found.")
    return s


# ---------- surveys ----------
@app.get("/api/surveys")
def list_surveys(u=Depends(current)):
    out = []
    for s in db.rows("SELECT * FROM surveys ORDER BY created_at DESC"):
        if not survey_visible(u, s):
            continue
        clips = db.rows("SELECT status, distance_km, duration_s FROM clips WHERE survey_id=? AND status<>'staged'", (s["id"],))
        ev = events_for(u, s["id"])
        active = [e for e in ev if e["status"] != "rejected"]     # rejected detections are kept but not counted
        busy = any(c["status"] in ("queued", "processing") for c in clips)
        out.append({
            **s, "clips": len(clips), "events": len(active), "large": sum(e["severity"] == "Large" for e in active),
            "rejected": len(ev) - len(active), "awaiting": sum(e["status"] == "submitted" for e in ev),
            "distance_km": None if u["role"] == "vendor" else round(sum(c["distance_km"] or 0 for c in clips), 1),
            "status": "processing" if busy else ("error" if any(c["status"] == "error" for c in clips) else "done"),
        })
    return out


@app.post("/api/surveys")
def create_survey(name: str = Form(...), u=Depends(current)):
    need(u, "user")
    sid = db.run("INSERT INTO surveys(owner,name,created_at) VALUES(?,?,?)", (u["username"], name.strip() or "Untitled survey", db.now()))
    return {"id": sid}


def drop_if_empty(survey_id):
    """Delete a survey only if it has no clips and no potholes. Returns True if it was deleted."""
    with db.conn() as con:
        if con.execute("SELECT COUNT(*) FROM clips WHERE survey_id=?", (survey_id,)).fetchone()[0] or \
           con.execute("SELECT COUNT(*) FROM events WHERE survey_id=?", (survey_id,)).fetchone()[0]:
            return False
        return con.execute("DELETE FROM surveys WHERE id=?", (survey_id,)).rowcount == 1


@app.delete("/api/surveys/{sid}")
def delete_empty_survey(sid: int, u=Depends(current)):
    """Remove a survey that was created for an upload that then failed. Refuses (409) if it holds anything."""
    s = get_survey(u, sid)
    need(u, "user")
    if s["owner"] != u["username"]:
        raise HTTPException(404, "Survey not found.")
    if not drop_if_empty(sid):
        raise HTTPException(409, "This survey has data and was not deleted.")
    return {"ok": True}


# ---------- uploading a drive: check the GPS first, then analyse ----------
# 1. stage:  the video and the GPS log arrive, the GPS log is checked, nothing expensive runs. The page shows a preview.
# 2. start:  the person says how the two line up (clock time, same moment, or an offset) and the analysis begins.
#    (or discard: the upload is thrown away.)
def own_clip(u, cid, *statuses):
    need(u, "user")
    c = db.one("SELECT * FROM clips WHERE id=?", (cid,))
    s = db.one("SELECT * FROM surveys WHERE id=?", (c["survey_id"],)) if c else None
    if not c or not s or s["owner"] != u["username"]:
        raise HTTPException(404, "Clip not found.")
    if statuses and c["status"] not in statuses:
        raise HTTPException(409, "This clip is not in the right state for that.")
    return c, s


def discard_clip_files(c):
    for p in (Path(c["video_path"] or ""), pipeline.web_copy_path(c["video_path"] or "x.mp4")):
        if p.name and p.is_file():
            p.unlink(missing_ok=True)


def cleanup_staged():
    """Uploads that were checked but never started are removed after a few hours."""
    for c in db.rows("SELECT * FROM clips WHERE status='staged' AND created_at < ?", (db.now() - config.STAGE_KEEP_S,)):
        discard_clip_files(c)
        db.run("DELETE FROM clips WHERE id=?", (c["id"],))
        drop_if_empty(c["survey_id"])
    for sv in db.rows("SELECT id FROM surveys WHERE created_at < ? AND id NOT IN (SELECT survey_id FROM clips)", (db.now() - config.STAGE_KEEP_S,)):
        drop_if_empty(sv["id"])


def sync_inputs(c):
    """What sync.py needs to know about a clip's GPS log and video, from what was stored when it was checked."""
    rep = json.loads(c["gps_report_json"])
    dur = c["duration_s"] or c["video_duration_s"]
    return ({"duration_s": rep["duration_s"], "start_epoch": rep["start_epoch"], "clock_ok": rep["clock_ok"]},
            {"duration_s": dur, "start_epoch": c["video_start_epoch"]}, rep)


def _gps_times(c, rep):
    """Clock times of the first and last GPS fix as text (UTC), or nothing when the log has no real clock."""
    a = c["gps_abs_start"]
    if not a or not rep.get("clock_ok"):
        return {"start_text": None, "end_text": None}
    f = lambda e: gps.utc_from_epoch(e).strftime("%Y-%m-%d %H:%M:%S UTC")
    return {"start_text": f(a), "end_text": f(a + (rep.get("duration_s") or 0))}


def stage_preview(c):
    gps_in, vid_in, rep = sync_inputs(c)
    warnings = list(rep["warnings"])
    gd, vd = gps_in["duration_s"], vid_in["duration_s"]
    if vd and gd < 0.5 * vd:
        warnings.append(f"The GPS track ({gps.fmt_s(gd)}) is much shorter than the video ({gps.fmt_s(vd)}). "
                        "Most potholes will have no location.")
    video = rep.get("video") or {}
    if video.get("note"):
        warnings.append(video["note"])
    raw = json.loads(c["track_raw_json"])
    return {
        "clip_id": c["id"], "video_name": c["original_name"],
        "video": {"duration_s": vd, "start_epoch": c["video_start_epoch"], "start_text": video.get("start_text"),
                  "start_source": video.get("start_source")},
        "gps": {k: v for k, v in rep.items() if k not in ("video", "warnings")} | {"segments": gps.route_segments(raw)} | _gps_times(c, rep),
        "sync": sync.options(gps_in, vid_in), "warnings": warnings,
    }


@app.post("/api/surveys/{sid}/clips/stage")
def stage_clip(sid: int, video: UploadFile = File(...), gps_log: UploadFile = File(...), u=Depends(current)):
    """Receive a video and its GPS log and check the log. Nothing is analysed yet."""
    need(u, "user")
    s = get_survey(u, sid)
    cleanup_staged()
    try:
        track, abs_start, report = gps.read_log(gps_log.file.read(gps.MAX_FILE_BYTES + 1), gps_log.filename or "")
    except gps.GpsError as exc:                      # checked before the video is even saved
        raise HTTPException(422, f"GPS file: {exc}")
    ext = Path(video.filename or "clip.mp4").suffix.lower() or ".mp4"
    dest = config.UPLOADS / f"s{s['id']}_{secrets.token_hex(4)}{ext}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(video.file, f, 1024 * 1024)
    info = media.probe(dest)
    if not info["duration_s"]:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "The video could not be read. Use a normal MP4 or MOV recorded by a phone.")
    report["video"] = info
    cid = db.run(
        "INSERT INTO clips(survey_id,ord,video_path,original_name,status,track_json,track_raw_json,gps_abs_start,"
        "gps_report_json,video_start_epoch,video_duration_s,distance_km,gps_gap_s,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, 0, str(dest), video.filename, "staged", "[]", json.dumps(track), abs_start, json.dumps(report),
         info["start_epoch"], info["duration_s"], report["distance_km"], gps.max_gap_s(track), db.now()))
    print(f"[gps] clip {cid} checked: {report['valid_points']} points, {report['duration_s']:.0f} s, "
          f"{len(report['warnings'])} warning(s); video {info['duration_s']:.0f} s, "
          f"video time {'read from ' + info['start_source'] if info['start_source'] else 'not found'}")
    return stage_preview(db.one("SELECT * FROM clips WHERE id=?", (cid,)))


class Start(BaseModel):
    sync: str                      # clock | clock_tz | clock_end | simultaneous | manual
    offset_s: float | None = None  # only for "manual": the GPS log starts this many seconds after the video starts


@app.post("/api/clips/{cid}/start")
def start_clip(cid: int, b: Start, u=Depends(current)):
    """Say how the GPS log lines up with the video, then begin the analysis."""
    c, s = own_clip(u, cid, "staged")
    gps_in, vid_in, rep = sync_inputs(c)
    try:
        offset, mode, note, covers = sync.resolve(b.sync, b.offset_s, gps_in, vid_in)
    except sync.SyncError as exc:
        raise HTTPException(409, str(exc))
    track = gps.shift(json.loads(c["track_raw_json"]), offset)
    with db.conn() as con:
        n = con.execute("SELECT COALESCE(MAX(ord), 0) + 1 FROM clips WHERE survey_id=? AND status<>'staged'", (c["survey_id"],)).fetchone()[0]
        cur = con.execute(
            "UPDATE clips SET status='queued', ord=?, track_json=?, offset_s=?, sync_mode=?, sync_note=? WHERE id=? AND status='staged'",
            (n, json.dumps(track), offset, mode, note, cid))
        if cur.rowcount != 1:
            raise HTTPException(409, "This clip has already been started.")
    print(f"[gps] clip {cid} started: sync={mode} offset={offset:+.1f} s" + (f", track covers {covers:.0%} of the video" if covers is not None else ""))
    pipeline.submit(cid)
    return {"clip_id": cid, "offset_s": round(offset, 2), "sync_mode": mode, "sync_note": note,
            "covers": None if covers is None else round(covers, 3)}


@app.delete("/api/clips/{cid}")
def discard_clip(cid: int, u=Depends(current)):
    """Throw away an upload that was checked but not started."""
    c, _ = own_clip(u, cid, "staged")
    discard_clip_files(c)
    db.run("DELETE FROM clips WHERE id=? AND status='staged'", (cid,))
    # A survey that was created only for this upload (no clips of any kind, so no potholes) is removed with it.
    # A survey that has any clip, and therefore may have data, is never touched.
    survey_removed = drop_if_empty(c["survey_id"])
    print(f"[gps] clip {cid} upload cancelled and its files removed" + ("; the empty survey was removed too" if survey_removed else ""))
    return {"ok": True, "survey_removed": survey_removed}


@app.post("/api/surveys/{sid}/clips")
def add_clip(sid: int, video: UploadFile = File(...), gps_log: UploadFile = File(...),
             offset_s: str = Form(""), sync_choice: str = Form(""), u=Depends(current)):
    """Check and start in one request (for scripts and tests). The website uses stage, then start.

    With nothing else given the files are matched by clock time, and the request is refused if the clocks do not
    plausibly match. An offset_s (seconds the GPS log starts AFTER the video starts) means "manual".
    """
    try:
        manual = float(offset_s) if offset_s.strip() else None
    except ValueError:
        raise HTTPException(422, "The offset must be a number of seconds.")
    staged = stage_clip(sid, video, gps_log, u)
    choice = sync_choice or ("manual" if manual is not None else "clock")
    try:
        return start_clip(staged["clip_id"], Start(sync=choice, offset_s=manual), u)
    except HTTPException:
        discard_clip(staged["clip_id"], u)
        raise


class Realign(BaseModel):
    sync: str
    offset_s: float | None = None


@app.post("/api/clips/{cid}/realign")
def realign_clip(cid: int, b: Realign, u=Depends(current)):
    """Change how an analysed clip lines up with its GPS log. Only the positions change; the video is not analysed again."""
    c, _ = own_clip(u, cid, "done")
    if not c["track_raw_json"] or not c["gps_report_json"]:
        raise HTTPException(409, "This clip was uploaded before re-aligning was possible. Upload it again to use another offset.")
    gps_in, vid_in, rep = sync_inputs(c)
    try:
        offset, mode, note, _ = sync.resolve(b.sync, b.offset_s, gps_in, vid_in)
    except sync.SyncError as exc:
        raise HTTPException(409, str(exc))
    summary = pipeline.relocate(c, offset, mode, note)
    return {"offset_s": round(offset, 2), "sync_note": note, **summary}


@app.get("/api/surveys/{sid}")
def survey_detail(sid: int, u=Depends(current)):
    s = get_survey(u, sid)
    if u["role"] == "vendor":      # vendors get their own potholes only: no route, no video, no other locations
        return {"survey": {"id": s["id"], "name": s["name"]}, "clips": [], "events": events_for(u, sid)}
    clips = db.rows("SELECT * FROM clips WHERE survey_id=? AND status<>'staged' ORDER BY ord", (sid,))
    events = events_for(u, sid)
    for c in clips:
        # The processing funnel. The last steps are counted now, from what the API really returns, not from what was
        # remembered when the clip was analysed, so the numbers on the page cannot drift from the saved events.
        rep = json.loads(c.pop("fsi_report_json", None) or "null")
        mine = [e for e in events if e["clip_id"] == c["id"]]
        c["fsi"] = None if rep is None else {**rep["funnel"], "run": rep["run"], "saved_now": db.one("SELECT COUNT(*) n FROM events WHERE clip_id=?", (c["id"],))["n"],
                                              "returned_by_api": len(mine), "rejected_by_reviewer": sum(1 for e in mine if e["status"] == "rejected"),
                                              "with_map_position": sum(1 for e in mine if e["lat"] is not None)}
        track = json.loads(c.pop("track_json") or "[]")
        c["segments"] = gps.route_segments(track) if track else []        # the route in pieces: nothing is drawn across a gap
        c["blind"] = gps.Interpolator(track).blind_intervals() if track else []
        c["track_t"] = [track[0][0], track[-1][0]] if track else None
        rep = json.loads(c.pop("gps_report_json") or "null")
        c["gps"] = None if not rep else {k: rep.get(k) for k in ("valid_points", "duration_s", "distance_km", "gap_count",
                                                                    "missing_s", "jumps", "warnings")}
        c["can_realign"] = bool(c.pop("track_raw_json", None)) and u["role"] == "user"
        for k in ("video_path", "video_start_epoch"):
            c.pop(k, None)
    return {"survey": s, "clips": clips, "events": events}


# ---------- media ----------
@app.get("/api/clips/{cid}/video")
def clip_video(cid: int, u=Depends(current)):
    need(u, "user", "municipal")      # vendors never get the full drive video
    c = db.one("SELECT * FROM clips WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404)
    get_survey(u, c["survey_id"])
    web = pipeline.web_copy_path(c["video_path"])
    p = web if web.exists() else Path(c["video_path"])
    return FileResponse(p, media_type="video/mp4")   # Starlette serves HTTP Range, so seeking works


@app.get("/api/events/{eid}/snap")
def event_snap(eid: int, u=Depends(current)):
    e = db.one("SELECT * FROM events WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404)
    if u["role"] == "vendor":
        if e["vendor"] != u["username"]:   # a vendor sees only the potholes assigned to them
            raise HTTPException(404)
    else:
        get_survey(u, e["survey_id"])
    p = config.SNAPS / f"{eid}.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


# ---------- work flow ----------
# Every rule (who may do what, from which status) lives in app/workflow.py and is enforced there.
MAX_PHOTO = 10 * 1024 * 1024


class Assign(BaseModel):
    vendor: str


class Reject(BaseModel):
    reason_code: str
    note: str = ""


class Reason(BaseModel):
    reason: str = ""


class Review(BaseModel):
    decision: str            # "approve" or "rework"
    note: str = ""


def event_for_read(u, eid):
    """The event, if this caller may see it at all (the same rule as the snapshot)."""
    e = db.one("SELECT * FROM events WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404, "Pothole not found.")
    if u["role"] == "vendor":
        if e["vendor"] != u["username"]:
            raise HTTPException(404, "Pothole not found.")
    else:
        get_survey(u, e["survey_id"])
    return e


@app.get("/api/workflow")
def workflow_info(u=Depends(current)):
    return {"labels": workflow.LABEL, "reject_reasons": workflow.REJECT_REASONS}


@app.post("/api/events/{eid}/verify")
def verify_detection(eid: int, u=Depends(current)):
    return {"event": workflow.apply(eid, "verify", u)[0]}


@app.post("/api/events/{eid}/reject-detection")
def reject_detection(eid: int, b: Reject, u=Depends(current)):
    return {"event": workflow.apply(eid, "reject", u, code=b.reason_code, reason=b.note)[0]}


@app.post("/api/events/{eid}/restore-detection")
def restore_detection(eid: int, b: Reason, u=Depends(current)):
    return {"event": workflow.apply(eid, "restore", u, reason=b.reason)[0]}


@app.post("/api/events/{eid}/assign")
def assign(eid: int, b: Assign, u=Depends(current)):
    return {"event": workflow.apply(eid, "assign", u, vendor=b.vendor)[0]}


@app.post("/api/events/{eid}/start")
def start_work(eid: int, u=Depends(current)):
    return {"event": workflow.apply(eid, "start", u)[0]}


@app.post("/api/events/{eid}/repair")
async def submit_repair(eid: int, photo: UploadFile = File(...), note: str = Form(""), u=Depends(current)):
    """The vendor says the work is done and attaches an after-repair photo. The municipality still has to approve it."""
    need(u, "vendor")
    raw = await photo.read(MAX_PHOTO + 1)
    if len(raw) > MAX_PHOTO:
        raise HTTPException(413, "The photo is larger than 10 MB.")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)   # also proves it is really an image
    if img is None:
        raise HTTPException(400, "That file is not a photo. Use a JPG or PNG.")
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        f = 1600 / max(h, w)
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    name = f"{eid}_{secrets.token_hex(4)}.jpg"          # one file per submission: earlier evidence is never overwritten
    path = config.AFTER / name
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    try:
        e, rid = workflow.apply(eid, "submit", u, photo=name, note=note)
    except Exception:
        path.unlink(missing_ok=True)                    # refused (wrong status, not your pothole): keep nothing
        raise
    return {"event": e, "repair_id": rid}


@app.post("/api/events/{eid}/review")
def review_repair(eid: int, b: Review, u=Depends(current)):
    if b.decision == "approve":
        return {"event": workflow.apply(eid, "approve", u, reason=b.note)[0]}
    if b.decision == "rework":
        return {"event": workflow.apply(eid, "rework", u, reason=b.note)[0]}
    raise HTTPException(400, "Decision must be approve or rework.")


@app.post("/api/events/{eid}/reopen")
def reopen_repair(eid: int, b: Reason, u=Depends(current)):
    return {"event": workflow.apply(eid, "reopen", u, reason=b.reason)[0]}


@app.get("/api/events/{eid}/trail")
def event_trail(eid: int, u=Depends(current)):
    return workflow.trail(event_for_read(u, eid), u)


@app.get("/api/repairs/{rid}/photo")
def repair_photo(rid: int, u=Depends(current)):
    r = db.one("SELECT * FROM repairs WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    event_for_read(u, r["event_id"])
    if u["role"] == "vendor" and r["vendor"] != u["username"]:
        raise HTTPException(404)
    p = config.AFTER / (r["photo"] or "missing")
    if not r["photo"] or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


# ---------- reports ----------
@app.get("/api/report")
def report(survey_id: int | None = None, u=Depends(current)):
    """One survey, or every survey the caller can see (municipal and vendor)."""
    if survey_id is not None:
        surveys = [get_survey(u, survey_id)]
    else:
        surveys = [s for s in db.rows("SELECT * FROM surveys ORDER BY created_at DESC") if survey_visible(u, s)]
    clips, events = [], []
    for s in surveys:
        if u["role"] != "vendor":
            clips += db.rows("SELECT * FROM clips WHERE survey_id=? AND status<>'staged' ORDER BY ord", (s["id"],))
        events += events_for(u, s["id"])
    pdf = reports.build(u["role"], u["username"], surveys, clips, events)
    name = f"pothole-{u['role']}-report.pdf"
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{name}"'})


app.mount("/", StaticFiles(directory=config.ROOT / "static", html=True), name="static")
