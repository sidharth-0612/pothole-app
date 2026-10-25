"""Process one uploaded clip: sample frames, detect, group into events, place them on the route."""
import json
import shutil
import subprocess
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from . import analysis, config, db, detector, gps, runinfo, workflow

_pool = ThreadPoolExecutor(max_workers=1)   # one clip at a time, so the GPU is never shared


def submit(clip_id):
    _pool.submit(_run, clip_id)


def web_copy_path(video_path):
    return Path(video_path).with_name(Path(video_path).stem + "_web.mp4")


def _make_web_copy(src):
    """Browsers cannot play every phone format (HEVC, MOV), so keep a small H.264 copy."""
    if not shutil.which("ffmpeg"):
        return
    dst = web_copy_path(src)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", r"scale=-2:min(720\,ih)",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-movflags", "+faststart", str(dst)],
        check=False, timeout=60 * 60,
    )


def _mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def gps_note(report, coverage, counts):
    """One short paragraph about how well the potholes could be placed. Says nothing when all is well."""
    total = sum(counts.values())
    notes = []
    if coverage < 0.98:
        notes.append(f"The GPS track covers {coverage:.0%} of the video. Check the alignment if that is not what you expect.")
    if counts["outside_track"]:
        notes.append(f"{counts['outside_track']} of {total} potholes are outside the GPS track and have no location.")
    if counts["gap"]:
        notes.append(f"{counts['gap']} of {total} potholes fall in a GPS gap and have no location.")
    if report and report.get("missing_places"):
        notes.append(f"The GPS log has {report['missing_places']} gap(s) totalling {report['missing_s']:.0f} s while moving.")
    return " ".join(notes) or None


def relocate(clip, offset, mode, note):
    """Re-place the potholes of an analysed clip with a different offset. The video is not analysed again."""
    track = gps.shift(json.loads(clip["track_raw_json"]), offset)
    interp = gps.Interpolator(track)
    duration = clip["duration_s"] or clip["video_duration_s"]
    counts = {"located": 0, "outside_track": 0, "gap": 0}
    old = clip["offset_s"] or 0.0
    for e in db.rows("SELECT * FROM events WHERE clip_id=?", (clip["id"],)):
        lat, lon, why = interp.locate(e["t"])
        counts["gap" if why == "gap" else "outside_track" if why else "located"] += 1
        db.run("UPDATE events SET lat=?, lon=?, gps_ok=?, gps_reason=?, updated_at=? WHERE id=?",
               (lat, lon, int(why is None), why, db.now(), e["id"]))
        workflow.log_system(e["id"], "realign_gps", e["status"], f"GPS offset changed from {old:+.1f} s to {offset:+.1f} s",
                            e["vendor"], e["cycle"] or 1)
    coverage = interp.coverage(duration)
    report = json.loads(clip["gps_report_json"] or "null")
    db.run("UPDATE clips SET track_json=?, offset_s=?, sync_mode=?, sync_note=?, gps_coverage=?, gps_note=? WHERE id=?",
           (json.dumps(track), offset, mode, note, coverage, gps_note(report, coverage, counts), clip["id"]))
    print(f"[gps] clip {clip['id']} re-aligned: offset {old:+.1f} -> {offset:+.1f} s, coverage {coverage:.0%}, "
          f"{counts['located']} located, {counts['outside_track']} outside, {counts['gap']} in a gap")
    return {"coverage": round(coverage, 3), **counts}


def _run(clip_id):
    saved = 0
    clip = db.one("SELECT * FROM clips WHERE id=?", (clip_id,))
    try:
        if db.one("SELECT 1 FROM events WHERE clip_id=?", (clip_id,)):
            print(f"[fsi] clip {clip_id} was already analysed: nothing was done, its potholes are kept as they are")
            db.run("UPDATE clips SET status='done', progress=1 WHERE id=? AND status IN ('queued','processing')", (clip_id,))
            return                                 # a repeated request must neither duplicate events nor change the clip's state
        db.run("UPDATE clips SET status='processing', progress=0 WHERE id=?", (clip_id,))
        track = json.loads(clip["track_json"])
        interp = gps.Interpolator(track)
        det = detector.get_detector()

        def progress(idx, total, sampled):
            if total:
                db.run("UPDATE clips SET progress=? WHERE id=?", (min(0.99, idx / total), clip_id))

        res = analysis.analyse(clip["video_path"], det, progress)          # the one shared frame loop (also used by tools/detect_video.py)
        fsi, raw, w, h, duration = res["fsi"], res["raw"], res["w"], res["h"], res["duration"]
        (config.DETS / f"clip_{clip_id}.json").write_text(json.dumps({"w": w, "h": h, "duration": duration, "dets": raw, "fsi_settings": runinfo.settings()}))

        counts = {"located": 0, "outside_track": 0, "gap": 0}
        final = fsi.events()
        funnel = runinfo.run_report(clip["video_path"], res, final, det)         # funnel + build + model + settings + video identity
        sampled = res["sampled"]
        for e in final:
            lat, lon, why = interp.locate(e["t"])   # no position is given outside the track or inside a gap
            counts["gap" if why == "gap" else "outside_track" if why else "located"] += 1
            eid = db.run(
                "INSERT INTO events(survey_id,clip_id,t,lat,lon,conf,hits,area_pct,severity,gps_ok,gps_reason,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (clip["survey_id"], clip_id, e["t"], lat, lon, e["conf"], e["hits"], e["area_pct"],
                 e["severity"], int(why is None), why, db.now()),
            )
            workflow.log_system(eid, "detected", "new")
            saved += 1
            label = f"E-{eid:04d} {e['severity']} {e['conf']:.0%}"
            cv2.imwrite(str(config.SNAPS / f"{eid}.jpg"), detector.annotate(e["frame"], e["box"], label))

        funnel["funnel"]["saved_to_database"] = len(final)
        coverage = interp.coverage(duration)
        report = json.loads(clip["gps_report_json"] or "null")
        db.run("UPDATE clips SET duration_s=?, gps_note=?, gps_coverage=?, fsi_report_json=?, progress=0.99 WHERE id=?",
               (duration, gps_note(report, coverage, counts), coverage, json.dumps(funnel), clip_id))
        f = funnel["funnel"]
        print(f"[fsi] clip {clip_id}: build {funnel['run']['build']}, settings {funnel['run']['settings_id']}, model {funnel['run']['model'].get('id', funnel['run']['model']['name'])}; "
              f"{sampled} frames sampled, {f['candidates']} candidates ({f['roi_rejected']} outside the road area, "
              f"{f['same_frame_duplicates']} duplicate boxes), {f['tracks_before_merge']} groups -> {f['tracks_after_merge']} after joining "
              f"{f['joined_after_gap']}, dropped {f['rejected_too_few_frames']} too few frames / {f['rejected_low_confidence']} low confidence / "
              f"{f['rejected_both']} both, {len(final)} events saved")
        print(f"[gps] clip {clip_id}: sync={clip['sync_mode']} offset={(clip['offset_s'] or 0):+.1f} s, GPS covers {coverage:.0%} of the video; "
              f"{sum(counts.values())} potholes: {counts['located']} located, {counts['outside_track']} outside the track, {counts['gap']} in a gap")
        _make_web_copy(clip["video_path"])
        db.run("UPDATE clips SET status='done', progress=1 WHERE id=?", (clip_id,))
    except Exception as exc:  # shown to the user in the dashboard
        traceback.print_exc()
        msg = str(exc)[:260] or exc.__class__.__name__
        if saved:                                  # never present a half-finished run as a complete one
            msg += f" The analysis stopped part-way: {saved} potholes were saved before the failure and the list is incomplete."
        db.run("UPDATE clips SET status='error', error=? WHERE id=?", (msg[:400], clip_id))


def recover_interrupted():
    """Analyses that were running when the server stopped will never finish. Say so, instead of showing them as 'processing' forever."""
    n = 0
    for c in db.rows("SELECT id FROM clips WHERE status IN ('queued','processing')"):
        saved = db.one("SELECT COUNT(*) n FROM events WHERE clip_id=?", (c["id"],))["n"]
        msg = "The server was restarted while this clip was being analysed, so the analysis did not finish. Upload the clip again."
        if saved:
            msg += f" {saved} potholes had already been saved and the list is incomplete."
        db.run("UPDATE clips SET status='error', error=? WHERE id=?", (msg, c["id"]))
        n += 1
    if n:
        print(f"[startup] {n} interrupted analysis(es) marked as failed")
    return n
