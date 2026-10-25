"""Pothole review and repair workflow. This is the only place that changes an event's status.

    new -> verified -> assigned -> in_progress -> submitted -> repaired
                                       ^              |
                                       +--- rework <--+        (a completed repair can also be reopened into rework)

    rejected = the detection was not a real pothole. It is kept (image, place, reason, who, when) and can be restored.

Every change is checked here, in the backend, against RULES, and is written to event_history in the same
transaction as the change itself. History rows can never be updated or deleted (database triggers).
"""
from fastapi import HTTPException

from . import db

# What the interface calls each status. The stored value stays the same, so older data keeps working.
LABEL = {
    "new": "New detection",
    "verified": "Verified detection",
    "assigned": "Assigned",
    "in_progress": "In progress",
    "submitted": "Awaiting verification",
    "rework": "Rework required",
    "repaired": "Completed",
    "rejected": "Rejected detection",
}

REJECT_REASONS = {
    "shadow": "Shadow",
    "manhole": "Manhole or drain cover",
    "road_marking": "Road marking",
    "road_patch": "Road patch or repaired surface",
    "duplicate": "Duplicate detection",
    "other": "Other (explain below)",
}

ACTION_LABEL = {
    "detected": "Detected by the model",
    "baseline": "History starts here (record existed before the audit log)",
    "verify_detection": "Detection verified",
    "reject_detection": "Detection rejected",
    "restore_detection": "Detection restored",
    "assign_vendor": "Vendor assigned",
    "change_vendor": "Vendor changed",
    "start_work": "Work started",
    "submit_repair": "Repair submitted for verification",
    "approve_repair": "Repair approved, completed",
    "request_rework": "Rework requested",
    "reopen_repair": "Completed repair reopened",
    "realign_gps": "GPS alignment changed",
}

# role: who may do it. frm: the statuses it can be done from. to: the status afterwards (None = decided below).
RULES = {
    "verify":  {"roles": ("municipal",), "frm": ("new",), "to": "verified", "log": "verify_detection"},
    "reject":  {"roles": ("municipal",), "frm": ("new", "verified", "assigned", "in_progress", "rework", "submitted"),
                "to": "rejected", "log": "reject_detection"},
    "restore": {"roles": ("municipal",), "frm": ("rejected",), "to": None, "log": "restore_detection"},
    "assign":  {"roles": ("municipal",), "frm": ("new", "verified", "assigned", "in_progress", "rework"),
                "to": "assigned", "log": "assign_vendor"},
    "start":   {"roles": ("vendor",), "frm": ("assigned", "rework"), "to": "in_progress", "log": "start_work"},
    "submit":  {"roles": ("vendor",), "frm": ("assigned", "in_progress", "rework"), "to": "submitted", "log": "submit_repair"},
    "approve": {"roles": ("municipal",), "frm": ("submitted",), "to": "repaired", "log": "approve_repair"},
    "rework":  {"roles": ("municipal",), "frm": ("submitted",), "to": "rework", "log": "request_rework"},
    "reopen":  {"roles": ("municipal",), "frm": ("repaired",), "to": "rework", "log": "reopen_repair"},
}
NEEDS_REASON = {"restore", "rework", "reopen"}

# Where a restored detection goes back to when its history does not say (rejected before the audit log existed).
def _fallback_restore(e):
    return "assigned" if e["vendor"] else "new"


def _err(code, text):
    raise HTTPException(code, text)


def apply(eid, action, user, *, vendor=None, code=None, reason="", photo=None, note=""):
    """Do one action on one pothole, or raise. Returns (event, repair_id or None).

    reason: the municipality's reason (reject, restore, rework, reopen).
    photo / note: the vendor's after-repair photo file name and note (submit).
    """
    rule = RULES[action]
    if user["role"] not in rule["roles"]:
        _err(403, "Your role cannot do this.")
    reason = (reason or "").strip()[:500]
    note = (note or "").strip()[:500]
    if action in NEEDS_REASON and len(reason) < 3:
        _err(400, "A reason is required.")
    if action == "reject":
        if code not in REJECT_REASONS:
            _err(400, "Choose why this is not a pothole.")
        if code == "other" and len(reason) < 3:
            _err(400, "Explain why this is not a pothole.")
    now = db.now()
    repair_id = None
    with db.conn() as c:
        row = c.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
        if not row:
            _err(404, "Pothole not found.")
        e = dict(row)
        if user["role"] == "vendor" and e["vendor"] != user["username"]:
            _err(403, "This pothole is not assigned to you.")
        if e["status"] not in rule["frm"]:
            _err(409, f"This pothole is \"{LABEL.get(e['status'], e['status'])}\", so that action is not possible now.")

        new_status = rule["to"]
        sets = {"updated_at": now}
        log = rule["log"]
        hist = {"reason_code": None, "reason": None, "vendor": e["vendor"], "prev_vendor": None,
                "cycle": e["cycle"] or 1, "repair_id": None}

        if action == "reject":
            sets.update(reject_code=code, reject_note=reason or None, rejected_by=user["username"], rejected_at=now)
            hist.update(reason_code=code, reason=reason or None)

        elif action == "restore":
            last = c.execute("SELECT from_status FROM event_history WHERE event_id=? AND action='reject_detection' "
                             "ORDER BY id DESC LIMIT 1", (eid,)).fetchone()
            new_status = (last["from_status"] if last and last["from_status"] in LABEL and last["from_status"] != "rejected"
                          else _fallback_restore(e))
            hist.update(reason=reason)

        elif action == "assign":
            if not vendor or not c.execute("SELECT 1 FROM users WHERE username=? AND role='vendor'", (vendor,)).fetchone():
                _err(400, "Unknown vendor.")
            if e["vendor"] == vendor and e["status"] in ("assigned", "in_progress", "rework"):
                return e, None                                     # already theirs: nothing changes, nothing is logged
            sets["vendor"] = vendor
            log = "change_vendor" if e["vendor"] else "assign_vendor"
            hist.update(vendor=vendor, prev_vendor=e["vendor"])

        elif action == "submit":
            cur = c.execute("INSERT INTO repairs(event_id,cycle,vendor,submitted_at,note,photo) VALUES(?,?,?,?,?,?)",
                            (eid, e["cycle"] or 1, user["username"], now, note or None, photo))
            repair_id = cur.lastrowid
            sets.update(repair_note=note or None, submitted_at=now, review_note=None)
            hist.update(reason=note or None, repair_id=repair_id)

        elif action in ("approve", "rework"):
            pend = c.execute("SELECT id FROM repairs WHERE event_id=? AND decision IS NULL ORDER BY id DESC LIMIT 1",
                             (eid,)).fetchone()
            if pend:
                repair_id = pend["id"]
                c.execute("UPDATE repairs SET decision=?, decided_by=?, decided_at=?, decision_note=? WHERE id=?",
                          ("approved" if action == "approve" else "rework", user["username"], now,
                           (reason or note or None), repair_id))
            text = reason or note or None
            sets.update(review_note=text, reviewed_at=now, reviewed_by=user["username"])
            hist.update(reason=text, repair_id=repair_id)

        elif action == "reopen":
            sets.update(cycle=(e["cycle"] or 1) + 1, review_note=reason, reviewed_at=now, reviewed_by=user["username"])
            hist.update(reason=reason, cycle=(e["cycle"] or 1) + 1)

        if new_status:
            sets["status"] = new_status
        cols = ", ".join(f"{k}=?" for k in sets)
        cur = c.execute(f"UPDATE events SET {cols} WHERE id=? AND status=?", (*sets.values(), eid, e["status"]))
        if cur.rowcount != 1:
            _err(409, "Someone else changed this pothole a moment ago. Reload and try again.")
        c.execute(
            "INSERT INTO event_history(event_id,at,actor,actor_role,action,from_status,to_status,reason_code,reason,"
            "vendor,prev_vendor,cycle,repair_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (eid, now, user["username"], user["role"], log, e["status"], new_status or e["status"], hist["reason_code"],
             hist["reason"], hist["vendor"], hist["prev_vendor"], hist["cycle"], hist["repair_id"]))
        out = dict(c.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone())
    return out, repair_id


def log_system(eid, action, status, reason=None, vendor=None, cycle=1):
    """History entry that is not a user action (a new detection, a GPS re-alignment)."""
    db.run("INSERT INTO event_history(event_id,at,actor,actor_role,action,from_status,to_status,reason,vendor,cycle)"
           " VALUES(?,?,?,?,?,?,?,?,?,?)", (eid, db.now(), "system", "system", action, None, status, reason, vendor, cycle))


def trail(e, user):
    """The history and repair evidence of one pothole, as the caller is allowed to see it."""
    hist = db.rows("SELECT * FROM event_history WHERE event_id=? ORDER BY id", (e["id"],))
    repairs = db.rows("SELECT * FROM repairs WHERE event_id=? ORDER BY id", (e["id"],))
    if user["role"] == "vendor":
        me = user["username"]
        # A vendor sees their own part of the story, not what other vendors did on the same pothole earlier.
        hist = [{**h, "prev_vendor": h["prev_vendor"] if h["prev_vendor"] == me else None}
                for h in hist if h["vendor"] in (None, me)]
        repairs = [r for r in repairs if r["vendor"] == me]
    for h in hist:
        h["label"] = ACTION_LABEL.get(h["action"], h["action"])
    return {"history": hist, "repairs": repairs}
