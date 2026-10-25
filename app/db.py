"""SQLite storage. One connection per call keeps threads from sharing state.

init() creates missing tables and adds missing columns, so an existing database is upgraded in place and nothing is
reset. Run it twice and the second run changes nothing.
"""
import hashlib
import hmac
import os
import sqlite3
import time
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, role TEXT);
CREATE TABLE IF NOT EXISTS surveys(
  id INTEGER PRIMARY KEY, owner TEXT, name TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS clips(
  id INTEGER PRIMARY KEY, survey_id INTEGER, ord INTEGER, video_path TEXT, original_name TEXT,
  status TEXT DEFAULT 'queued', progress REAL DEFAULT 0, error TEXT,
  duration_s REAL, track_json TEXT, distance_km REAL, gps_note TEXT, sync_note TEXT, gps_gap_s REAL);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, survey_id INTEGER, clip_id INTEGER, t REAL, lat REAL, lon REAL,
  conf REAL, hits INTEGER, area_pct REAL, severity TEXT, status TEXT DEFAULT 'new',
  vendor TEXT, gps_ok INTEGER DEFAULT 1, updated_at REAL);
CREATE TABLE IF NOT EXISTS repairs(
  id INTEGER PRIMARY KEY, event_id INTEGER, cycle INTEGER DEFAULT 1, vendor TEXT, submitted_at REAL, note TEXT,
  photo TEXT, decision TEXT, decided_by TEXT, decided_at REAL, decision_note TEXT);
CREATE TABLE IF NOT EXISTS event_history(
  id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL, at REAL NOT NULL, actor TEXT, actor_role TEXT, action TEXT NOT NULL,
  from_status TEXT, to_status TEXT, reason_code TEXT, reason TEXT, vendor TEXT, prev_vendor TEXT, cycle INTEGER,
  repair_id INTEGER);
CREATE INDEX IF NOT EXISTS idx_history_event ON event_history(event_id, id);
CREATE INDEX IF NOT EXISTS idx_repairs_event ON repairs(event_id, id);
CREATE TRIGGER IF NOT EXISTS history_no_update BEFORE UPDATE ON event_history
  BEGIN SELECT RAISE(ABORT, 'The history can only be added to.'); END;
CREATE TRIGGER IF NOT EXISTS history_no_delete BEFORE DELETE ON event_history
  BEGIN SELECT RAISE(ABORT, 'The history can only be added to.'); END;
CREATE TRIGGER IF NOT EXISTS events_keep_work BEFORE DELETE ON events
  WHEN OLD.status <> 'new' OR EXISTS (SELECT 1 FROM event_history WHERE event_id = OLD.id AND action NOT IN ('detected', 'baseline'))
  BEGIN SELECT RAISE(ABORT, 'A pothole that has been reviewed cannot be deleted.'); END;
"""

# Columns added after the first version. (name, definition)
CLIP_COLUMNS = [
    ("sync_note", "TEXT"), ("gps_gap_s", "REAL"),
    ("created_at", "REAL"), ("gps_abs_start", "REAL"), ("track_raw_json", "TEXT"), ("gps_report_json", "TEXT"),
    ("offset_s", "REAL"), ("sync_mode", "TEXT"), ("video_start_epoch", "REAL"), ("video_duration_s", "REAL"),
    ("gps_coverage", "REAL"), ("fsi_report_json", "TEXT"),
]
EVENT_COLUMNS = [
    ("repair_note", "TEXT"), ("review_note", "TEXT"), ("submitted_at", "REAL"),
    ("reviewed_at", "REAL"), ("reviewed_by", "TEXT"), ("cycle", "INTEGER DEFAULT 1"),
    ("reject_code", "TEXT"), ("reject_note", "TEXT"), ("rejected_by", "TEXT"), ("rejected_at", "REAL"),
    ("gps_reason", "TEXT"),
]


@contextmanager
def conn():
    c = sqlite3.connect(config.DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def hash_pw(pw, salt=None):
    salt = salt or os.urandom(8).hex()
    return salt + "$" + hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 100_000).hex()


def check_pw(pw, stored):
    salt, _, _ = stored.partition("$")
    return hmac.compare_digest(hash_pw(pw, salt), stored)


def _columns(c, table):
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})")}


def _add_columns(c, table, wanted):
    have = _columns(c, table)
    for name, definition in wanted:
        if name not in have:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def init():
    with conn() as c:
        c.executescript(SCHEMA)
        # "repaired" used to mean "the vendor says it is done". Nobody had approved those, so the first upgrade
        # sends them to the review queue. The vendor stays recorded. Runs once: reviewed_at is added just below.
        legacy_repaired = "reviewed_at" not in _columns(c, "events")
        _add_columns(c, "clips", CLIP_COLUMNS)
        _add_columns(c, "events", EVENT_COLUMNS)
        c.execute("UPDATE events SET cycle=1 WHERE cycle IS NULL")
        if legacy_repaired:
            c.execute("UPDATE events SET status='submitted' WHERE status='repaired'")
        _migrate_repairs(c)
        _baseline_history(c)
        for u, p, r in config.DEMO_USERS:
            c.execute("INSERT OR IGNORE INTO users(username,password,role) VALUES(?,?,?)", (u, hash_pw(p), r))


def _migrate_repairs(c):
    """Earlier versions kept one after-photo per pothole (data/after/<id>.jpg). Give each its own repair record."""
    for e in c.execute("SELECT * FROM events WHERE (status IN ('submitted','repaired','rework') OR submitted_at IS NOT NULL) "
                       "AND NOT EXISTS (SELECT 1 FROM repairs r WHERE r.event_id = events.id)").fetchall():
        photo = f"{e['id']}.jpg" if (config.AFTER / f"{e['id']}.jpg").exists() else None
        decision = "approved" if e["status"] == "repaired" else ("rework" if e["status"] == "rework" else None)
        c.execute("INSERT INTO repairs(event_id,cycle,vendor,submitted_at,note,photo,decision,decided_at,decision_note)"
                  " VALUES(?,?,?,?,?,?,?,?,?)",
                  (e["id"], e["cycle"] or 1, e["vendor"], e["submitted_at"], e["repair_note"], photo, decision,
                   e["reviewed_at"] if decision else None, e["review_note"] if decision else None))


def _baseline_history(c):
    """Potholes that existed before the audit log get one starting entry, so every pothole has a history."""
    c.execute(
        "INSERT INTO event_history(event_id,at,actor,actor_role,action,to_status,reason,vendor,cycle) "
        "SELECT id, COALESCE(updated_at, ?), 'system', 'system', 'baseline', status, "
        "'Status when the audit log was introduced', vendor, COALESCE(cycle, 1) FROM events "
        "WHERE NOT EXISTS (SELECT 1 FROM event_history h WHERE h.event_id = events.id)", (time.time(),))


def rows(sql, args=()):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def one(sql, args=()):
    r = rows(sql, args)
    return r[0] if r else None


def run(sql, args=()):
    with conn() as c:
        cur = c.execute(sql, args)
        return cur.lastrowid


def now():
    return time.time()
