"""End-to-end check against a running server:  python tests/e2e.py [http://localhost:8000] [demo_data]"""
import sys
import time
from pathlib import Path

import requests

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
demo = Path(sys.argv[2] if len(sys.argv) > 2 else "demo_data")


def login(u, p):
    r = requests.post(f"{base}/api/login", json={"username": u, "password": p})
    r.raise_for_status()
    return {"Authorization": "Bearer " + r.json()["token"]}


user, user2, muni, v1, v2 = (login("user", "user123"), login("user2", "user123"), login("municipal", "municipal123"),
                             login("vendor1", "vendor123"), login("vendor2", "vendor123"))



def survey(name, video, gpx, sync="simultaneous", offset=None):
    """Two steps like the page: check the files, then start with an explicit choice."""
    sid = requests.post(f"{base}/api/surveys", data={"name": name}, headers=user).json()["id"]
    with open(demo / video, "rb") as v, open(demo / gpx, "rb") as g:
        pre = requests.post(f"{base}/api/surveys/{sid}/clips/stage", files={"video": v, "gps_log": g}, headers=user)
    assert pre.ok, pre.text
    if sync == "clock":
        assert pre.json()["sync"]["default"] == "clock", "clock match not offered"
    r = requests.post(f"{base}/api/clips/{pre.json()['clip_id']}/start", json={"sync": sync, "offset_s": offset}, headers=user)
    assert r.ok, r.text
    for _ in range(180):
        s = next(x for x in requests.get(f"{base}/api/surveys", headers=user).json() if x["id"] == sid)
        if s["status"] != "processing":
            break
        time.sleep(1)
    return sid, r.json(), requests.get(f"{base}/api/surveys/{sid}", headers=user).json()


sid, up, d = survey("Demo run", "demo.mp4", "demo.gpx")
print("upload:", up)
print("clip:", d["clips"][0]["status"], d["clips"][0]["error"], "|", d["clips"][0]["sync_note"])
for e in d["events"]:
    print(f"  E-{e['id']:04d} t={e['t']:5.1f}s {e['severity']:6} conf={e['conf']:.2f} hits={e['hits']} "
          f"area={e['area_pct']:.1f}% at {e['lat']:.5f},{e['lon']:.5f} gps_ok={e['gps_ok']}")

assert d["events"], "no events found"
ev = d["events"]
print("route points:", d["clips"][0]["gps"]["valid_points"], "| distance km:", round(d["clips"][0]["distance_km"], 3))

# ---------- access control ----------
assert requests.get(f"{base}/api/surveys").status_code == 401
assert requests.get(f"{base}/api/surveys/{sid}", headers=user2).status_code == 404, "another user sees the survey"
assert requests.get(f"{base}/api/report?survey_id={sid}", headers=user2).status_code == 404
assert requests.get(f"{base}/api/events/{ev[0]['id']}/snap", headers=user2).status_code == 404
assert requests.get(f"{base}/api/clips/{d['clips'][0]['id']}/video", headers=user2).status_code == 404
assert requests.get(f"{base}/api/surveys/{sid}", headers=v1).status_code == 404, "vendor sees unassigned survey"
assert requests.post(f"{base}/api/events/{ev[0]['id']}/assign", json={"vendor": "vendor1"}, headers=user).status_code == 403
for e in ev[:2]:
    assert requests.post(f"{base}/api/events/{e['id']}/assign", json={"vendor": "vendor1"}, headers=muni).ok
assert requests.post(f"{base}/api/events/{ev[2]['id']}/assign", json={"vendor": "vendor2"}, headers=muni).ok
assert len(requests.get(f"{base}/api/surveys/{sid}", headers=v1).json()["events"]) == 2
assert requests.post(f"{base}/api/events/{ev[0]['id']}/start", headers=v2).status_code == 403
assert requests.post(f"{base}/api/events/{ev[0]['id']}/start", headers=v1).ok
assert requests.post(f"{base}/api/events/{ev[0]['id']}/start", headers=muni).status_code == 403   # only the vendor starts work


# vendor1 owns ev[0], ev[1]; ev[2] belongs to vendor2; ev[3] is unassigned. Regression tests for the leak.
cid = d["clips"][0]["id"]
assert requests.get(f"{base}/api/events/{ev[0]['id']}/snap", headers=v1).status_code == 200
assert requests.get(f"{base}/api/events/{ev[2]['id']}/snap", headers=v1).status_code == 404, "vendor1 reads vendor2's photo"
assert requests.get(f"{base}/api/events/{ev[3]['id']}/snap", headers=v1).status_code == 404, "vendor reads an unassigned photo"
assert requests.get(f"{base}/api/clips/{cid}/video", headers=v1).status_code == 403, "vendor gets the drive video"
assert requests.get(f"{base}/api/clips/{cid}/video?token={v1['Authorization'][7:]}").status_code == 403
vd = requests.get(f"{base}/api/surveys/{sid}", headers=v1).json()
assert vd["clips"] == [] and "track" not in str(vd), "vendor gets the GPS route"
assert {e["id"] for e in vd["events"]} == {ev[0]["id"], ev[1]["id"]}
assert all(x["distance_km"] is None for x in requests.get(f"{base}/api/surveys", headers=v1).json())
assert requests.post(f"{base}/api/events/{ev[3]['id']}/start", headers=v1).status_code == 403
print("access control: OK")

# media + reports
assert requests.get(f"{base}/api/events/{ev[0]['id']}/snap", headers=user).headers["content-type"] == "image/jpeg"
token = user["Authorization"][7:]
rv = requests.get(f"{base}/api/clips/{d['clips'][0]['id']}/video?token={token}", headers={"Range": "bytes=0-99"})
print("video range request:", rv.status_code, rv.headers.get("content-range"))
for role, h in (("user", user), ("municipal", muni), ("vendor1", v1)):
    r = requests.get(f"{base}/api/report?survey_id={sid}", headers=h)
    assert r.status_code == 200 and r.content[:4] == b"%PDF", role
    (demo / f"report_{role}.pdf").write_bytes(r.content)
    print("report", role, len(r.content), "bytes")

# ---------- GPS and timing ----------
# 1. variable frame rate: event times must follow the video's own timestamps, not frame count / fps
_, _, dv = survey("VFR", "demo_vfr.mp4", "demo.gpx")
tv = [round(e["t"], 1) for e in dv["events"]]
print("VFR event times:", tv, "(constant-rate run gave", [round(e["t"], 1) for e in ev], ")")
assert len(tv) == 4 and all(abs(a - b) < 1.0 for a, b in zip(tv, [e["t"] for e in ev])), "VFR times drifted"

# 2. automatic alignment from the video's clock
_, upc, dc = survey("Clock", "demo_clock.mp4", "demo.gpx", sync="clock")
print("auto align:", upc["offset_s"], "|", upc["sync_note"])
assert abs(upc["offset_s"] - (-2.0)) < 0.1, "auto offset wrong"
shift_lat = dc["events"][0]["lat"] - ev[0]["lat"]
assert 0.5e-4 < shift_lat < 2.5e-4, f"event did not move with the offset ({shift_lat})"
assert "clock time" in dc["clips"][0]["sync_note"]
_, upm, dm = survey("Manual", "demo.mp4", "demo.gpx", sync="manual", offset=1.5)
assert upm["offset_s"] == 1.5 and "entered by the user" in upm["sync_note"]

# 3. GPS log shorter than the video: no location for events past it, and a visible warning
_, _, ds = survey("Short GPS", "demo.mp4", "demo_short.gpx")
late = [e for e in ds["events"] if e["t"] > 24]
assert late and all(e["lat"] is None and e["gps_ok"] == 0 for e in late), "late events were pinned to the log end"
assert any(e["lat"] is not None for e in ds["events"])
note = ds["clips"][0]["gps_note"] or ""
print("coverage warning:", note)
assert "outside the GPS track" in note
rs = requests.get(f"{base}/api/report?survey_id={ds['survey']['id']}", headers=muni)
assert rs.status_code == 200 and rs.content[:4] == b"%PDF"
print("ALL CHECKS PASSED")
