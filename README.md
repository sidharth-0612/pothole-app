# Pothole Watch

A low-cost, smartphone-based road inspection and repair-tracking prototype. You upload a drive (video + GPS log).
The app finds candidate potholes with a trained YOLO11s model, groups repeat sightings into events (FSI), places
each event on the route from the GPS track, and shows the route on a real map with the video beside it. It then keeps
the evidence and history of each repair, and makes PDF reports for three roles: User, Municipal, Vendor.

It is a prototype for demonstrating one connected workflow (detect, locate, prioritise, repair, verify). It is not a
replacement for existing road-maintenance or contractor systems, and its severity values are estimates.

Not live tracking. Everything happens after the upload.

## Run it (VS Code terminal)

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

Install FFmpeg (it includes ffprobe) and make sure `ffmpeg -version` works in the terminal. It is used to read
the video's recording time and to make a browser-friendly copy. Without it, phone videos in HEVC/MOV may not play
in the browser and automatic sync is unavailable.

Copy your trained weights to `weights/v7.pt`, then run `run.bat` (Windows) or `./run.sh`.
The first line printed should be `[detector] weights=weights/v7.pt imgsz=...`. If you see that, the real model is
running, not the mock. Open http://localhost:8000. Map tiles come from OpenStreetMap, so the laptop needs internet.

**From a phone:** join the laptop's Wi-Fi, find the laptop's IP address, open `http://<that-ip>:8000`, sign in as
User and upload a video from the gallery. Keep this on your own network. Do not put it on the public internet.

## Accounts (demo only)

| Role | Username | Password | Can do |
|---|---|---|---|
| User | user, user2 | user123 | Upload drives, see only their own surveys, survey report |
| Municipal | municipal | municipal123 | See all surveys, verify or reject detections, assign vendors, approve repairs or request rework, reopen completed repairs, priority report |
| Vendor | vendor1, vendor2 | vendor123 | See only the potholes assigned to them (photo, location, status), work order |

**Vendors never receive the drive video or the GPS route.** They get the photo and location of their own
assigned potholes only. This is enforced on the server and covered by tests in `tests/e2e.py`.

Passwords are stored as salted hashes and sign-in tokens expire after 12 hours, but this is still demo-grade security.

## Review and repair workflow

| Status shown | What it means |
|---|---|
| New detection | The model found it. Nobody has looked yet. |
| Verified detection | The municipality agrees it looks like a real pothole. |
| Assigned | A vendor has the job. |
| In progress | The vendor has started. |
| Awaiting verification | The vendor submitted an after-repair photo. The municipality has to decide. |
| Rework required | The municipality sent it back (or reopened it) with a reason. The vendor stays assigned. |
| Completed | The municipality approved the repair. The vendor stays on record. |
| Rejected detection | The municipality decided it is not a pothole (shadow, manhole, road marking, road patch, duplicate, other). |

Three different actions, kept apart on purpose:

- **Reject detection** is for a false positive. It needs a reason. The record, image, location and reason are kept and
  the detection is not counted as a repair. It can be restored (with a reason).
- **Request rework** is for a repair that is not good enough. It needs a reason that the vendor can see. The vendor
  submits new photos, the earlier ones stay.
- **Reopen repair** is for a pothole that comes back after approval. It needs a reason, starts a new repair round,
  and keeps the earlier completion and approval in the history.

Every change is checked on the server (who may do it, from which status) and written to an append-only history
(who, when, from, to, reason). The database refuses to edit or delete history, or to delete a pothole that has been
reviewed. An existing database is upgraded in place the first time the server starts; nothing is reset. Potholes that
a vendor had marked "repaired" before this version go to "Awaiting verification", because nobody had approved them.
Back up `data/pothole.db` before upgrading if the data matters.

## GPS log and sync

Formats: GPX, CSV or JSON with latitude and longitude, and a time for every point (ISO time, epoch seconds or
epoch milliseconds, or seconds from the start). One point per second is ideal.

How the log is lined up with the video:
1. **Automatic** (leave the offset empty): if the log has real clock times and the video file has a recording time,
   the app uses the difference. It shows what it did under the video ("GPS log starts 2.0 s before the video
   starts"). It does not trust a difference above 3 minutes.
2. **Manual**: type the offset in seconds. Positive means the GPS log started after the video did.
3. If neither works, it assumes both started together and says so.

The app cannot know whether the clocks on the phone were right, and some phones write the video's creation
time at the end of the recording instead of the start. **Check sync once on a real recording:** while the video
plays, the yellow ring on the map should be at the same place as the car. Pick a landmark that is easy to see
(a junction or flyover), compare the video time it appears with the time the ring passes it, and enter the
difference as the offset if they disagree.

Warnings you may see under the video:
- *The GPS log covers 52% of the video.* The log is shorter than the video or shifted. Events outside the log
  get **no location** and are not drawn on the map. They are never pinned to the end of the route.
- *The GPS log has a gap.* Positions inside a gap of more than 10 s are straight-line estimates.

Long drives (Hyderabad to Warangal): upload clips of 5 to 10 minutes into one survey. To add a clip to a survey you
already created, open it, leave the name empty, and upload. The route joins all clips.

## Video timing

Event times come from each frame's own presentation timestamp, and frames are picked by time, so
variable-frame-rate phone videos stay aligned with the video player. `tests/e2e.py` includes a video with 40% of
its frames removed to check this. Check one real long clip yourself: seek to an event and confirm the pothole is on screen.

## Model settings

`IMGSZ`: if empty, the app uses the size stored in your weights (the size v7 was trained at) and falls back to 640.
The chosen size is printed at start-up. To compare sizes on your own footage:

```
python tools/bench_imgsz.py weights/v7.pt my_drive.mp4 640 960 --frames 150 --save
```

It prints detections, frames with a detection, milliseconds per frame and peak GPU memory for each size, and with
`--save` writes the annotated frames to `bench_640/` and `bench_960/` so you can look at them. More detections is not
automatically better. Set the winner with `IMGSZ=960` before running.

## Tuning event grouping on real footage

FSI groups repeat sightings. It does not decide whether something is truly a pothole. Shadows, puddles, patches and
manholes are still the model's job.

1. Upload a real clip. Every detection is saved to `data/dets/clip_<id>.json`.
2. Watch the video and write the time (seconds) of each real pothole, one per line, in `truth.csv`.
3. `python tools/regroup.py data/dets/clip_1.json truth.csv`

It tries many `MIN_HITS`, `MAX_GAP_S`, `MERGE_GAP_S` and `MIN_EVENT_CONF` values without running YOLO again and prints real potholes
found, false alarms and misses for each. Put the best values in the environment before starting the app. If false
alarms stay high at every setting, the cause is the model, not the grouping.

Defaults (`app/config.py`, the file is the truth): `SAMPLE_FPS` 5, `CONF_THRESHOLD` 0.40, `ROI_TOP` 0.35, `MIN_HITS` 3, `MAX_GAP_S` 0.6, `MATCH_CENTER` 0.15, `MERGE_GAP_S` 2.0 (joins a pothole the model lost and found again), `MIN_EVENT_CONF` 0.70 (a group needs at least one sighting this confident), `MERGE_FORWARD_ONLY` off.

One object counted twice, or a manhole counted at all, are different problems. Grouping fixes the first. A manhole or shadow the model calls a pothole is a model mistake: reject it in the Municipal view, and for the next training round add such frames as background images.
The synthetic test video is too easy to tune on. Do not rely on it.

## Severity

Large above 5% of the frame, Medium above 2%, taken from the largest box seen for that pothole. This is an initial
estimate from the box area, not a measured depth or size. It depends on camera height and angle. The app and the
reports label it as an estimate.

## Tests

`python tests/test_workflow.py` checks the review and repair workflow, permissions, history and the database upgrade. It
needs no server, video or model.


```
python tests/make_demo.py demo_data
DETECTOR=mock ./run.sh                                   (one terminal)
python tests/e2e.py http://localhost:8000 demo_data      (another terminal)
```

Covers: sign-in rules, a user not seeing another user's survey, vendors blocked from other potholes' photos,
the drive video and the GPS route, variable-frame-rate timing, automatic and manual sync, a GPS log shorter than the
video, and all three PDF reports. The mock detector finds dark boxes in a synthetic video. It tests the plumbing,
not accuracy.

## Not yet verified (do these on your machine)

1. Run with the real weights and confirm the start-up line shows your weights and the expected `imgsz`.
2. Record one short drive with the video and a GPS track started together, upload it, and check: the number of events
   against the potholes you can see, the position of the yellow ring against the road, video seeking from a pothole,
   and all three reports.
3. Fix anything that fails before adding features.


## Run the model on a video without the website

    python tools/detect_video.py --video C:\path\to\IMG_5594.MOV

It calls the same frame loop (`app/analysis.py`), grouping (`app/fsi.py`) and settings (`app/config.py`) as the website, so the same video, weights and
settings give the same counts. Writes `<name>_detected.mp4` (only real potholes boxed, numbered like the CSV), `<name>_potholes.csv`, a photo per pothole and
`<name>_run.json`. Frames are chosen by time (`SAMPLE_FPS`, 5 per second), exactly as on the website. The old `--stride` option is gone: it analysed
different frames from the website, so the counts differed. Settings such as `CONF_THRESHOLD`, `MIN_EVENT_CONF` and `ROI_TOP` are in `app/config.py` and
can be set with environment variables, for example `set MIN_EVENT_CONF=0.6` before starting.

## Local run and website give different counts?

1. On the computer running the website, open `http://localhost:8000/api/build` (or the hosted address plus `/api/build`). Do the same on the machine where you
   run VS Code, with `python -c "from app import runinfo; print(runinfo.build_id(), runinfo.settings_id())"`. Different **build** = different code
   (an old copy is running). Different **settings** = different environment variables. Also compare the model name and id.
2. Run the video locally: `python tools/detect_video.py --video my.mp4` (writes `my_run.json`).
3. Upload the same video to the website. Under the clip's **Processing details**, click **Download run report**.
4. `python tools/compare_runs.py my_run.json downloaded_report.json` prints every stage side by side and names the first one that differs.

## GPS checking and alignment

Upload is two steps. **Check GPS track** validates the file and shows the route, gaps, warnings and the ways the GPS can line up with the video. Nothing is analysed until you press **Start analysis**. Offset = when the GPS log started, counted from the start of the video (positive: GPS started after the video; GPS time = video time - offset). A clock match is preselected only when both files carry a plausible recording time and the track covers at least 90% of the video; otherwise you must choose "started together" or enter an offset. Potholes in a GPS gap or outside the track are kept but have no map position. Run `python tests/test_gps.py` (synthetic coordinates only).


## Why is the pothole count what it is? (Processing details)

Open a survey, then **Processing details** under the GPS card of a clip. It shows, for that clip, how many boxes the model produced, how many were left out
(above the road area, duplicates), how many groups were followed, how many were joined after a gap, how many groups were dropped and **why**
(too few frames / never confident enough), and how many events were saved, returned to the page and have a map position. The last three are counted live
from the database and the API.

If the count is lower than expected, read it top to bottom: a low "candidate boxes" number means the model is not finding the potholes (grouping cannot fix that;
detections weaker than `CONF_THRESHOLD` are never seen); a high "dropped" number means a rule removed real groups.

Offline: `python tools/regroup.py data/dets/clip_<id>.json` prints the same stages for any settings without running YOLO; with a `truth.csv` of the times
of real potholes it also compares settings. `python tools/fsi_synthetic.py` shows what each rule does on made-up potholes (mechanisms only, not accuracy).

`MERGE_FORWARD_ONLY=1` stops a pothole that reappears higher or smaller from being joined to the previous one (two potholes one after the other in the
same lane are otherwise counted as one). It is off until a truth file from real footage supports it.

Tests: `python tests/test_fsi.py` (grouping and funnel), `python tests/test_fsi_pipeline.py` (upload flow, saved vs returned events).
