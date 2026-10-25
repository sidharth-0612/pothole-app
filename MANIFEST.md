# pothole-app-fsi-final-patch: manifest

Copy the CONTENTS of this folder over `C:\Users\kr730\pothole-app`, so `app\`, `static\`, `tools\`, `tests\` merge with your folders.
Nothing here deletes anything. It contains no `data\`, no database, no videos or GPX files, no `weights\`, no `static\vendor\`,
no `run.bat` / `run.sh` / `requirements.txt` (unchanged, keep yours).

Back up your folder first (copy it to `pothole-app-backup`). Do not copy over `data\` or `weights\v7.pt`.

## REPLACE (these existed before; take the versions in this patch)
| File | What changed |
|---|---|
| app/config.py | GPS check settings, MERGE_FORWARD_ONLY (off), staged-upload keep time |
| app/db.py | repair/history tables, GPS and funnel columns (added automatically at startup, nothing deleted) |
| app/detector.py | unchanged logic; included so the folder is consistent |
| app/fsi.py | stage counters and drop reasons, regroup(), optional forward-only merge rule (grouping decisions unchanged) |
| app/gps.py | GPS validation, gaps, interpolation without extrapolating |
| app/main.py | two-step upload, cancel cleanup, /api/build, /api/system, run-report, funnel in the API |
| app/media.py | video duration and recording-time reading |
| app/pipeline.py | uses the shared analysis, run report, failure and restart handling |
| app/reports.py | PDF with workflow labels, rejected detections separated |
| static/index.html | upload preview, GPS diagnostics, Processing details, workflow forms |
| tools/detect_video.py | now uses the website's frame loop; --stride removed; writes <name>_run.json |
| tools/regroup.py | uses the shared grouping, prints the stage funnel |
| tests/e2e.py | two-step upload |
| tests/make_demo.py | makes the synthetic demo video and GPS files used by the tests |
| tests/test_fsi.py | extended grouping and funnel tests |
| README.md | updated |

## NEW (if you already have any of them, replace with these)
| File | Purpose |
|---|---|
| app/analysis.py | the one shared frame-sampling + detection + FSI loop |
| app/runinfo.py | build / model / settings / video fingerprints |
| app/sync.py | video and GPS alignment options |
| app/workflow.py | repair workflow rules and audit history |
| tools/compare_runs.py | compares two runs stage by stage |
| tools/fsi_synthetic.py | what each grouping rule does on made-up potholes |
| tools/make_gpx.py, tools/bench_imgsz.py | helpers (include if missing) |
| tests/test_gps.py, test_workflow.py, test_buttons.py, test_fsi_pipeline.py, test_run_parity.py, test_integration.py | automated tests |
| .gitignore | keeps data, database, weights and outputs out of GitHub |

## Not included on purpose
data/, demo_data/, weights/v7.pt, static/vendor/, run.bat, run.sh, requirements.txt, videos, GPX files, databases.
