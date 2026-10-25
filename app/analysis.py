"""Run the detector over a video and group what it finds. The ONE place where frames are chosen and FSI is fed.

Both the website (app/pipeline.py) and the stand-alone tool (tools/detect_video.py) call analyse(), so the same video
gives the same frames, the same candidates and the same events in both, given the same weights and settings.
"""
import cv2

from . import config
from .fsi import FSI


class VideoError(RuntimeError):
    pass


def analyse(path, det, progress=None):
    """Sample frames by time (SAMPLE_FPS), run `det` on each, feed FSI. Returns a dict:

        fsi        the FSI object (call .events() and .report())
        raw        every detection [[t, x1, y1, x2, y2, conf], ...], so the grouping can be re-run without the model
        w, h       size of the frames as they are really decoded (a rotated phone video is the right way up here)
        sampled    frames sent to the model;  frames  frames in the video;  duration  seconds;  fps
        slots      {t rounded to 4 places: frame index} for each sampled frame
    progress(idx, total, sampled) is called now and then.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("The video could not be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fsi, raw, slots = None, [], {}
    w = h = 0
    # Time comes from each frame's own presentation timestamp, so variable-frame-rate phone videos stay aligned
    # with the player. Frames are picked by time, not by counting.
    interval, next_t, last_t, idx, sampled = 1.0 / config.SAMPLE_FPS, 0.0, -1.0, 0, 0
    try:
        while cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000.0 if (ms > 0 or idx == 0) else idx / fps
            if t <= last_t:
                t = last_t + 1.0 / fps
            last_t = t
            if t + 1e-6 >= next_t:
                ok, frame = cap.retrieve()
                if ok:
                    if fsi is None:             # the size of a decoded frame, not the container's header, which can be unrotated
                        h, w = frame.shape[:2]
                        fsi = FSI(w, h)
                    dets = det(frame)
                    fsi.update(t, dets, frame)
                    raw += [[round(t, 3), *(round(v, 1) for v in d[:4]), round(d[4], 3)] for d in dets]
                    slots[round(t, 4)] = idx
                next_t = max(next_t + interval, t + interval * 0.5)
                sampled += 1
                if progress and sampled % 25 == 0:
                    progress(idx, total, sampled)
            idx += 1
    finally:
        cap.release()
    if fsi is None:
        raise VideoError("No frames could be read from the video.")
    return {"fsi": fsi, "raw": raw, "w": w, "h": h, "sampled": sampled, "frames": idx, "duration": last_t + 1.0 / fps, "fps": fps, "slots": slots}
