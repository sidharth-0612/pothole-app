"""Lining a GPS track up with a video.

One number does it: the offset, in seconds.

    offset = (when the GPS log started) - (when the video started)

so a positive offset means the log started AFTER the video, and a negative one means it started BEFORE.
A moment `t` seconds into the log is then `t + offset` seconds into the video.

The offset can come from four places, and the person always knows which one was used:

    clock         both files carry a real recording time, and they agree
    simultaneous  the person says both were started at the same moment
    manual        the person types the offset
    clock_end     (alternative to clock) the video's time marks the END of the recording, not the start

An offset is only a way of associating the right stretch of the track with the video. It cannot make an unrelated
track fit a video, so every option shows how much of the video the track would cover.
"""
import math
from datetime import datetime, timezone

from .gps import fmt_s, utc_from_epoch

MAX_MANUAL_OFFSET_S = 7 * 24 * 3600
PLAUSIBLE_OVERLAP = 0.9      # a clock match is recommended only if the track covers at least this much of the video
MIN_OVERLAP = 0.2            # below this a clock match is not offered at all


class SyncError(ValueError):
    """The chosen way of lining up the files cannot be used. The message is written for the person who uploaded them."""


def overlap(offset, gps_duration, video_duration):
    """Share of the video (0 to 1) that falls inside the GPS time window when the log starts `offset` s into the video."""
    if not video_duration or video_duration <= 0:
        return None
    lo, hi = max(0.0, offset), min(video_duration, offset + gps_duration)
    return max(0.0, hi - lo) / video_duration


def _covers(offset, gps_duration, video_duration):
    """overlap(), but when the video length is unknown fall back to asking whether the video's start lies inside the track."""
    c = overlap(offset, gps_duration, video_duration)
    if c is not None:
        return c
    return 1.0 if -60 <= -offset <= gps_duration + 60 else 0.0


def relative(offset):
    return f"{abs(offset):.1f} s {'after' if offset >= 0 else 'before'} the video starts"


def _big(seconds):
    s = abs(seconds)
    if s >= 365 * 86400:
        return f"{s / (365.25 * 86400):.1f} years"
    if s >= 2 * 86400:
        return f"{s / 86400:.0f} days"
    return fmt_s(s)


def _clock_text(epoch):
    return utc_from_epoch(epoch).strftime("%Y-%m-%d %H:%M:%S UTC")


def _option(key, label, offset, gps_duration, video_duration, available=True, why=None, warning=None, detail=None):
    cover = overlap(offset, gps_duration, video_duration) if offset is not None else None
    return {"key": key, "label": label, "detail": detail, "offset_s": None if offset is None else round(offset, 2),
            "available": available, "why_not": why, "warning": warning,
            "covers": None if cover is None else round(cover, 3)}


def options(gps, video):
    """The ways this pair of files could be lined up, for the person to choose from.

    gps:   {"duration_s", "start_epoch" (None if the log has no real clock), "clock_ok"}
    video: {"duration_s" (None if unknown), "start_epoch" (None if the file has no recording time)}
    Returns {"options": [...], "default": key or None}. default is set only when a clock match is plausible; in every other
    case the person has to choose, because nothing here is allowed to assume the files started together.
    """
    gd, vd = gps["duration_s"], video.get("duration_s")
    opts, default = [], None

    # ---- clock time
    g0, v0 = gps.get("start_epoch"), video.get("start_epoch")
    if not g0:
        clock = _option("clock", "Match by clock time", None, gd, vd, False,
                        "The GPS file has no real clock time, only elapsed seconds.")
    elif not gps.get("clock_ok"):
        clock = _option("clock", "Match by clock time", None, gd, vd, False,
                        "The GPS clock does not look like a real recording time, so it cannot be compared with the video.")
    elif not v0:
        clock = _option("clock", "Match by clock time", None, gd, vd, False, "The video file does not say when it was recorded.")
    else:
        off = g0 - v0
        c = _covers(off, gd, vd)
        detail = f"The video was recorded at {_clock_text(v0)}. The GPS log starts {relative(off)}."
        if c < MIN_OVERLAP:
            clock = _option("clock", "Match by clock time", off, gd, vd, False,
                            f"The video's clock time and the GPS clock are {_big(off)} apart, so the two recordings do not overlap. "
                            "Either the clocks are wrong or the files are from different journeys.", detail=detail)
        else:
            warn = None if c >= PLAUSIBLE_OVERLAP else f"With this alignment the GPS track covers only {c:.0%} of the video."
            clock = _option("clock", "Match by clock time", off, gd, vd, True, warning=warn, detail=detail)
            if c >= PLAUSIBLE_OVERLAP:
                default = "clock"
    opts.append(clock)

    # ---- a time-zone slip: clocks that are a whole number of quarter hours apart and then fit
    if g0 and v0 and gps.get("clock_ok") and not clock["available"] and clock["offset_s"] is not None:
        off = g0 - v0
        step = round(off / 900.0) * 900.0
        if step and abs(step) <= 14 * 3600:
            fixed = off - step
            if _covers(fixed, gd, vd) >= PLAUSIBLE_OVERLAP:
                opts.append(_option("clock_tz", f"Clock time, allowing for a time-zone difference of {fmt_s(abs(step))}", fixed, gd, vd,
                                    warning="Use this only if one of the two clocks is in local time and the other in UTC.",
                                    detail=f"The clocks are {_big(off)} apart, which is almost exactly {fmt_s(abs(step))}."))

    # ---- the video's time marks the end of the recording
    if clock["offset_s"] is not None and vd and clock["available"]:
        end_off = clock["offset_s"] + vd
        if _covers(end_off, gd, vd) >= MIN_OVERLAP:
            opts.append(_option("clock_end", "The video's clock time is when recording ended", end_off, gd, vd,
                                detail="Use this only if the position is a whole video-length off with the first option. "
                                       "Most phones record the start time."))

    # ---- started at the same moment
    warn = None
    if vd and gd > vd * 1.5 + 30:
        warn = (f"The GPS track ({fmt_s(gd)}) is much longer than the video ({fmt_s(vd)}). Only its first {fmt_s(vd)} would be used. "
                "If you started the GPS app earlier than the video, enter the offset instead.")
    elif vd and gd < vd * 0.9:
        warn = f"The GPS track ({fmt_s(gd)}) is shorter than the video ({fmt_s(vd)}). Part of the video would have no location."
    opts.append(_option("simultaneous", "The GPS and the video were started at the same moment", 0.0, gd, vd, warning=warn))

    # ---- typed in
    opts.append(_option("manual", "Enter the offset myself", None, gd, vd,
                        detail="Offset = when the GPS recording started, counted from the start of the video. "
                               "GPS app started 30 s before you pressed record: enter -30. Started 10 s after: enter 10."))
    return {"options": opts, "default": default}


def resolve(choice, manual_offset, gps, video):
    """Turn the person's choice into (offset_s, mode, note, covers). Raises SyncError if it cannot be used."""
    listing = {o["key"]: o for o in options(gps, video)["options"]}
    if choice not in listing:
        raise SyncError("Choose how the GPS track lines up with the video.")
    gd, vd = gps["duration_s"], video.get("duration_s")
    if choice == "manual":
        try:
            off = float(manual_offset)
        except (TypeError, ValueError):
            raise SyncError("Enter the offset as a number of seconds, for example -30 or 12.5.") from None
        if not math.isfinite(off) or abs(off) > MAX_MANUAL_OFFSET_S:
            raise SyncError("That offset is not a sensible number of seconds.")
        note = f"Offset entered by the user: the GPS log starts {relative(off)}."
    else:
        o = listing[choice]
        if not o["available"]:
            raise SyncError(o["why_not"] or "That option cannot be used with these files.")
        off = o["offset_s"]
        note = {"clock": f"Matched by clock time: the GPS log starts {relative(off)}.",
                "clock_tz": f"Matched by clock time, corrected for a time-zone difference: the GPS log starts {relative(off)}.",
                "clock_end": f"Matched by clock time, treating the video's time as the end of the recording: the GPS log starts {relative(off)}.",
                "simultaneous": "The user said the GPS and the video started at the same moment."}[choice]
    covers = overlap(off, gd, vd)
    if covers is not None and covers <= 0:
        raise SyncError("With this alignment none of the video falls inside the GPS track, so no pothole could get a location. "
                        "Check the offset, or whether the GPS file belongs to this video.")
    return off, choice, note, covers
