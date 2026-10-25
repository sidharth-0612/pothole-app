"""PDF reports, one layout per role."""
import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config, workflow

SEV_ORDER = {"Large": 0, "Medium": 1, "Small": 2}
SEV_COLOR = {"Large": colors.HexColor("#c63a2c"), "Medium": colors.HexColor("#d98a12"), "Small": colors.HexColor("#2f8f5b")}
styles = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=20, alignment=0, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4)
BODY = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10)


LABEL = workflow.LABEL


def eid(e):
    return f"E-{e['id']:04d}"


def mins(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def maps_link(e):
    if e["lat"] is None:
        return Paragraph("no GPS", SMALL)
    url = f"https://www.google.com/maps?q={e['lat']:.6f},{e['lon']:.6f}"
    return Paragraph(f'<link href="{url}" color="blue">{e["lat"]:.5f}, {e["lon"]:.5f}</link>', SMALL)


def _table(data, widths, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#222222")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f3f3")]),
    ]))
    return t


def _counts(events):
    c = {"Large": 0, "Medium": 0, "Small": 0}
    for e in events:
        c[e["severity"]] += 1
    return c


def _summary(surveys, clips, events, role):
    c = _counts(events)
    if role == "vendor":
        return _table([["Potholes", "Large", "Medium", "Small"], [len(events), c["Large"], c["Medium"], c["Small"]]],
                      [2.4 * cm] * 4)
    km = sum(x.get("distance_km") or 0 for x in clips)
    dur = sum(x.get("duration_s") or 0 for x in clips)
    data = [["Surveys", "Distance", "Video time", "Potholes", "Large", "Medium", "Small"],
            [len(surveys), f"{km:.1f} km", mins(dur), len(events), c["Large"], c["Medium"], c["Small"]]]
    return _table(data, [2.2 * cm] * 7)


def _snap(e):
    p = config.SNAPS / f"{e['id']}.jpg"
    if not p.exists():
        return ""
    return Image(str(p), width=3.6 * cm, height=2.2 * cm, kind="proportional")


def build(role, username, surveys, clips, events):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Pothole report")
    story = []
    when = datetime.now().strftime("%d %b %Y, %H:%M")
    names = ", ".join(escape(s["name"]) for s in surveys) or "none"
    events = sorted(events, key=lambda e: (SEV_ORDER[e["severity"]], -e["conf"]))
    rejected = [e for e in events if e["status"] == "rejected"]     # kept in the records, not counted as repairs
    events = [e for e in events if e["status"] != "rejected"]

    if role == "user":
        title, sub = "Survey report", f"Prepared for {escape(username)}"
    elif role == "municipal":
        title, sub = "Maintenance priority report", f"Municipal review, prepared for {escape(username)}"
    else:
        title, sub = "Work order", f"Assigned to {escape(username)}"
    story += [Paragraph(title, H1), Paragraph(f"{sub} &middot; {when}", BODY),
              Paragraph(f"Survey: {names}", BODY), Spacer(1, 8), _summary(surveys, clips, events, role)]

    if role in ("user", "municipal"):
        story.append(Paragraph("Route", H2))
        rows = [["Clip", "Video", "Length", "Distance", "Status"]]
        for c in clips:
            rows.append([c["ord"], escape(c["original_name"] or "")[:34], mins(c["duration_s"] or 0),
                         f"{(c['distance_km'] or 0):.1f} km", c["status"]])
        story.append(_table(rows, [1.2 * cm, 7 * cm, 2.4 * cm, 2.6 * cm, 3 * cm]))

    if role == "vendor":
        story.append(Paragraph("Locations to repair", H2))
        rows = [["Ref", "Photo", "Severity", "Location", "Status"]]
        for e in events:
            rows.append([eid(e), _snap(e), e["severity"], maps_link(e), LABEL.get(e["status"], e["status"])])
        if len(rows) == 1:
            story.append(Paragraph("No potholes are assigned to you in this survey.", BODY))
        else:
            story.append(_table(rows, [2 * cm, 3.6 * cm, 2 * cm, 4.2 * cm, 4.2 * cm]))
        story.append(Paragraph("Start each job in the dashboard, then submit an after-repair photo. The municipality approves it or asks for rework.", SMALL))
    else:
        story.append(Paragraph("Potholes, most severe first" if role == "municipal" else "Detected potholes", H2))
        head = ["Ref", "Severity (est.)", "Conf.", "Box %", "Video", "Location", "Status"]
        if role == "municipal":
            head.append("Vendor")
        rows = [head]
        for e in events:
            r = [eid(e), e["severity"], f"{e['conf']:.0%}", f"{e['area_pct']:.1f}", mins(e["t"]),
                 maps_link(e), LABEL.get(e["status"], e["status"])]
            if role == "municipal":
                r.append(e["vendor"] or "-")
            rows.append(r)
        if len(rows) == 1:
            story.append(Paragraph("No potholes were confirmed in this survey.", BODY))
        else:
            w = [1.6, 1.6, 1.1, 1.1, 1.5, 3.3, 2.9] + ([2.0] if role == "municipal" else [])
            story.append(_table(rows, [x * cm for x in w]))
        if role == "municipal":
            story.append(Paragraph("Status summary", H2))
            st = {}
            for e in events:
                st[e["status"]] = st.get(e["status"], 0) + 1
            story.append(_table([["Status", "Count"]] + [[LABEL.get(k, k), v] for k, v in sorted(st.items())],
                                [5 * cm, 3 * cm]))

        shots = [e for e in events if (config.SNAPS / f"{e['id']}.jpg").exists()][:9]
        if shots:
            story.append(Paragraph("Photos of the most severe potholes", H2))
            cells = [[_snap(e), Paragraph(f"{eid(e)}<br/>{e['severity']}", SMALL)] for e in shots]
            grid = [sum(cells[i:i + 3], []) for i in range(0, len(cells), 3)]
            story.append(Table(grid, colWidths=[3.8 * cm, 1.8 * cm] * 3))

    if rejected:
        story.append(Paragraph("Rejected detections (kept in the records, not counted as repairs)", H2))
        rows = [["Ref", "Severity (est.)", "Reason", "Rejected by", "Date"]]
        for e in rejected:
            why = workflow.REJECT_REASONS.get(e.get("reject_code"), "Not recorded")
            if e.get("reject_note"):
                why += ": " + e["reject_note"]
            when = datetime.fromtimestamp(e["rejected_at"]).strftime("%d %b %Y") if e.get("rejected_at") else "-"
            rows.append([eid(e), e["severity"], Paragraph(escape(why), SMALL), e.get("rejected_by") or "-", when])
        story.append(_table(rows, [1.8 * cm, 2.4 * cm, 8 * cm, 2.6 * cm, 2.6 * cm]))

    story += [Spacer(1, 10), Paragraph(
        "Pothole Watch is a low-cost, smartphone-based road inspection and repair-tracking prototype. It lists candidate "
        "potholes found in road video, with their GPS positions, and keeps the evidence and history of each repair. "
        "Severity is an initial estimate from the bounding box area (Large above 5%, Medium above 2% of the frame). "
        "It is not a measured depth or size and does not replace a physical inspection.", SMALL)]
    doc.build(story)
    return buf.getvalue()
