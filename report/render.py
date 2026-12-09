"""Render the report and projection slides from their editable Markdown sources."""
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, Image, Paragraph, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
INK = colors.HexColor("#142D3C")
TEAL = colors.HexColor("#05635F")
MUTED = colors.HexColor("#465D68")
PALE = colors.HexColor("#EFF5F4")


def inline(s):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(s))


def paragraph(s, size, *, bold=False, color=INK, after=7):
    style = ParagraphStyle("body", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=size * 1.34, textColor=color, spaceAfter=after)
    return Paragraph(inline(s), style)


def make_table(rows, width, size):
    cells = []
    for i, row in enumerate(rows):
        cells.append([paragraph(s, size, bold=i == 0, color=colors.white if i == 0 else INK, after=0)
                      for s in row])
    # Allocate columns by typical content length, bounding the influence of long prose.
    weights = [max(9, max(len(row[j]) for row in rows)) ** 0.72 for j in range(len(rows[0]))]
    table = Table(cells, colWidths=[width * w / sum(weights) for w in weights], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def validation_bars(rows, width):
    """Show both denominators alongside accuracy, encoded on the same 0–100% scale."""
    chart = Drawing(width, 116)
    left, bar_width = 280, width - 370
    for i, (label, systems, loss, accuracy) in enumerate(rows[1:]):
        y = 78 - i * 50
        fraction = float(accuracy.strip("%")) / 100
        chart.add(String(0, y + 4, label, fontName="Helvetica-Bold", fontSize=19, fillColor=INK))
        chart.add(String(0, y - 14, f"{systems} systems, Log Loss {loss}", fontSize=13, fillColor=MUTED))
        chart.add(Rect(left, y - 4, bar_width, 16, fillColor=PALE, strokeColor=None))
        chart.add(Rect(left, y - 4, bar_width * fraction, 16, fillColor=TEAL, strokeColor=None))
        chart.add(String(left + bar_width + 12, y - 1, accuracy, fontName="Helvetica-Bold", fontSize=19, fillColor=INK))
    chart.add(String(left, 108, "TOP-1 ACCURACY", fontSize=10, fillColor=MUTED))
    return chart


def ordering_bars(rows, width):
    """Pair each divergence with its order-disrupted control, using a shared axis."""
    chart = Drawing(width, 175)
    left, bar_width = 245, width - 339
    grey = colors.HexColor("#728791")
    chart.add(String(left, 157, "GRU sample", fillColor=TEAL, fontName="Helvetica-Bold", fontSize=15))
    chart.add(String(left + 120, 157, "Shuffled real suffix", fillColor=grey, fontName="Helvetica-Bold", fontSize=15))
    for i, (label, sampled, shuffled) in enumerate(rows[1:]):
        y = 123 - i * 48
        chart.add(String(0, y - 4, label, fontSize=16, fillColor=INK))
        for offset, val, color in [(0, sampled, TEAL), (-16, shuffled, grey)]:
            length = bar_width * float(val) / 0.07
            chart.add(Rect(left, y + offset, max(length, 1), 8, fillColor=color, strokeColor=None))
            chart.add(String(left + length + 6, y + offset - 1, val, fontSize=12, fillColor=INK))
    return chart


def blocks(lines, width, body, cover, slides):
    out = []
    lines = [line.strip() for line in lines if line.strip()]
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                values = [s.strip() for s in lines[i].strip("|").split("|")]
                if not all(re.fullmatch("[-:]+", v) for v in values):
                    rows.append(values)
                i += 1
            if slides and rows[0][0] == "True next event":
                figure = validation_bars(rows, width)
            elif slides and rows[0][0].startswith("Divergence from real"):
                figure = ordering_bars(rows, width)
            else:
                figure = make_table(rows, width, body * 0.90)
            out.extend([figure, Spacer(1, body)])
            continue
        if line.startswith("!["):
            match = re.fullmatch(r"!\[.*?\]\((.+)\)", line)
            if not match:
                raise ValueError(f"Invalid image: {line}")
            figure = Image(str((HERE / match.group(1)).resolve()))
            max_height = (180 if figure.imageWidth / figure.imageHeight > 3 else 260) if slides else 250
            scale = min(width / figure.imageWidth, max_height / figure.imageHeight)
            figure.drawWidth = figure.imageWidth * scale
            figure.drawHeight = figure.imageHeight * scale
            figure.hAlign = "CENTER"
            out.extend([figure, Spacer(1, body * 0.5)])
        elif line.startswith("# "):
            size = (48 if slides else 46) if cover else (33 if slides else 25)
            out.append(paragraph(line[2:], size, bold=True, after=18, color=TEAL))
        elif line.startswith("## "):
            out.append(paragraph(line[3:], body * (1.6 if cover else 1.22), bold=True, after=8))
        else:
            small = line.startswith(("Source:", "Reproducibility and disclosure:", "Footnote:", "Disclosure:"))
            out.append(paragraph(line, body * (0.83 if small else 1), color=MUTED if small else INK, after=body))
        i += 1
    return out


def slide_blocks(source, width, body, cover):
    """Optional two-column layout keeps a tall figure readable beside its text."""
    marker = "<!-- layout: figure-left -->"
    if marker not in source:
        return blocks(source.splitlines(), width, body, cover, True)
    lines = [line for line in source.splitlines() if line.strip() and line != marker]
    title = lines.pop(0)
    image_line = next(line for line in lines if line.startswith("!["))
    lines.remove(image_line)
    match = re.fullmatch(r"!\[.*?\]\((.+)\)", image_line)
    if not match:
        raise ValueError(f"Invalid image: {image_line}")
    figure = Image(str((HERE / match.group(1)).resolve()))
    left = width * 0.56
    gap = 24
    scale = min(left / figure.imageWidth, 310 / figure.imageHeight)
    figure.drawWidth, figure.drawHeight = figure.imageWidth * scale, figure.imageHeight * scale
    prose = blocks(lines, width - left - gap, body, False, True)
    columns = Table([[figure, prose]], colWidths=[left, width - left])
    columns.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (1, 0), (1, 0), gap),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [paragraph(title[2:], 30, bold=True, after=18, color=TEAL), columns]


def render(name, slides=False):
    w, h = (960, 540) if slides else A4
    pdf = canvas.Canvas(str(HERE / f"{name}.pdf"), pagesize=(w, h), invariant=True)
    pdf.setTitle("EventFlow | " + ("Team presentation" if slides else "Temporal event prediction"))
    pdf.setAuthor("Team EventFlow")
    pages = (HERE / f"{name}.md").read_text().strip().split("\n---\n")
    for index, source in enumerate(pages):
        margin = 48
        width = w - 2 * margin
        cover = index == 0 and source.startswith("# EventFlow\n")
        top = h - (105 if cover else 66)
        floor = 47
        pdf.setFillColor(TEAL)
        pdf.rect(margin, h - 32, 44, 4, stroke=0, fill=1)
        pdf.setFillColor(MUTED)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(margin + 55, h - 32, "AI2210   /   DEEP LEARNING & NEURAL NETWORKS")
        pdf.drawRightString(w - margin, 26, f"EVENTFLOW     /     {index + 1} of {len(pages)}")
        body = 18 if slides else 11.1
        while True:
            flow = (slide_blocks(source, width, body, cover) if slides
                    else blocks(source.splitlines(), width, body, cover, False))
            height = sum(b.wrap(width, top - floor)[1] + b.getSpaceAfter() for b in flow)
            if height < top - floor:
                break
            body -= 0.25
            if body < (14 if slides else 9.2):
                raise ValueError(f"Too much text on {name} page {index + 1}")
        frame = Frame(margin, floor, width, top - floor, leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        frame.addFromList(flow, pdf)
        if flow:
            raise ValueError(f"Overflow on {name} page {index + 1}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    render("report")
    render("presentation", slides=True)
