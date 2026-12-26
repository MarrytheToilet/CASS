"""Export the TikZ source as a 120 cm PowerPoint drawing.

Panels and heatmaps are grouped DrawingML shapes. Ordinary text stays editable.
Math uses vector outlines from the PDF so TeX kerning and scripts are preserved.
"""

import itertools
from collections import defaultdict
from xml.sax.saxutils import escape
from lxml import etree as ET
from fontTools.pens.basePen import BasePen
from fontTools.svgLib.path import parse_path
from pptx import Presentation
from pptx.util import Cm


class Outline(BasePen):
    def __init__(self, matrix):
        super().__init__(None)
        self.ops = []
        self.a, _, _, self.d, self.x, self.y = matrix

    def emit(self, name, *pts):
        self.ops.append(
            (name, *[(x * self.a + self.x, y * self.d + self.y) for x, y in pts])
        )

    def _moveTo(self, p):
        self.emit("moveTo", p)

    def _lineTo(self, p):
        self.emit("lnTo", p)

    def _curveToOne(self, *pts):
        self.emit("cubicBezTo", *pts)

    def _closePath(self):
        self.emit("close")


def color(rgb):
    return "".join(f"{round(255 * v):02X}" for v in rgb)


def drawing(d):
    ops = []
    prev = None
    for op, *values in d["items"]:
        if op == "re":
            r = values[0]
            ops.extend(
                [
                    ("moveTo", r.tl),
                    ("lnTo", r.tr),
                    ("lnTo", r.br),
                    ("lnTo", r.bl),
                    ("close",),
                ]
            )
            prev = None
            continue
        assert op in ("l", "c")
        if prev != values[0]:
            ops.append(("moveTo", values[0]))
        ops.append(("lnTo" if op == "l" else "cubicBezTo", *values[1:]))
        prev = values[-1]
    if d["closePath"]:
        ops.append(("close",))
    return ops


def is_math(name):
    return "Math" in name or name.startswith(("LMRoman", "LatinModern", "Cambria"))


def slide_font(name):
    if name.startswith("Comic"):
        return "Comic Neue" if "Neue" in name else "Comic Sans MS"
    return "TeX Gyre Pagella" if "Pagella" in name else "Georgia"


def heading_spans(spans):
    """Rejoin words separated by TeX kerning, keeping panel letters independent."""
    for _, words in itertools.groupby(
        spans, lambda s: (s["color"], s["font"], s["size"])
    ):
        words = list(words)
        while words and not words[0]["text"].strip():
            words.pop(0)
        while words and not words[-1]["text"].strip():
            words.pop()
        if not words:
            continue
        text = "".join(w["text"] for w in words)
        bounds = (
            words[0]["bbox"][0],
            words[0]["bbox"][1],
            words[-1]["bbox"][2],
            words[-1]["bbox"][3],
        )
        yield dict(words[0], text=text, bbox=bounds)


def formulae(page):
    """Pair glyphs with PDF text records without inferring glyph codes by font name."""
    root = ET.fromstring(page.get_svg_image(text_as_path=True).encode())
    defs = {n.get("id"): n.get("d") for n in root.findall(".//{*}path[@id]")}
    glyphs = iter(root.findall(".//{*}use"))
    for span in page.get_texttrace():
        batch = list(itertools.islice(glyphs, len(span["chars"])))
        assert len(batch) == len(span["chars"])
        if not is_math(span["font"]):
            continue
        ops = []
        for node in batch:
            key = node.get("{http://www.w3.org/1999/xlink}href")[1:]
            matrix = node.get("transform").removeprefix("matrix(").removesuffix(")")
            pen = Outline(list(map(float, matrix.replace(",", " ").split())))
            parse_path(defs[key], pen)
            ops.extend(pen.ops)
        if ops:
            yield ops, color(span["color"])
    assert next(glyphs, None) is None


def as_slide(page, dest):
    prs = Presentation()
    prs.slide_width = Cm(120)
    scale = prs.slide_width / page.rect.width
    prs.slide_height = round(scale * page.rect.height)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    sections = defaultdict(list)
    ids = itertools.count(2)

    def emu(v):
        return round(v * scale)

    def header(name, tag="sp"):
        return f'<p:{tag}><p:nvSpPr><p:cNvPr id="{next(ids)}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'

    def part(x, y):
        if x < 188:
            return "A. Build the library"
        if x < 413:
            return "B. Propose the last step"
        return "C. Find the first step"

    def transform(x, y, w, h):
        return f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'

    def place(group, xml, box):
        sections[group].append((xml, box))

    def shape(ops, fc, stroke=None, width=0, dashed=False, group=None, name="Vector"):
        pts = [(emu(x), emu(y)) for _, *points in ops for x, y in points]
        x = min(p[0] for p in pts)
        y = min(p[1] for p in pts)
        w = max(1, max(p[0] for p in pts) - x)
        h = max(1, max(p[1] for p in pts) - y)
        path = []
        for typ, *points in ops:
            pts = "".join(
                f'<a:pt x="{emu(px) - x}" y="{emu(py) - y}"/>' for px, py in points
            )
            path.append(f"<a:{typ}>{pts}</a:{typ}>" if pts else f"<a:{typ}/>")
        fill = (
            f'<a:solidFill><a:srgbClr val="{fc}"/></a:solidFill>'
            if fc
            else "<a:noFill/>"
        )
        line = "<a:ln><a:noFill/></a:ln>"
        if stroke:
            dash = '<a:prstDash val="dash"/>' if dashed else ""
            line = f'<a:ln w="{emu(width)}" cap="rnd"><a:solidFill><a:srgbClr val="{stroke}"/></a:solidFill>{dash}<a:round/></a:ln>'
        xml = (
            header(name)
            + f'<p:spPr>{transform(x, y, w, h)}<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="l" t="t" r="r" b="b"/><a:pathLst><a:path w="{w}" h="{h}">{"".join(path)}</a:path></a:pathLst></a:custGeom>{fill}{line}</p:spPr></p:sp>'
        )
        place(
            group or part((x + w * 0.5) / scale, y / scale), xml, (x, y, x + w, y + h)
        )

    # Merge same-shade cells into editable paths to avoid thousands of slide objects.
    cells = defaultdict(list)
    other = []
    for d in page.get_drawings():
        r = d["rect"]
        if (
            d["type"] == "f"
            and abs(r.width - 2.26) < 0.01
            and abs(r.height - 2.26) < 0.01
            and r.x0 < 178
            and 57 < r.y0 < 133
        ):
            cells[("Original" if r.x0 < 95 else "Projected", color(d["fill"]))].append(
                drawing(d)
            )
        else:
            other.append(d)
    assert sum(map(len, cells.values())) == 2048
    for (matrix, shade), paths in cells.items():
        shape(
            list(itertools.chain.from_iterable(paths)),
            shade,
            name=matrix + " cells " + shade,
        )
    for d in other:
        shape(
            drawing(d),
            color(d["fill"]) if d["fill"] else None,
            color(d["color"]) if d["color"] else None,
            d["width"],
            bool(d["dashes"] and not d["dashes"].startswith("[]")),
        )
    for path, shade in formulae(page):
        shape(path, shade, name="TeX glyphs")

    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            if spans[0]["font"].startswith("Comic"):
                spans = heading_spans(spans)
            for s in spans:
                txt = s["text"].strip()
                if not txt or is_math(s["font"]):
                    continue
                x, y, x1, y1 = s["bbox"]
                comic = s["font"].startswith("Comic")
                font = slide_font(s["font"])
                bold = int("Bold" in s["font"])
                size = s["size"]
                if s["text"].startswith(" "):
                    x += size * 0.24
                midx = (x + x1) * 0.5
                midy = s["origin"][1] - size * (0.37 if comic else 0.36)
                fs = round(size * scale / 127 * (0.995 if comic else 0.993))
                w = emu((x1 - x) * 1.12 + size * 0.6)
                h = emu(size * 1.35)
                left = emu(midx) - w // 2
                top = emu(midy) - h // 2
                box = transform(left, top, w, h)
                rgb = f"{s['color']:06X}"
                xml = (
                    header(txt)
                    + f'<p:spPr>{box}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/><a:p><a:pPr algn="ctr"><a:buNone/></a:pPr><a:r><a:rPr lang="en-US" sz="{fs}" b="{bold}"><a:solidFill><a:srgbClr val="{rgb}"/></a:solidFill><a:latin typeface="{font}"/></a:rPr><a:t>{escape(txt)}</a:t></a:r></a:p></p:txBody></p:sp>'
                )
                place(part(midx, midy), xml, (left, top, left + w, top + h))

    tree = slide.shapes._spTree
    for name, items in sections.items():
        x, y, x1, y1 = [
            f(box[j] for _, box in items) for j, f in enumerate((min, min, max, max))
        ]
        w = x1 - x
        h = y1 - y
        markup = (
            f'<p:grpSp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:nvGrpSpPr><p:cNvPr id="{next(ids)}" name="{name}"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/><a:chOff x="{x}" y="{y}"/><a:chExt cx="{w}" cy="{h}"/></a:xfrm></p:grpSpPr>'
            + "".join(xml for xml, _ in items)
            + "</p:grpSp>"
        )
        tree.append(ET.fromstring(markup.encode()))
    prs.core_properties.author = ""
    prs.core_properties.title = "CASS | Finding the first step by execution"
    prs.save(dest)
