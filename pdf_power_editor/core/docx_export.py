"""
DOCX export with the SAME layout and style as the PDF.

Strategy
--------
Word has no concept of a fixed canvas, so every element is exported as a
**floating (anchored) object pinned to the page** (`<wp:anchor>` with
`positionH/V relativeFrom="page"`), inside a single zero-height paragraph per
page.  The section therefore has exactly the PDF's page size and zero margins,
and each text line / image / table appears at its original coordinates:

* text lines  → floating text boxes (`wps:wsp` + `w:txbxContent`), one per
  visual line, with per-span runs (font family, size, bold, italic, underline,
  colour) so the typography matches the PDF;
* images      → floating pictures at the original rectangle;
* tables      → floating `w:tbl` with borders and column widths taken from the
  detected table grid (``page.find_tables()``);
* vector drawings → optional simplified conversion to thin rectangles/lines
  (rule lines and table borders), controlled by ``include_vector=True``;
* scanned pages → the page is embedded as a full-page picture, or, when
  ``scanned_text=True``, the OCR result is written as real text boxes;
* optional **flow mode**  (``flow=True``) exports normal, editable paragraphs
  (one per line, in reading order) for people who want a "regular" Word doc.

Fonts are mapped PDF → Word (Helvetica→Arial, Times→Times New Roman,
Courier→Courier New, plus common Windows/Adobe names); embedded fonts that are
system fonts keep their real name.
"""
from __future__ import annotations

import io
import re
from xml.sax.saxutils import escape

import pymupdf as fitz
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt, RGBColor
from lxml import etree

EMU_PER_PT = 12700
NSDECL = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
          'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

# --------------------------------------------------------------------------- #
# font mapping
# --------------------------------------------------------------------------- #
FONT_MAP = [
    (("courier", "mono", "consol", "menlo"), "Courier New"),
    (("times", "tiro", "roman", "georgia", "garamond", "cambria", "bookman"),
     "Times New Roman"),
    (("calibri",), "Calibri"),
    (("georgia",), "Georgia"),
    (("verdana",), "Verdana"),
    (("tahoma",), "Tahoma"),
    (("segoe",), "Segoe UI"),
    (("arial", "helv", "helvetica", "liberation", "dejavu sans", "sans"), "Arial"),
    (("symbol",), "Symbol"),
    (("wingding",), "Wingdings"),
]


# Word fonts that actually contain Devanagari: Nirmala UI ships with Windows,
# Mangal is the classic fallback, "Noto Sans Devanagari" is used by Google Docs
# and Word for the Web.
DEVANAGARI_WORD_FONTS = ["Nirmala UI", "Mangal", "Noto Sans Devanagari", "Kohinoor Devanagari"]
SCRIPT_WORD_FONT = {"devanagari": "Nirmala UI", "bengali": "Nirmala UI",
                    "gurmukhi": "Nirmala UI", "gujarati": "Nirmala UI",
                    "tamil": "Nirmala UI", "telugu": "Nirmala UI",
                    "kannada": "Nirmala UI", "malayalam": "Nirmala UI",
                    "arabic": "Arial", "hebrew": "Arial", "thai": "Leelawadee UI"}


def script_word_font(text: str) -> str | None:
    """Word font for the dominant non-Latin script of ``text`` (or None)."""
    try:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from core.textutil import script_of_text
        return SCRIPT_WORD_FONT.get(script_of_text(text) or "")
    except Exception:
        return None


def word_font(pdf_font: str, flags: int = 0) -> str:
    f = (pdf_font or "").lower()
    clean = re.sub(r"^[a-z]{6}\+", "", f)             # strip the subset prefix "ABCDEF+"
    for keys, target in FONT_MAP:
        if any(k in clean for k in keys):
            return target
    if flags & 8:
        return "Courier New"
    if flags & 4:
        return "Times New Roman"
    # a real name (e.g. "garamond-premier-pro")? keep it if it looks usable
    if clean and re.fullmatch(r"[a-z0-9 .\-_]{2,40}", clean) and \
            not any(k in clean for k in ("type1", "cff", "cid", "unknown", "n/a")):
        return re.sub(r"[-_]+", " ", clean).title()
    return "Arial"


def _set_cs_font(run, font_name: str, size_pt: float) -> None:
    """python-docx has no API for complex-script attributes — Hindi in Word
    needs ``w:rFonts/@w:cs`` (and a matching ``w:szCs``), else the text is drawn
    with a Latin font and comes out as boxes."""
    try:
        from docx.oxml.ns import qn
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = rpr.makeelement(qn("w:rFonts"), {})
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:ascii"), font_name)
        rfonts.set(qn("w:hAnsi"), font_name)
        rfonts.set(qn("w:cs"), font_name)
        rfonts.set(qn("w:eastAsia"), font_name)
        for tag, attribs in (("w:szCs", {"w:val": str(max(2, int(round(size_pt * 2))))}),
                             ("w:rtl", None)):
            el = rpr.find(qn(tag))
            if el is None:
                el = rpr.makeelement(qn(tag), attribs or {})
                rpr.append(el)
    except Exception:
        pass


def _color_hex(color) -> str:
    try:
        if isinstance(color, (tuple, list)):
            return "%02X%02X%02X" % tuple(int(max(0.0, min(1.0, float(c))) * 255) for c in color[:3])
        c = int(color or 0)
        return "%02X%02X%02X" % (c >> 16 & 255, c >> 8 & 255, c & 255)
    except Exception:
        return "000000"


_XML_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFE\uFFFF]")


def _esc(t: str) -> str:
    """XML-escape a string, dropping characters XML forbids.

    Export used to crash with "Invalid character: Char 0x0 out of allowed range"
    when a page carried a NUL (some PDFs/Tesseract output contain them).
    """
    return escape(_XML_BAD.sub("", t or "")).replace("\t", "    ")


def _runs_xml(spans, base_size=None) -> str:
    """Word runs for a list of PyMuPDF spans (font/size/colour faithful)."""
    try:
        from core.textutil import filter_overlay_spans
        spans = filter_overlay_spans(list(spans or []))
    except Exception:
        pass
    out = []
    for sp in spans:
        text = sp.get("text", "")
        if text == "":
            continue
        flags = int(sp.get("flags") or 0)
        size = float(sp.get("size") or base_size or 11)
        fam = word_font(sp.get("font", ""), flags)
        sfam = script_word_font(text)
        props = [f'<w:rFonts w:ascii="{_esc(fam)}" w:hAnsi="{_esc(fam)}"'
                 + (f' w:cs="{_esc(sfam)}"' if sfam else "")
                 + (f' w:eastAsia="{_esc(sfam)}"' if sfam else "") + "/>"]
        if sfam:
            props.append('<w:lang w:bidi="hi-IN"/>')
        props.append(f'<w:color w:val="{_color_hex(sp.get("color", 0))}"/>')
        props.append(f'<w:sz w:val="{max(2, int(round(size * 2)))}"/>')
        props.append(f'<w:szCs w:val="{max(2, int(round(size * 2)))}"/>')
        if flags & 16:
            props.append('<w:b/><w:bCs/>')
        if flags & 2:
            props.append('<w:i/><w:iCs/>')
        if flags & 1:
            props.append('<w:vertAlign w:val="superscript"/>')
        out.append("<w:r><w:rPr>" + "".join(props) + "</w:rPr>"
                   f'<w:t xml:space="preserve">{_esc(text)}</w:t></w:r>')
    return "".join(out)


def _textbox_xml(rect, runs, *, rot=0, fill="none", border=False, align="l",
                 vert="top", anchor_id=1, name="Text", wrap="square") -> str:
    x0, y0, x1, y1 = rect
    w = max(4.0, x1 - x0)
    h = max(4.0, y1 - y0)
    cx, cy = int(w * EMU_PER_PT), int(h * EMU_PER_PT)
    jc = {"l": "left", "c": "center", "r": "right"}[align]
    outline = ('<a:ln w="6350"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:ln>'
               if border else '<a:ln><a:noFill/></a:ln>')
    fill_xml = ('<a:solidFill><a:srgbClr val="%s"/></a:solidFill>' % fill
                if fill and fill != "none" else "<a:noFill/>")
    return f'''<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>
<w:rPr><w:sz w:val="2"/></w:rPr></w:pPr><w:r><w:drawing>
<wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{anchor_id}"
 behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1">
<wp:simplePos x="0" y="0"/>
<wp:positionH relativeFrom="page"><wp:posOffset>{int(x0 * EMU_PER_PT)}</wp:posOffset></wp:positionH>
<wp:positionV relativeFrom="page"><wp:posOffset>{int(y0 * EMU_PER_PT)}</wp:posOffset></wp:positionV>
<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>
<wp:wrapNone/><wp:docPr id="{anchor_id}" name="{_esc(name)} {anchor_id}"/>
<wp:cNvGraphicFramePr/>
<a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">
<wps:wsp><wps:cNvSpPr txBox="1"/><wps:spPr>
<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{fill_xml}{outline}</wps:spPr>
<wps:txbx><w:txbxContent><w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240"
 w:lineRule="auto"/><w:jc w:val="{jc}"/><w:rPr><w:sz w:val="2"/></w:rPr></w:pPr>
{runs}</w:p></w:txbxContent></wps:txbx>
<wps:bodyPr rot="{rot}" spcFirstLastPara="0" vertOverflow="overflow" horzOverflow="clip"
 vert="horz" wrap="{wrap}" lIns="0" tIns="0" rIns="0" bIns="0" anchor="{vert}" anchorCtr="0">
<a:noAutofit/></wps:bodyPr></wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r></w:p>'''


def _parse(xml: str):
    return etree.fromstring(xml.encode("utf-8"))


def _anchor_wrap(inline, rect, anchor_id: int):
    """Turn python-docx's inline picture into a page-anchored floating one."""
    x0, y0, x1, y1 = rect
    anchor = OxmlElement("wp:anchor")
    for k, v in (("distT", "0"), ("distB", "0"), ("distL", "0"), ("distR", "0"),
                 ("simplePos", "0"), ("relativeHeight", str(anchor_id + 100000)),
                 ("behindDoc", "0"), ("locked", "0"), ("layoutInCell", "1"),
                 ("allowOverlap", "1")):
        anchor.set(k, v)
    sp = OxmlElement("wp:simplePos")
    sp.set("x", "0"); sp.set("y", "0")
    anchor.append(sp)
    ph = OxmlElement("wp:positionH"); ph.set("relativeFrom", "page")
    off = OxmlElement("wp:posOffset"); off.text = str(int(x0 * EMU_PER_PT)); ph.append(off)
    anchor.append(ph)
    pv = OxmlElement("wp:positionV"); pv.set("relativeFrom", "page")
    off2 = OxmlElement("wp:posOffset"); off2.text = str(int(y0 * EMU_PER_PT)); pv.append(off2)
    anchor.append(pv)
    for tag in ("wp:extent", "wp:effectExtent", "wp:docPr", "wp:cNvGraphicFramePr",
                "a:graphic"):
        el = inline.find(qn(tag))
        if el is not None:
            anchor.append(el)
    wrap = OxmlElement("wp:wrapNone")
    docpr = anchor.find(qn("wp:docPr"))
    if docpr is not None:
        docpr.set("id", str(anchor_id))
    anchor.insert(7 if len(anchor) > 7 else len(anchor), wrap)
    # keep schema order: extent, effectExtent, wrapNone, docPr, cNvGraphicFramePr, graphic
    orderd = ["wp:simplePos", "wp:positionH", "wp:positionV", "wp:extent",
              "wp:effectExtent", "wp:wrapNone", "wp:docPr", "wp:cNvGraphicFramePr",
              "a:graphic"]
    children = []
    for t in orderd:
        for ch in list(anchor):
            if ch.tag == qn(t):
                children.append(ch)
                anchor.remove(ch)
    for ch in children:
        anchor.append(ch)
    return anchor


# --------------------------------------------------------------------------- #
# main exporter
# --------------------------------------------------------------------------- #
class DocxExporter:
    def __init__(self, rec, *, pages=None, flow=False, include_images=True,
                 include_vector=True, include_tables=True, scanned_text=False,
                 progress=None):
        self.rec = rec
        self.doc_pdf = rec["doc"]
        self.pages = pages or list(range(self.doc_pdf.page_count))
        self.flow = bool(flow)
        self.include_images = include_images
        self.include_vector = include_vector
        self.include_tables = include_tables
        self.scanned_text = scanned_text
        self.progress = progress
        self.document = Document()
        self._anchor_id = 1
        self.notes = []
        self._setup_base_styles()

    # ------------------------------------------------------------------ setup
    def _setup_base_styles(self):
        st = self.document.styles["Normal"]
        st.font.name = "Arial"
        st.font.size = Pt(11)
        st.paragraph_format.space_after = Pt(0)
        st.paragraph_format.space_before = Pt(0)

    def _next_id(self) -> int:
        self._anchor_id += 1
        return self._anchor_id

    def _page_paragraph(self, page):
        """One paragraph per page carrying every anchored object."""
        if self.flow:
            return None
        p = self.document.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = Pt(1)
        ppr = p._p.get_or_add_pPr()
        rpr = ppr.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            ppr.append(rpr)
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "2"); rpr.append(sz)
        return p

    def _add_anchor_paragraph(self, xml: str):
        """Append a full <w:p> that contains a single drawing anchor."""
        node = _parse(xml)
        self.document.element.body.append(node)
        return node

    # ---------------------------------------------------------------- export
    def export(self) -> bytes:
        first = self.doc_pdf[self.pages[0]]
        for i, pno in enumerate(self.pages):
            page = self.doc_pdf[pno]
            if self.flow:
                self._export_flow_page(page)
            else:
                self._export_absolute_page(page, first_section=(i == 0))
            if self.progress:
                try:
                    self.progress(i + 1, len(self.pages))
                except Exception:
                    pass
        buf = io.BytesIO()
        self.document.save(buf)
        return buf.getvalue()

    # -------------------------------------------------------------- sections
    def _configure_section(self, section, page):
        w, h = page.rect.width, page.rect.height
        section.page_width = Emu(int(w * EMU_PER_PT))
        section.page_height = Emu(int(h * EMU_PER_PT))
        for attr in ("left_margin", "right_margin", "top_margin", "bottom_margin",
                     "header_distance", "footer_distance", "gutter"):
            try:
                setattr(section, attr, Emu(0))
            except Exception:
                pass

    # -------------------------------------------------------- absolute layout
    def _export_absolute_page(self, page, first_section=False):
        if first_section:
            section = self.document.sections[0]
        else:
            section = self.document.add_section(WD_SECTION.NEW_PAGE)
        self._configure_section(section, page)

        spans, lines = self._page_lines(page)
        images = self._page_images(page)
        tables = self._page_tables(page) if self.include_tables else []
        table_rects = [fitz.Rect(t["bbox"]) for t in tables]

        # ---- images ---------------------------------------------------------
        if self.include_images:
            for img in images:
                self._add_floating_image(img["rect"], img["bytes"], page)

        # ---- text lines as floating text boxes ------------------------------
        for ln in lines:
            r = fitz.Rect(ln["bbox"])
            if any(r.intersects(tr) and (r & tr).get_area() > 0.5 * r.get_area()
                   for tr in table_rects):
                continue                                  # drawn by the table
            runs = _runs_xml(ln["spans"])
            if not runs.strip():
                continue
            rot = 0
            if ln.get("dir") and abs(ln["dir"][0]) < 0.35:      # vertical text
                rot = 5400000 if ln["dir"][1] < 0 else 16200000
            top = r.y0 - max(0.6, (r.height - max(
                [float(s.get("size") or 10) for s in ln["spans"]] or [10])) * 0.35)
            box_h = max(r.height * 1.35, max([float(s.get("size") or 10)
                                              for s in ln["spans"]] or [10]) * 1.32)
            node = _parse(_with_ns(_textbox_xml((r.x0 - 1.0, top, r.x1 + 2.0, top + box_h),
                                                runs, rot=rot, anchor_id=self._next_id(),
                                                name="Text")))
            self.document.element.body.append(node)

        # ---- tables ---------------------------------------------------------
        for t in tables:
            self._add_table(page, t)

        # ---- vector rules (thin rectangles / lines) --------------------------
        if self.include_vector:
            for d in self._page_rules(page):
                self._add_rule(d)

        # ---- scanned page without a text layer ------------------------------
        if not any(l["spans"] for l in lines) and self.scanned_text:
            for line_xml, _ in self._ocr_line_boxes(page):
                self.document.element.body.append(_parse(line_xml))
        elif not any(l["spans"] for l in lines) and not self.include_images:
            self.notes.append(f"page {page.number + 1} has no text layer (scan)")

    # ------------------------------------------------------------- flow mode
    def _export_flow_page(self, page):
        if page.number:
            section = self.document.add_section(WD_SECTION.NEW_PAGE)
        else:
            section = self.document.sections[0]
        w, h = page.rect.width, page.rect.height
        section.page_width = Emu(int(w * EMU_PER_PT))
        section.page_height = Emu(int(h * EMU_PER_PT))
        section.left_margin = section.right_margin = Pt(56)
        section.top_margin = section.bottom_margin = Pt(56)
        blocks = page.get_text("dict").get("blocks", [])
        if not page.get_text("text").strip() and self.scanned_text:
            words = (self.rec.get("ocr", {}) or {}).get(page.number) or []
            if words:
                text = " ".join(w.get("text", "") for w in words)
                p = self.document.add_paragraph(text)
                p.style.font.size = Pt(11)
        for block in blocks:
            if block.get("type", 0) != 0:
                continue
            _page_spans = [sp for b in blocks if b.get("type", 0) == 0
                           for l in b.get("lines", []) for sp in l.get("spans", [])]
            try:
                from core.textutil import filter_overlay_spans
                _ok_ids = {id(x) for x in filter_overlay_spans(_page_spans)}
            except Exception:
                _ok_ids = None
            for line in block.get("lines", []):
                para = self.document.add_paragraph()
                for sp in line.get("spans", []):
                    if not sp.get("text"):
                        continue
                    if _ok_ids is not None and id(sp) not in _ok_ids:
                        continue
                    run = para.add_run(sp["text"].replace("\t", "    "))
                    run.font.size = Pt(float(sp.get("size") or 11))
                    run.font.name = word_font(sp.get("font", ""), int(sp.get("flags") or 0))
                    _sfam = script_word_font(sp.get("text", ""))
                    if _sfam:
                        _set_cs_font(run, _sfam, float(sp.get("size") or 11))
                    run.font.color.rgb = RGBColor.from_string(_color_hex(sp.get("color", 0)))
                    flags = int(sp.get("flags") or 0)
                    run.bold = bool(flags & 16)
                    run.italic = bool(flags & 2)
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.space_before = Pt(0)

    # --------------------------------------------------------------- helpers
    def _page_lines(self, page):
        """(spans, lines) with merged in-line spans, reading order.

        Spans belonging to a shaped write are de-duplicated first: the glyph run
        (lossy Unicode for Indic clusters) is shadowed by the invisible search
        layer written on top of it, so the DOCX gets the *correct* text.
        """
        spans, lines = [], []
        dct = page.get_text("dict")
        for block in dct.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                keep = []
                for sp in line.get("spans", []):
                    if sp.get("text", "") == "":
                        continue
                    keep.append(sp)
                    spans.append(sp)
                if keep:
                    bb = fitz.Rect(keep[0]["bbox"])
                    for sp in keep[1:]:
                        bb |= fitz.Rect(sp["bbox"])
                    lines.append({"bbox": list(bb), "spans": keep,
                                  "dir": line.get("dir", (1, 0))})
        try:
            from core.textutil import filter_overlay_spans
            keep_ids = {id(x) for x in filter_overlay_spans(spans)}
            if len(keep_ids) != len(spans):
                spans = [x for x in spans if id(x) in keep_ids]
                new_lines = []
                for ln in lines:
                    keep = [x for x in ln["spans"] if id(x) in keep_ids]
                    if not keep:
                        continue
                    bb = fitz.Rect(keep[0]["bbox"])
                    for sp in keep[1:]:
                        bb |= fitz.Rect(sp["bbox"])
                    new_lines.append({"bbox": list(bb), "spans": keep,
                                      "dir": ln.get("dir", (1, 0))})
                lines = new_lines
        except Exception:
            pass
        lines.sort(key=lambda l: (round(l["bbox"][1], 1), l["bbox"][0]))
        return spans, lines

    def _page_images(self, page):
        out = []
        for inf in page.get_image_info(xrefs=True):
            bb = fitz.Rect(inf.get("bbox", (0, 0, 0, 0)))
            if bb.is_empty or bb.width < 4 or bb.height < 4 or not inf.get("xref"):
                continue
            try:
                raw = self.doc_pdf.extract_image(inf["xref"])
            except Exception:
                continue
            data = raw.get("image")
            if not data:
                continue
            if raw.get("ext") in ("jpx", "jp2"):
                continue                                    # not supported by Word
            out.append({"rect": [bb.x0, bb.y0, bb.x1, bb.y1], "bytes": data,
                        "ext": raw.get("ext")})
        return out

    def _page_tables(self, page):
        """Detected tables: bbox + rows/cols/cells + per-cell text."""
        if cv2_tables_disabled():
            return []
        try:
            found = page.find_tables()
        except Exception:
            return []
        out = []
        for t in (found.tables if found else []):
            try:
                data = t.extract()
                rows = t.row_count
                cols = t.col_count
                if rows < 1 or cols < 1:
                    continue
                # column boundaries from the first row's cells
                grid = []
                for cell in t.cells[:cols]:
                    if cell:
                        grid.append((cell[0], cell[2]))
                bbox = t.bbox
                out.append({"bbox": list(bbox), "rows": rows, "cols": cols,
                            "data": data, "grid": grid, "page": page})
            except Exception:
                continue
        return out

    def _add_table(self, page, t):
        cols = max(1, t["cols"])
        rows = max(1, t["rows"])
        table = self.document.add_table(rows=rows, cols=cols)
        table.style = "Table Grid"
        table.autofit = False
        x0, y0, x1, y1 = t["bbox"]
        grid = t["grid"] or [(x0 + (x1 - x0) * i / cols, x0 + (x1 - x0) * (i + 1) / cols)
                             for i in range(cols)]
        widths = [max(8.0, grid[i][1] - grid[i][0]) if i < len(grid) else (x1 - x0) / cols
                  for i in range(cols)]
        data = t.get("data") or []
        size = 10.0
        for ri in range(rows):
            for ci in range(cols):
                cell = table.cell(ri, ci)
                txt = ""
                if ri < len(data) and data[ri] and ci < len(data[ri]):
                    txt = (data[ri][ci] or "").replace("\n", " ").strip()
                cell.text = txt
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.space_before = Pt(0)
                    for run in p.runs:
                        run.font.size = Pt(size)
                        run.font.name = "Arial"
                cell.width = Emu(int(widths[ci] * EMU_PER_PT))
        # float the table at the PDF position
        tbl_pr = table._tbl.tblPr
        pos = OxmlElement("w:tblpPr")
        for k, v in (("leftFromText", "0"), ("rightFromText", "0"), ("topFromText", "0"),
                     ("bottomFromText", "0")):
            pos.set(qn("w:" + k), v)
        pos.set(qn("w:vertAnchor"), "page")
        pos.set(qn("w:horzAnchor"), "page")
        pos.set(qn("w:tblpX"), str(int(x0 * 20)))          # twips
        pos.set(qn("w:tblpY"), str(int(y0 * 20)))
        tbl_pr.append(pos)
        for ri, row in enumerate(table.rows):
            try:
                h_pt = (y1 - y0) / rows
                row.height = Pt(max(8.0, h_pt))
            except Exception:
                pass

    def _page_rules(self, page):
        """Long thin vector graphics (rules / lines / table borders)."""
        out = []
        try:
            drawings = page.get_drawings()
        except Exception:
            return out
        parea = page.rect.get_area() or 1
        for d in drawings:
            r = fitz.Rect(d.get("rect", (0, 0, 0, 0)))
            if r.is_empty or r.is_infinite:
                continue
            area = r.get_area()
            if area < 25 or area > 0.35 * parea:
                continue
            if r.height <= 2.2 and r.width >= 12:                 # horizontal rule
                out.append({"rect": [r.x0, r.y0, r.x1, max(r.y1, r.y0 + 0.8)],
                            "color": _draw_color(d), "kind": "hrule"})
            elif r.width <= 2.2 and r.height >= 12:               # vertical rule
                out.append({"rect": [r.x0, r.y0, max(r.x1, r.x0 + 0.8), r.y1],
                            "color": _draw_color(d), "kind": "vrule"})
        return out[:400]

    def _add_rule(self, d):
        x0, y0, x1, y1 = d["rect"]
        runs = ('<w:r><w:rPr><w:sz w:val="2"/></w:rPr><w:t xml:space="preserve"> </w:t></w:r>')
        xml = _textbox_xml((x0, y0, x1, y1), runs, fill="%s" % d["color"],
                           anchor_id=self._next_id(), name="Rule", wrap="none")
        self.document.element.body.append(_parse(_with_ns(xml)))

    def _add_floating_image(self, rect, data: bytes, page):
        try:
            run = self.document.add_paragraph().add_run()
            w_pt = max(1.0, rect[2] - rect[0])
            h_pt = max(1.0, rect[3] - rect[1])
            inline = run.add_picture(io.BytesIO(data), width=Emu(int(w_pt * EMU_PER_PT)),
                                     height=Emu(int(h_pt * EMU_PER_PT)))
            drawing = inline._inline.getparent()
            anchor = _anchor_wrap(inline._inline, rect, self._next_id())
            drawing.remove(inline._inline)
            drawing.append(anchor)
        except Exception as exc:
            self.notes.append(f"image skipped: {exc}")

    def _ocr_line_boxes(self, page):
        """OCR lines of a scanned page -> text box XML."""
        words = (self.rec.get("ocr", {}) or {}).get(page.number) or []
        if not words:
            return []
        lines = {}
        for w in words:
            if not (w.get("text") or "").strip():
                continue
            cy = round((w["bbox"][1] + w["bbox"][3]) / 2, 0)
            key = None
            for k in lines:
                if abs(k - cy) <= 4:
                    key = k
                    break
            key = key if key is not None else cy
            lines.setdefault(key, []).append(w)
        out = []
        for cy in sorted(lines):
            ws = sorted(lines[cy], key=lambda w: w["bbox"][0])
            x0 = min(w["bbox"][0] for w in ws)
            y0 = min(w["bbox"][1] for w in ws)
            x1 = max(w["bbox"][2] for w in ws)
            y1 = max(w["bbox"][3] for w in ws)
            size = max(4.0, (y1 - y0) * 0.78)
            color = ws[0].get("color") or [0, 0, 0]
            runs = (f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/>'
                    f'<w:color w:val="{_color_hex(color)}"/>'
                    f'<w:sz w:val="{max(2, int(round(size * 2)))}"/></w:rPr>'
                    f'<w:t xml:space="preserve">{_esc(" ".join(w["text"] for w in ws))}</w:t></w:r>')
            xml = _textbox_xml((x0, y0 - 1, x1 + 4, y0 - 1 + size * 1.35), runs,
                               anchor_id=self._next_id(), name="OCR")
            out.append((_with_ns(xml), (x0, y0, x1, y1)))
        return out


def _with_ns(xml: str) -> str:
    """Inject the namespace declarations into the root <w:p> element."""
    if xml.startswith("<w:p>"):
        return "<w:p " + NSDECL + ">" + xml[len("<w:p>"):]
    if xml.startswith("<w:p "):
        return xml
    return xml


def cv2_tables_disabled():
    return False


def _draw_color(d) -> str:
    try:
        col = d.get("color") or d.get("fill")
        if isinstance(col, (tuple, list)):
            return "%02X%02X%02X" % tuple(int(max(0.0, min(1.0, float(c))) * 255) for c in col[:3])
    except Exception:
        pass
    return "000000"


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def export_docx(rec, **kw) -> bytes:
    return DocxExporter(rec, **kw).export()
