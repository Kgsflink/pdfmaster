"""
Editing engine: everything that changes the PDF.

Contents
--------
* ``insert_styled_text``   – write text with the *original* font/size/colour
* ``replace_in_page``      – the FIXED find & replace engine
* ``edit_span`` / ``replace_region`` – in-place text editing
* object model + move / resize / rotate / delete / duplicate (text, images, icons)
* icon library (vector) + image & stamp insertion
* annotations (highlight, underline, strike-out, squiggly, notes, free text,
  rectangles, ellipses, lines, arrows, freehand ink)
* erasing (white-out, redaction, inpaint object removal, text-only, image-only)
* page operations (rotate, delete, insert, duplicate, move, crop, merge,
  split, watermark, page numbers, compress)
* undo / redo (page-level snapshots, whole-document snapshots for page ops)

The three bugs of the first version are fixed here:
1. **Replace ate the neighbours** — replacements now redact only the matched
   glyph boxes (``apply_redactions`` per character) instead of a padded box that
   also swallowed the next letters.
2. **Replacements did not fit / ran past the margin** — the engine measures the
   text, knows the space up to the next span on the line, and shrinks the font
   only as much as necessary (or re-flows the whole span when the match covers
   it).
3. **Original fonts/characters were lost** (everything became Helvetica and
   non-Latin text became "?") — ``FontPool`` re-uses the PDF's own embedded
   font when it has the needed glyphs, else a matching system font.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid

import pymupdf as fitz
from PIL import Image

from . import matcher
from .matcher import (GChar, Match, find_matches, fold_char, line_window,
                      ocr_chars, page_chars)
from .textutil import (FontPool, family_of_font, font_root, int_to_rgb, map_font,
                       needs_shaping, prepare_text, script_font_for, shaped_width,
                       write_script_block, write_shaped_text,
                       needs_unicode_font, parse_color, rgb_to_hex, sanitize_text,
                       style_font, text_width, write_text)

# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _rgb(c, default=(0, 0, 0)):
    return parse_color(c, default)


def page_bg_color(page, rect) -> tuple:
    """Dominant colour inside a rect (used to erase text on coloured scans)."""
    try:
        r = fitz.Rect(rect)
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), clip=r)
        if pix.width < 2 or pix.height < 2:
            return (1, 1, 1)
        samples = pix.samples
        step = max(1, len(samples) // (3 * 4000))
        best, best_n = (1.0, 1.0, 1.0), 0
        counts = {}
        for i in range(0, len(samples) - 2, 3 * step):
            r_, g_, b_ = samples[i], samples[i + 1], samples[i + 2]
            key = (r_ >> 4, g_ >> 4, b_ >> 4)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > best_n:
                best_n = counts[key]
                best = (r_ / 255.0, g_ / 255.0, b_ / 255.0)
        return best
    except Exception:
        return (1, 1, 1)


def page_scale(page) -> float:
    """Average of the page's rotation-independent scale factors."""
    try:
        return (abs(page.rotation_matrix.a) + abs(page.rotation_matrix.d)) / 2.0 or 1.0
    except Exception:
        return 1.0


def image_regions(page, min_side: float = 45.0, min_area_ratio: float = 0.004):
    """Significant embedded-image areas (merged) in PDF coordinates."""
    try:
        infos = page.get_image_info(xrefs=True)
    except Exception:
        return []
    parea = page.rect.get_area() or 1.0
    boxes = []
    for inf in infos:
        r = fitz.Rect(inf.get("bbox", (0, 0, 0, 0)))
        if r.is_empty or r.is_infinite:
            continue
        if r.width < min_side or r.height < min_side:
            continue
        if r.get_area() / parea < min_area_ratio:
            continue
        boxes.append(r)
    merged: list = []
    for r in boxes:
        for m in merged:
            if not (m & r).is_empty:
                m |= r
                break
        else:
            merged.append(r)
    return merged


def page_needs_ocr(page) -> bool:
    """Pages without a text layer, or pages that embed sizeable images."""
    if not page.get_text("text").strip():
        return True
    return bool(image_regions(page))


# --------------------------------------------------------------------------- #
# Redaction helpers
# --------------------------------------------------------------------------- #
def draw_under(page, x0, x1, baseline, fontsize, color=(0, 0, 0), width=None):
    """Vector underline under one text line (baseline origin)."""
    try:
        page.draw_line((x0, baseline + fontsize * 0.14), (x1, baseline + fontsize * 0.14),
                       color=color, width=float(width or max(0.5, fontsize * 0.05)),
                       overlay=True)
    except Exception:
        pass


def underline_in_box(page, box, color=(0, 0, 0)):
    """Underline every text line inside a box (after insert_textbox)."""
    drawn = 0
    try:
        d = page.get_text("dict", clip=fitz.Rect(box) + (-1, -1, 1, 1))
    except Exception:
        return 0
    for block in d.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            lb = fitz.Rect(line["bbox"])
            fs = max(float(s.get("size") or 10) for s in spans)
            draw_under(page, lb.x0, lb.x1, lb.y1 - fs * 0.06, fs, color)
            drawn += 1
    return drawn


def apply_redactions(page, *, text=True, images=False, line_art=False, keep=False):
    """apply_redactions with explicit, version-tolerant flags."""
    if keep:
        return False
    try:
        return page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_REMOVE if images else fitz.PDF_REDACT_IMAGE_NONE,
            graphics=(fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED if line_art
                      else fitz.PDF_REDACT_LINE_ART_NONE),
            text=(fitz.PDF_REDACT_TEXT_REMOVE if text else fitz.PDF_REDACT_TEXT_KEEP))
    except (AttributeError, TypeError):
        try:
            return page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_REMOVE if images else fitz.PDF_REDACT_IMAGE_NONE)
        except TypeError:
            return page.apply_redactions()


def redact_rects(page, rects, *, text=True, images=False, line_art=False, fill=None):
    if not rects:
        return False
    for r in rects:
        page.add_redact_annot(fitz.Rect(r), fill=fill)
    return apply_redactions(page, text=text, images=images, line_art=line_art)


def char_erase_rects(chars) -> list:
    """Glyph-precise erase boxes: horizontally shrunk so neighbouring glyphs
    (which share the span) are guaranteed to survive."""
    out = []
    for c in chars:
        w = max(0.05, c.x1 - c.x0)
        pad = min(0.45, w * 0.18)
        out.append(fitz.Rect(c.x0 + pad, c.y0, c.x1 - pad, c.y1))
    return out


def erase_ocr_words(page, words, *, fill="auto", inpaint=False, engine=None):
    """Cover OCR (image) words: solid background or real inpainting."""
    import fitz as _f
    for w in words:
        if not (w.get("text") or "").strip():
            continue
        r = _f.Rect(w["bbox"]) + (-1.0, -1.0, 1.0, 1.5)
        if inpaint and engine is not None and engine.available_kind != "none":
            try:
                engine.inpaint_page_region(page, r)
                continue
            except Exception:
                pass
        try:
            fill_rgb = w.get("bg") if fill == "auto" and w.get("bg") else None
            if fill_rgb is None:
                fill_rgb = page_bg_color(page, r) if fill == "auto" else (1, 1, 1)
            page.draw_rect(r, color=None, fill=tuple(fill_rgb), overlay=True, width=0)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Styled text insertion
# --------------------------------------------------------------------------- #
def insert_styled_text(page, doc, pool: FontPool, x, baseline, text, style,
                       *, size=None, max_width=None, color=None, min_size=3.5,
                       shrink_to_fit=True, allow_grow=False):
    """Insert ``text`` at (x, baseline) keeping ``style`` (font/size/colour).

    Returns a dict with the geometry actually used.
    """
    style = style or {}
    size = float(size or style.get("size") or 11.0)
    family = style.get("_family") or font_root(map_font(style.get("font", ""),
                                                       style.get("flags", 0)))
    _flags = int(style.get("flags") or 0)
    bold = bool(_flags & 16) or "bold" in (style.get("font") or "").lower()
    italic = bool(_flags & 2) or any(k in (style.get("font") or "").lower()
                                     for k in ("italic", "oblique"))
    fontname = style.get("_fontname")
    fontfile = style.get("_fontfile")
    note = style.get("_font_note", "given")
    if not fontname:
        span_like = {"font": style.get("font", ""), "flags": style.get("flags", 0)}
        fontname, fontfile, note = pool.resolve(doc, page, span_like, text)
    rgb = color or style.get("_rgb") or int_to_rgb(style.get("color", 0))
    # ---------------------------------------------------------------- complex
    # scripts (Hindi / Devanagari, Arabic, Thai …) must be *shaped*: drawing
    # them character by character produced "हिन ् दी" instead of "हिन्दी".
    # NOTE: this has to happen *before* any sanitising, otherwise the Indic
    # characters are already replaced by "?" and nothing is left to shape.
    if needs_shaping(text):
        sfont = fontfile or script_font_for(text, bold=bold, italic=italic, family=family)
        if sfont:
            width = shaped_width(text, sfont, size)
            if shrink_to_fit and max_width and width > max_width > 4:
                target = max(min_size, size * (max_width / width))
                if target < size:
                    size = target
                    width = shaped_width(text, sfont, size)
            res = write_shaped_text(page, x, baseline, text, sfont, size, rgb)
            res.update({"font": sfont, "font_note": "shaped", "text": text})
            return res
    if needs_unicode_font(text) and not fontfile:
        text2, note2 = sanitize_text(text), "sanitized"
        if text2 != text:
            text = text2
            note = note2
    width = text_width(text, fontname, fontfile, size)
    if shrink_to_fit and max_width and width > max_width > 4:
        target = max(min_size, size * (max_width / width))
        if target < size:
            size = target
            width = text_width(text, fontname, fontfile, size)
    try:
        write_text(page, (x, baseline), text, fontname, fontfile, size, rgb)
    except Exception:
        write_text(page, (x, baseline), text, map_font(style.get("font", ""),
                                                       style.get("flags", 0)), None,
                   size, rgb)
        note = "base14-fallback"
    return {"x": x, "baseline": baseline, "size": size, "width": width,
            "font": fontname, "font_note": note, "text": text}


def raw_span_text(span: dict) -> str:
    """Text of a span coming from ``get_text("rawdict")`` (no "text" key there)."""
    if span.get("text"):
        return span["text"]
    return "".join(ch.get("c", "") for ch in (span.get("chars") or []))


def style_from_span(span: dict) -> dict:
    flags = span.get("flags", 0)
    return {"size": float(span.get("size") or 11.0), "font": span.get("font", ""),
            "flags": flags, "color": span.get("color", 0)}


# --------------------------------------------------------------------------- #
# REPLACE ENGINE (fixed)
# --------------------------------------------------------------------------- #
def apply_case_style(original: str, replacement: str, enabled: bool = True) -> str:
    """Keep the ALL-CAPS / all-lower style of the replaced text."""
    if not enabled or not replacement:
        return replacement
    letters = [c for c in original if c.isalpha()]
    if not letters:
        return replacement
    if all(c.isupper() for c in letters) and len(letters) > 1:
        return replacement.upper()
    if all(c.islower() for c in letters):
        return replacement.lower()
    return replacement


def _span_coverage(span_chars, match_chars) -> float:
    """How much of the span's non-space text the match covers (0..1)."""
    span_ns = [c for c in span_chars if not c.is_space]
    if not span_ns:
        return 1.0
    hit = {id(c) for c in match_chars}
    inside = [c for c in span_ns if id(c) in hit]
    return len(inside) / len(span_ns)


def replace_in_page(rec, page, pno, needle, repl, opts=None) -> dict:
    """Replace ``needle`` in the text layer and/or the OCR layer of one page.

    Returns ``{"count": n, "text_hits": n, "ocr_hits": n, "details": [...],
    "warnings": [...]}``.
    """
    opts = opts or {}
    doc = rec["doc"]
    pool = rec["font_pool"]
    case_sensitive = bool(opts.get("case_sensitive"))
    whole_word = bool(opts.get("whole_word"))
    regex = bool(opts.get("regex"))
    use_text = opts.get("use_text", True)
    use_ocr = opts.get("use_ocr", True)
    mode = (opts.get("mode") or "auto").lower()
    case_preserve = opts.get("case_preserve", True)
    size_scale = min(3.0, max(0.3, float(opts.get("size_scale") or 1.0)))
    font_choice = opts.get("font") or "auto"
    remove_lines = bool(opts.get("remove_lines"))
    inpaint = bool(opts.get("inpaint"))
    engine = opts.get("inpaint_engine")
    max_hits = int(opts.get("max_hits") or 3000)

    details, warnings = [], []
    text_hits = ocr_hits = 0

    fs_flags = dict(case_sensitive=case_sensitive, whole_word=whole_word, regex=regex,
                    max_hits=max_hits)

    # ---- fast pre-filter: don't parse pages that cannot contain the needle ----
    if not regex and not (opts.get("skip_prefilter")):
        try:
            plain = page.get_text("text")
        except Exception:
            plain = ""
        hay = plain if case_sensitive else plain.lower()
        tokens = [t for t in (needle if case_sensitive else needle.lower()).split() if t]
        if tokens:
            has = all(t in hay for t in tokens)
            if not has and not (use_ocr and rec.get("ocr", {}).get(pno)):
                return {"count": 0, "text_hits": 0, "ocr_hits": 0, "details": [],
                        "warnings": [], "skipped": True}

    # ------------------------------------------------------------------ TEXT
    t_chars = page_chars(page, case_sensitive=False)
    t_matches = find_matches(t_chars, needle, **fs_flags) if (use_text and t_chars) else []

    # ------------------------------------------------------------------- OCR
    words = rec.get("ocr", {}).get(pno) or []
    o_chars = ocr_chars(words) if words else []
    o_matches = find_matches(o_chars, needle, **fs_flags) if (use_ocr and o_chars) else []

    # --- de-duplicate: a text-layer hit that also exists in the pixel layer -----
    # (the pixel copy must be erased, but the replacement is written only once,
    #  by the text layer — this is what caused doubled/overlapping text before)
    pixel_only: list = []
    real_ocr: list = []
    for om in o_matches:
        dup = False
        for tm in t_matches:
            if om.overlaps(tm, tol=2.0):
                dup = True
                break
        if dup:
            pixel_only.append(om)
        else:
            real_ocr.append(om)

    skip_rects = [fitz.Rect(r) for r in (opts.get("skip_rects") or [])]
    if skip_rects:
        def _skipped(m):
            mr = fitz.Rect(m.rect)
            return any((mr & sr).get_area() > 0.25 * max(1.0, mr.get_area()) for sr in skip_rects)
        t_matches = [m for m in t_matches if not _skipped(m)]
        o_matches = [m for m in o_matches if not _skipped(m)]

    # -------------------------------------------------------- TEXT layer edits
    if t_matches:
        by_line: dict = {}
        for m in t_matches:
            for c in m.chars:
                by_line.setdefault((c.block, c.line), []).append(m)
        line_chars: dict = {}
        for c in t_chars:
            line_chars.setdefault((c.block, c.line), []).append(c)
        for k in line_chars:
            line_chars[k].sort(key=lambda c: (c.x0, c.cindex))
        text_right = max([c.x1 for c in t_chars] + [page.rect.width - 30.0])

        redact: list = []
        inserts: list = []
        for key, mlist in by_line.items():
            chars = line_chars.get(key) or []
            if not chars:
                continue
            cmap: dict = {}
            for m in mlist:
                for c in m.chars:
                    cmap[id(c)] = m
            hit_chars = [c for c in chars if id(c) in cmap]
            if not hit_chars:
                continue
            hit_ids = {id(c) for c in hit_chars}
            start_x = min(c.x0 for c in hit_chars)
            first = min(hit_chars, key=lambda c: (c.x0, c.cindex))
            style = style_from_span(first.span_ref or {})
            size = float(style.get("size") or 11.0)
            baseline = first.origin[1] if first.origin else first.y1
            if font_choice in ("helv", "tiro", "cour"):
                style["font"] = {"helv": "Helvetica", "tiro": "Times-Roman",
                                 "cour": "Courier"}[font_choice]
                style["flags"] = 0
            style["_family"] = family_of_font(style.get("font", ""), style.get("flags", 0))

            # ---- runs: contiguous matched character groups on this line -------
            runs: list = []            # [(first_char, last_char, replacement_text, after_x|None)]
            tail = [c for c in chars if c.x0 >= start_x - 0.01]
            in_run = False
            for i, c in enumerate(tail):
                m = cmap.get(id(c))
                if m is not None:
                    if not in_run:
                        nxt = None
                        for later in tail[i + 1:]:
                            if id(later) not in hit_ids and not later.is_space:
                                nxt = later.x0
                                break
                        runs.append([c, c, apply_case_style(m.text, repl, case_preserve), nxt])
                        in_run = True
                    else:
                        runs[-1][1] = c
                else:
                    in_run = False

            # ---- decide surgical (no shift) vs re-flow (shift the tail) ------
            repl_width = max(text_width(r[2], map_font(style.get("font", ""), style.get("flags", 0)),
                                        None, size * size_scale) for r in runs)
            matched_w = max(r[1].x1 - r[0].x0 for r in runs)
            slack = max([(r[3] - r[1].x1) if r[3] else (text_right - r[1].x1) for r in runs] + [0.0])
            need_shift = repl_width > matched_w + slack + 0.5
            use_reflow = (mode == "reflow") or (mode == "auto" and need_shift)

            # rebuild the tail text (matched runs replaced once each)
            parts, seen = [], set()
            for c in tail:
                m = cmap.get(id(c))
                if m is not None:
                    if id(m) not in seen:
                        seen.add(id(m))
                        parts.append(apply_case_style(m.text, repl, case_preserve))
                else:
                    parts.append(c.raw)
            new_tail = re.sub(r" {2,}", " ", "".join(parts)).rstrip()
            old_tail_w = (tail[-1].x1 - start_x) if tail else 0.0
            avail = max(12.0, text_right - start_x + 6.0)

            if use_reflow:
                tail_end = max(c.x1 for c in tail)
                redact.append(fitz.Rect(start_x - 0.6, min(c.y0 for c in tail),
                                        tail_end + 0.8, max(c.y1 for c in tail)))
                ins_size = size * size_scale
                if needs_shaping(new_tail):
                    _sf = script_font_for(new_tail)
                    w = shaped_width(new_tail, _sf, ins_size) if _sf else 0.0
                else:
                    w = text_width(new_tail, map_font(style.get("font", ""),
                                                      style.get("flags", 0)), None, ins_size)
                if w > avail and w > 0:               # only shrink as much as needed
                    ins_size = max(size * 0.6, ins_size * avail / w)
                inserts.append({"text": new_tail, "x": start_x, "baseline": baseline,
                                "style": dict(style), "size": ins_size, "width": avail,
                                "mode": "reflow",
                                "match": " | ".join(r[2] for r in runs)})
                details.append({"mode": "reflow", "match": " | ".join(r[2] for r in runs)[:70],
                                "line": new_tail[:70], "size": round(ins_size, 1),
                                "fit": round(avail, 1)})
            else:
                for r in runs:
                    redact.extend(char_erase_rects([c for c in tail
                                                    if id(c) in hit_ids and
                                                    r[0].x0 - 0.1 <= c.x0 <= r[1].x1 + 0.1]))
                    avail_r = (r[3] - r[0].x0) if r[3] else max(12.0, text_right - r[0].x0)
                    ins_size = size * size_scale
                    if needs_shaping(r[2]):
                        # shaped text: measure with the shaper and use the room to
                        # the end of the line (the invisible layer's per-character
                        # boxes are only approximations of the real advances)
                        sfont = script_font_for(r[2])
                        w = shaped_width(r[2], sfont, ins_size) if sfont else 0.0
                        avail_r = max(avail_r, max(12.0, text_right - r[0].x0))
                    else:
                        w = text_width(r[2], map_font(style.get("font", ""),
                                                      style.get("flags", 0)), None, ins_size)
                    if w > avail_r and w > 0:
                        ins_size = max(size * 0.6, ins_size * avail_r / w)
                    inserts.append({"text": r[2], "x": r[0].x0, "baseline": baseline,
                                    "style": dict(style), "size": ins_size,
                                    "width": max(avail_r, 12.0), "mode": "surgical"})
                    details.append({"mode": "surgical", "match": r[2][:70],
                                    "before": r[0].raw + r[1].raw, "size": round(ins_size, 1),
                                    "available": round(avail_r, 1), "needed": round(w, 1)})
            text_hits += 1

        if redact:
            if not redact_rects(page, redact, text=True, images=False,
                                line_art=remove_lines, fill=None):
                warnings.append("redaction failed on this page")
        for ins in inserts:
            style = dict(ins["style"])
            style["_family"] = family_of_font(style.get("font", ""), style.get("flags", 0))
            res = insert_styled_text(page, doc, pool, ins["x"], ins["baseline"],
                                     ins["text"], style, size=ins.get("size"),
                                     max_width=ins.get("width"))
            if res["font_note"] in ("sanitized", "base14-fallback"):
                warnings.append(f"font fallback ({res['font_note']}) for {ins['text'][:30]!r}")
            if res["size"] < float(ins.get("size") or 11) - 0.01:
                warnings.append(f"text reduced to {res['size']:.1f}pt to stay inside the margin")

    # -------------------------------------------------------- OCR layer edits
    if real_ocr:
        ocr_hits += _replace_ocr_matches(rec, page, words, real_ocr, repl, opts,
                                         size_scale, font_choice, warnings,
                                         inpaint=inpaint, engine=engine)

    # ------------------------------------------- pixel erase for duplicated hits
    if pixel_only:
        # NB: pixel_only holds OCR *matches* — the bug here used to be
        # ``words[m.word_index]`` (a Match has no word_index), which crashed the
        # whole request whenever one needle existed in both layers.
        uniq = {}
        for m in pixel_only:
            ch = next((c for c in (m.chars or []) if getattr(c, "word_index", None) is not None),
                      None)
            if ch is not None:
                uniq[ch.word_index] = m
        erase_ocr_words(page, [words[i] for i in uniq if 0 <= i < len(words)],
                        fill="auto", inpaint=inpaint, engine=engine)
        for i in uniq:
            words[i]["text"] = ""   # pixel text is gone; text layer carries the value

    return {"count": text_hits + ocr_hits, "text_hits": text_hits, "ocr_hits": ocr_hits,
            "details": details[:40], "warnings": warnings[:8]}


def _group_ocr_lines(words):
    """OCR words -> visual lines (index lists, left to right, top to bottom)."""
    lines = []
    for i, w in enumerate(words):
        if not (w.get("text") or "").strip():
            continue
        cy = (w["bbox"][1] + w["bbox"][3]) / 2
        h = w["bbox"][3] - w["bbox"][1]
        for L in lines:
            if abs(L["cy"] - cy) < max(3.0, h * 0.55):
                L["idx"].append(i)
                break
        else:
            lines.append({"cy": cy, "idx": [i]})
    lines.sort(key=lambda L: L["cy"])
    for L in lines:
        L["idx"].sort(key=lambda k: words[k]["bbox"][0])
    return lines


def _ocr_em_size(text: str, h: float):
    """Estimate em-size + descender from a tight OCR glyph box."""
    has_asc = any(ch.isupper() or ch.isdigit() or ch in "bdfhklt" for ch in text)
    has_des = any(ch in "gjpqy" for ch in text.lower())
    if has_asc and has_des:
        em, drop = h / 0.95, 0.22 * h / 0.95
    elif has_asc:
        em, drop = h / 0.74, 0.03 * h / 0.74
    elif has_des:
        em, drop = h / 0.74, 0.25 * h / 0.74
    else:
        em, drop = h / 0.54, 0.03 * h / 0.54
    return max(4.0, em), drop


def _replace_ocr_matches(rec, page, words, matches, repl, opts, size_scale,
                         font_choice, warnings, *, inpaint=False, engine=None) -> int:
    """Line re-flow replacement on the OCR (pixel) layer.

    The whole visual line is recomposed and rewritten, so a longer replacement
    pushes the rest of the line right instead of overlapping it — and because
    OCR engines often return a whole line as one "word" (or split a word in
    two), the replacement is spliced by character offset, never by word.
    """
    if not words:
        return 0
    doc = rec["doc"]
    pool = rec["font_pool"]
    case_preserve = opts.get("case_preserve", True)
    lines = _group_ocr_lines(words)

    # char -> (word_index, char_offset) maps for every line
    line_data = []
    for L in lines:
        parts, pos_map = [], []
        for wi in L["idx"]:
            txt = words[wi].get("text") or ""
            if parts:
                parts.append(" ")
                pos_map.append(None)
            off = len("".join(parts))
            parts.append(txt)
            for k in range(len(txt)):
                pos_map.append((wi, k))
        line_data.append({"line": L, "text": "".join(parts), "pos_map": pos_map})

    # sort matches into their lines by character position
    per_line: dict = {}
    for m in matches:
        wi = m.chars[0].word_index
        li = None
        for i, ld in enumerate(line_data):
            if wi in ld["line"]["idx"]:
                li = i
                break
        if li is None:
            per_line.setdefault(-1, []).append(m)
            continue
        ld = line_data[li]
        # offsets of the matched characters inside the line text
        offs = []
        for c in m.chars:
            try:
                offs.append(ld["pos_map"].index((c.word_index, c.word_offset)))
            except ValueError:
                continue
        if not offs:
            per_line.setdefault(-1, []).append(m)
            continue
        per_line.setdefault(li, []).append((min(offs), max(offs), m))

    count = 0
    for li in sorted(per_line, reverse=True):
        if li < 0:
            continue
        ld = line_data[li]
        L = ld["line"]
        idxs = L["idx"]
        edits = per_line[li]
        text = ld["text"]
        pieces = []
        for (a, b, m) in sorted(edits, reverse=True):
            piece = apply_case_style(m.text, repl, case_preserve)
            text = text[:a] + piece + text[b + 1:]
            pieces.append(piece)
            count += 1
        text = re.sub(r"\s{2,}", " ", text).strip()
        first, last = idxs[0], idxs[-1]
        u = fitz.Rect(words[first]["bbox"])
        for k in idxs[1:]:
            u |= fitz.Rect(words[k]["bbox"])
        cover = u + (-1.5, -1.5, 1.5, 2.0)

        if inpaint and engine is not None and getattr(engine, "available_kind", "none") != "none":
            try:
                engine.inpaint_page_region(page, cover)
            except Exception:
                page.draw_rect(cover, color=None, fill=page_bg_color(page, cover),
                               overlay=True, width=0)
        else:
            page.draw_rect(cover, color=None, fill=page_bg_color(page, cover),
                           overlay=True, width=0)

        if not text:
            words[first]["text"] = ""
            for k in idxs[1:]:
                words[k]["text"] = ""
            continue

        src = next((words[k] for k in idxs if words[k].get("color")), words[first])
        flags = 16 if src.get("bold") else 0
        base = {"helv": "Helvetica", "tiro": "Times-Roman", "cour": "Courier"}.get(font_choice, "")
        style = {"size": 0.0, "font": base or "Helvetica", "flags": flags,
                 "_rgb": tuple(src.get("color") or (0, 0, 0)),
                 "_family": family_of_font(base or "Helvetica", flags)}
        if font_choice in ("helv", "tiro", "cour"):
            style["_fontname"] = style_font(font_choice, flags == 16, False)
            style["_fontfile"] = None
        em, drop = _ocr_em_size(text, max(4.0, u.height))
        em *= size_scale
        style["size"] = em
        right = max(u.x1 + 12.0, min(page.rect.width - 12.0,
                                     u.x0 + (u.width * 1.35) + 40.0))
        res = insert_styled_text(page, doc, pool, u.x0 + 1, u.y1 - drop, prepare_text(text),
                                 style, size=em, max_width=max(u.width, page.rect.width - u.x0 - 20))
        if res["font_note"] == "sanitized":
            warnings.append("scan text needed character substitution")
        words[first]["text"] = text
        words[first]["bbox"] = [u.x0, u.y0, u.x0 + max(res["width"], 2.0), u.y1]
        for k in idxs[1:]:
            words[k]["text"] = ""
            words[k]["bbox"] = [u.x0, u.y0, u.x0, u.y1]
    return count


# --------------------------------------------------------------------------- #
# Edit a single span / region (click-to-edit)
# --------------------------------------------------------------------------- #
def edit_span(rec, page, pno, bbox, new_text, opts=None) -> dict:
    """Edit one text span (or OCR word cluster) in place, keeping its style."""
    opts = opts or {}
    doc = rec["doc"]
    pool = rec["font_pool"]
    r = fitz.Rect(bbox)
    kind = opts.get("kind", "text")
    if kind == "ocr":
        words = rec.get("ocr", {}).get(pno) or []
        idxs = [i for i, w in enumerate(words)
                if (w.get("text") or "").strip() and not (fitz.Rect(w["bbox"]) & r).is_empty]
        if not idxs:
            return {"ok": False, "error": "No OCR text at that spot"}
        u = fitz.Rect(words[idxs[0]]["bbox"])
        for i in idxs[1:]:
            u |= fitz.Rect(words[i]["bbox"])
        src = next((words[i] for i in idxs if words[i].get("color")), words[idxs[0]])
        cover = u + (-1.5, -1.5, 1.5, 2.0)
        page.draw_rect(cover, color=None, fill=page_bg_color(page, cover), overlay=True, width=0)
        style = {"font": "Helvetica", "flags": 16 if src.get("bold") else 0,
                 "size": 0.0, "_rgb": tuple(src.get("color") or (0, 0, 0)),
                 "_family": family_of_font("Helvetica", 16 if src.get("bold") else 0)}
        size = opts.get("size")
        if not size:
            size = _ocr_em_size(new_text or "x", max(4.0, u.height))[0]
            size *= min(3.0, max(0.3, float(opts.get("size_scale") or 1.0)))
        fam = opts.get("font")
        if fam in ("helv", "tiro", "cour"):
            style["_fontname"] = style_font(fam, bool(src.get("bold")), bool(opts.get("italic")))
            style["_fontfile"] = None
        if opts.get("color"):
            style["_rgb"] = _rgb(opts["color"], style["_rgb"])
        res = {"size": size, "width": 0}
        if (new_text or "").strip():
            res = insert_styled_text(page, doc, pool, u.x0 + 1, u.y1 - _ocr_em_size(new_text, max(4.0, u.height))[1],
                                     prepare_text(new_text), style, size=size,
                                     max_width=u.width * 1.2)
        words[idxs[0]]["text"] = new_text
        words[idxs[0]]["bbox"] = [u.x0, u.y0, u.x0 + max(res["width"], 2.0), u.y1]
        for i in idxs[1:]:
            words[i]["text"] = ""
        return {"ok": True, "kind": "ocr", "size": size}

    # ---- text layer ---------------------------------------------------------
    dct = page.get_text("rawdict")
    sel_chars: list = []
    sel_span = None
    for block in dct.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sb = fitz.Rect(span["bbox"])
                if raw_span_text(span).strip() and not (sb & r).is_empty:
                    if sel_span is None:
                        sel_span = span
                    for ch in span.get("chars", []):
                        cb = ch.get("bbox")
                        if cb:
                            sel_chars.append(fitz.Rect(cb))
    if not sel_span or not sel_chars:
        return {"ok": False, "error": "No text at that spot"}
    area = sel_chars[0]
    for cb in sel_chars[1:]:
        area |= cb
    area = area | fitz.Rect(sel_span["bbox"])
    style = style_from_span(sel_span)
    size = opts.get("size") or style["size"] * min(3.0, max(0.3, float(opts.get("size_scale") or 1.0)))
    fam = opts.get("font")
    if fam in ("helv", "tiro", "cour"):
        style["_fontname"] = style_font(fam, bool(opts.get("bold", "bold" in map_font(
            style["font"], style["flags"]))), bool(opts.get("italic", False)))
        style["_fontfile"] = None
    if opts.get("color"):
        style["_rgb"] = _rgb(opts["color"])
    redact_rects(page, [area + (-0.4, -0.4, 0.4, 0.4)], text=True, images=False)
    out = {"ok": True, "kind": "text", "size": size}
    if (new_text or "").strip():
        win = {"available": max(8.0, page.rect.width - area.x0 - 6)}
        res = insert_styled_text(page, doc, pool, area.x0, area.y1 - 0.21 * size,
                                 new_text, style, size=size,
                                 max_width=win["available"])
        out = dict(res, ok=True, kind="text")
    return out


def replace_region(rec, page, pno, rect, new_text, opts=None) -> dict:
    """Replace everything inside a dragged rectangle (multi-line)."""
    opts = opts or {}
    doc = rec["doc"]
    pool = rec["font_pool"]
    r = fitz.Rect(rect)
    dct = page.get_text("rawdict")
    targets, first_span = [], None
    for block in dct.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sb = fitz.Rect(span["bbox"])
                inter = sb & r
                if raw_span_text(span).strip() and not inter.is_empty and \
                        inter.get_area() >= 0.3 * max(1.0, sb.get_area()):
                    targets.append(sb + (-0.3, -0.3, 0.3, 0.3))
                    if first_span is None:
                        first_span = span
    ocrws = []
    for w in (rec.get("ocr", {}).get(pno) or []):
        wb = fitz.Rect(w["bbox"])
        if (w.get("text") or "").strip() and not (wb & r).is_empty and \
                (wb & r).get_area() >= 0.3 * max(1.0, wb.get_area()):
            ocrws.append(w)
    if not targets and not ocrws:
        return {"ok": False, "error": "No text inside the selection"}

    if targets:
        redact_rects(page, targets, text=True, images=False,
                     line_art=bool(opts.get("remove_lines")))
    for w in ocrws:
        wb = fitz.Rect(w["bbox"]) + (-1.0, -1.0, 1.0, 1.5)
        page.draw_rect(wb, color=None, fill=page_bg_color(page, wb), overlay=True, width=0)
        w["text"] = ""

    if not (new_text or "").strip():
        return {"ok": True, "removed": len(targets) + len(ocrws), "inserted": False}

    area = fitz.Rect(targets[0]) if targets else fitz.Rect(ocrws[0]["bbox"])
    for sb in (targets[1:] if targets else []):
        area |= fitz.Rect(sb)
    for w in ocrws:
        area |= fitz.Rect(w["bbox"])
    box = fitz.Rect(area.x0, area.y0 - 1, max(area.x1, r.x1), area.y1 + 1)
    if first_span is not None:
        style = style_from_span(first_span)
        base_font = map_font(style["font"], style["flags"])
        size = float(style["size"])
        rgb = int_to_rgb(style["color"])
        bold = "bo" in base_font or base_font.endswith("bi") or bool(style["flags"] & 16)
        italic = "it" in base_font or base_font.endswith("bi") or bool(style["flags"] & 2)
    else:
        src = next((w for w in ocrws if w.get("color")), ocrws[0])
        style = {"font": "Helvetica", "flags": 16 if src.get("bold") else 0, "color": 0}
        rgb = tuple(src.get("color") or (0, 0, 0))
        size = _ocr_em_size(new_text, max(4.0, area.height))[0]
        bold, italic = bool(src.get("bold")), False

    fam = opts.get("font") if opts.get("font") in ("helv", "tiro", "cour") else \
        family_of_font(style.get("font", ""), style.get("flags", 0))
    bold = bool(opts["bold"]) if "bold" in opts else bold
    italic = bool(opts["italic"]) if "italic" in opts else italic
    if opts.get("size"):
        size = float(opts["size"])
    if opts.get("color"):
        rgb = _rgb(opts["color"], rgb)
    fontname = style_font(fam, bold, italic)
    text = prepare_text(new_text, family=fam, bold=bold, italic=italic)
    if needs_shaping(text):
        res = write_script_block(page, box, text, size=size, color=rgb, family=fam,
                                 bold=bold, italic=italic)
        if res.get("ok"):
            return {"ok": True, "removed": len(targets) + len(ocrws), "inserted": True,
                    "fontsize": res.get("fontsize", size), "shaped": True}
        text = sanitize_text(new_text)

    def est(fs):
        lines = 0
        for raw_line in text.split("\n"):
            line = raw_line or " "
            w = text_width(line, fontname, None, fs)
            lines += max(1, int(w / max(20.0, box.width)) + 1)
        return lines * fs * 1.28

    inserted = False
    fs = size
    while fs > 3.0:
        need = est(fs)
        if box.height >= need:
            if box.height > 1.5 * need:                 # grow only when needed
                box.y1 = min(page.rect.height - 6, box.y0 + need * 1.15)
            rc = page.insert_textbox(box, text, fontname=fontname, fontsize=fs,
                                     color=rgb, align=fitz.TEXT_ALIGN_LEFT)
            if rc >= 0:
                inserted = True
                break
        ext = min(page.rect.height - 6, box.y1 + max(need, fs * 3))
        if ext <= box.y1 + 0.5:
            fs = max(3.0, fs * 0.9)
        else:
            box.y1 = ext
    return {"ok": True, "removed": len(targets) + len(ocrws), "inserted": inserted,
            "fontsize": fs}


# --------------------------------------------------------------------------- #
# Icons (vector) — "add icon" + move / adjust
# --------------------------------------------------------------------------- #
def _rot(p, cx, cy, ang):
    if not ang:
        return p
    a = math.radians(ang)
    dx, dy = p[0] - cx, p[1] - cy
    return (cx + dx * math.cos(a) - dy * math.sin(a),
            cy + dx * math.sin(a) + dy * math.cos(a))


ICONS = {
    "check": [("poly", [(0.12, 0.55), (0.38, 0.82), (0.88, 0.18)], False)],
    "cross": [("poly", [(0.2, 0.2), (0.8, 0.8)], False),
              ("poly", [(0.8, 0.2), (0.2, 0.8)], False)],
    "arrow_right": [("poly", [(0.1, 0.5), (0.75, 0.5)], False),
                    ("poly", [(0.55, 0.25), (0.85, 0.5), (0.55, 0.75)], True)],
    "arrow_up": [("poly", [(0.5, 0.9), (0.5, 0.2)], False),
                 ("poly", [(0.25, 0.45), (0.5, 0.12), (0.75, 0.45)], True)],
    "arrow_down": [("poly", [(0.5, 0.1), (0.5, 0.8)], False),
                   ("poly", [(0.25, 0.55), (0.5, 0.88), (0.75, 0.55)], True)],
    "arrow_left": [("poly", [(0.9, 0.5), (0.25, 0.5)], False),
                   ("poly", [(0.45, 0.25), (0.15, 0.5), (0.45, 0.75)], True)],
    "star": [("poly", [(0.5, 0.06), (0.62, 0.37), (0.95, 0.38), (0.69, 0.59), (0.79, 0.93),
                       (0.5, 0.72), (0.21, 0.93), (0.31, 0.59), (0.05, 0.38), (0.38, 0.37)], True)],
    "circle": [("ellipse", (0.5, 0.5, 0.44, 0.44), False)],
    "circle_filled": [("ellipse", (0.5, 0.5, 0.44, 0.44), True)],
    "square": [("rect", (0.08, 0.08, 0.84, 0.84), False)],
    "square_filled": [("rect", (0.08, 0.08, 0.84, 0.84), True)],
    "triangle": [("poly", [(0.5, 0.08), (0.94, 0.88), (0.06, 0.88)], True)],
    "diamond": [("poly", [(0.5, 0.05), (0.95, 0.5), (0.5, 0.95), (0.05, 0.5)], True)],
    "plus": [("poly", [(0.5, 0.12), (0.5, 0.88)], False), ("poly", [(0.12, 0.5), (0.88, 0.5)], False)],
    "minus": [("poly", [(0.12, 0.5), (0.88, 0.5)], False)],
    "info": [("ellipse", (0.5, 0.5, 0.45, 0.45), False),
             ("poly", [(0.5, 0.44), (0.5, 0.72)], False), ("ellipse", (0.5, 0.3, 0.045, 0.045), True)],
    "warning": [("poly", [(0.5, 0.08), (0.96, 0.9), (0.04, 0.9)], True),
                ("poly", [(0.5, 0.36), (0.5, 0.68)], False),
                ("ellipse", (0.5, 0.8, 0.04, 0.04), True)],
    "question": [("ellipse", (0.5, 0.36, 0.28, 0.3), False),
                 ("poly", [(0.5, 0.62), (0.5, 0.74)], False),
                 ("ellipse", (0.5, 0.86, 0.05, 0.05), True)],
    "flag": [("poly", [(0.2, 0.95), (0.2, 0.05)], False),
             ("poly", [(0.2, 0.1), (0.85, 0.22), (0.2, 0.45)], True)],
    "pin": [("ellipse", (0.5, 0.36, 0.3, 0.3), False),
            ("poly", [(0.32, 0.56), (0.5, 0.95), (0.68, 0.56)], True),
            ("ellipse", (0.5, 0.36, 0.1, 0.1), True)],
    "heart": [("poly", [(0.5, 0.9), (0.08, 0.45), (0.2, 0.15), (0.5, 0.32),
                        (0.8, 0.15), (0.92, 0.45)], True)],
    "bookmark": [("poly", [(0.25, 0.05), (0.75, 0.05), (0.75, 0.95), (0.5, 0.72), (0.25, 0.95)], True)],
    "lock": [("rect", (0.2, 0.45, 0.6, 0.5), True),
             ("poly", [(0.32, 0.45), (0.32, 0.3)], False),
             ("poly", [(0.68, 0.45), (0.68, 0.3)], False)],
    "bulb": [("ellipse", (0.5, 0.38, 0.3, 0.3), False),
             ("rect", (0.38, 0.68, 0.24, 0.18), True),
             ("poly", [(0.4, 0.9), (0.6, 0.9)], False)],
    "cursor": [("poly", [(0.28, 0.1), (0.28, 0.82), (0.44, 0.66), (0.56, 0.92),
                         (0.66, 0.86), (0.54, 0.6), (0.74, 0.58)], True)],
    "move": [("poly", [(0.5, 0.08), (0.62, 0.24), (0.38, 0.24)], True),
             ("poly", [(0.5, 0.92), (0.62, 0.76), (0.38, 0.76)], True),
             ("poly", [(0.08, 0.5), (0.24, 0.38), (0.24, 0.62)], True),
             ("poly", [(0.92, 0.5), (0.76, 0.38), (0.76, 0.62)], True)],
    "tick_circle": [("ellipse", (0.5, 0.5, 0.45, 0.45), False),
                    ("poly", [(0.28, 0.52), (0.44, 0.7), (0.74, 0.32)], False)],
    "cross_circle": [("ellipse", (0.5, 0.5, 0.45, 0.45), False),
                     ("poly", [(0.3, 0.3), (0.7, 0.7)], False),
                     ("poly", [(0.7, 0.3), (0.3, 0.7)], False)],
    "hand": [("rect", (0.15, 0.45, 0.7, 0.4), True),
             ("poly", [(0.25, 0.45), (0.25, 0.2)], False),
             ("poly", [(0.42, 0.45), (0.42, 0.12)], False),
             ("poly", [(0.59, 0.45), (0.59, 0.16)], False),
             ("poly", [(0.76, 0.45), (0.76, 0.3)], False)],
    "signature": [("poly", [(0.05, 0.7), (0.25, 0.35), (0.38, 0.72), (0.52, 0.42),
                            (0.62, 0.7), (0.78, 0.5), (0.95, 0.62)], False),
                  ("poly", [(0.05, 0.92), (0.95, 0.92)], False)],
}

ICON_LABELS = {
    "check": "Tick", "cross": "Cross", "arrow_right": "Arrow →", "arrow_up": "Arrow ↑",
    "arrow_down": "Arrow ↓", "arrow_left": "Arrow ←", "star": "Star", "circle": "Circle",
    "circle_filled": "Dot", "square": "Square", "square_filled": "Box", "triangle": "Triangle",
    "diamond": "Diamond", "plus": "Plus", "minus": "Minus", "info": "Info",
    "warning": "Warning", "question": "Question", "flag": "Flag", "pin": "Map pin",
    "heart": "Heart", "bookmark": "Bookmark", "lock": "Lock", "bulb": "Idea",
    "cursor": "Pointer", "move": "Move / adjust", "tick_circle": "Approved",
    "cross_circle": "Rejected", "hand": "Hand", "signature": "Signature",
}


def draw_icon(page, rect, name, color=(0.1, 0.1, 0.1), fill=None, width=1.6,
              rotate=0.0, opacity=1.0):
    """Draw a vector icon inside ``rect`` (never a blurry bitmap)."""
    rect = fitz.Rect(rect)
    prims = ICONS.get(name)
    if not prims:
        prims = ICONS["check"]
    x0, y0, x1, y1 = rect
    w, h = rect.width, rect.height
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    def P(p):
        pt = (x0 + p[0] * w, y0 + p[1] * h)
        return _rot(pt, cx, cy, rotate)

    shape = page.new_shape()
    for kind, params, filled in prims:
        if kind == "poly":
            pts = [P(p) for p in params]
            for i in range(len(pts) - 1):
                shape.draw_line(pts[i], pts[i + 1])
            if filled:
                # close the outline so the fill looks right
                for i in range(len(pts)):
                    a, b = pts[i], pts[(i + 1) % len(pts)]
                    shape.draw_line(a, b)
                shape.finish(color=fill or color, fill=fill or color,
                             width=width, closePath=True, stroke_opacity=opacity,
                             fill_opacity=opacity)
            else:
                shape.finish(color=color, width=width, closePath=False,
                             stroke_opacity=opacity)
        elif kind == "ellipse":
            cxn, cyn, rxn, ryn = params
            bbox = fitz.Rect(x0 + (cxn - rxn) * w, y0 + (cyn - ryn) * h,
                             x0 + (cxn + rxn) * w, y0 + (cyn + ryn) * h)
            if rotate:
                pts = [P((cxn - rxn, cyn - ryn)), P((cxn + rxn, cyn - ryn)),
                       P((cxn + rxn, cyn + ryn)), P((cxn - rxn, cyn + ryn))]
                for i in range(4):
                    shape.draw_line(pts[i], pts[(i + 1) % 4])
                shape.finish(color=color if not filled else (fill or color),
                             fill=(fill or color) if filled else None, width=width,
                             closePath=True, stroke_opacity=opacity, fill_opacity=opacity)
            else:
                shape.draw_oval(bbox)
                shape.finish(color=color,
                             fill=(fill or color) if filled else None, width=width,
                             stroke_opacity=opacity, fill_opacity=opacity)
        elif kind == "rect":
            rx, ry, rw, rh = params
            pts = [P((rx, ry)), P((rx + rw, ry)), P((rx + rw, ry + rh)), P((rx, ry + rh))]
            for i in range(4):
                shape.draw_line(pts[i], pts[(i + 1) % 4])
            shape.finish(color=color, fill=(fill or color) if filled else None,
                         width=width, closePath=True, stroke_opacity=opacity,
                         fill_opacity=opacity)
    shape.commit(overlay=True)
    return {"icon": name, "rect": list(rect), "rotate": rotate, "color": list(color)}



def insert_icon(rec, page, pno, rect, name, opts=None) -> dict:
    opts = opts or {}
    color = _rgb(opts.get("color"), (0.05, 0.05, 0.05))
    fill = _rgb(opts.get("fill")) if opts.get("fill") else None
    info = draw_icon(page, rect, name, color=color, fill=fill,
                     width=float(opts.get("width") or 1.6),
                     rotate=float(opts.get("rotate") or 0),
                     opacity=float(opts.get("opacity") or 1.0))
    return register_object(rec, pno, "icon", fitz.Rect(rect), info)


# --------------------------------------------------------------------------- #
# Object registry (so icons/images can be selected, moved and adjusted)
# --------------------------------------------------------------------------- #
def objects_file(path) -> str:
    return path + ".objects.json"


def load_objects(rec):
    if rec.get("objects") is not None:
        return rec["objects"]
    data = {}
    try:
        with open(objects_file(rec["path"]), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        data = {}
    rec["objects"] = {int(k): v for k, v in (data or {}).items()}
    return rec["objects"]


def save_objects(rec):
    try:
        with open(objects_file(rec["path"]), "w", encoding="utf-8") as fh:
            json.dump({str(k): v for k, v in (rec.get("objects") or {}).items()}, fh)
    except Exception:
        pass


def register_object(rec, pno, kind, rect, props) -> dict:
    objs = load_objects(rec).setdefault(pno, [])
    uid = props.get("uid") or uuid.uuid4().hex[:10]
    entry = {"uid": uid, "kind": kind, "rect": [rect.x0, rect.y0, rect.x1, rect.y1],
             "props": props}
    objs.append(entry)
    save_objects(rec)
    return entry


def find_object(rec, pno, uid):
    for o in load_objects(rec).get(pno, []):
        if o["uid"] == uid:
            return o
    return None


def list_objects(rec, page, pno) -> list:
    """Everything selectable on a page: images, text spans, our own objects."""
    out = []
    try:
        for inf in page.get_image_info(xrefs=True):
            bb = fitz.Rect(inf.get("bbox", (0, 0, 0, 0)))
            if bb.is_empty or bb.width < 3 or bb.height < 3:
                continue
            out.append({"uid": f"img{inf.get('xref')}", "kind": "image",
                        "source": "pdf", "xref": inf.get("xref"),
                        "rect": [bb.x0, bb.y0, bb.x1, bb.y1],
                        "w": inf.get("width"), "h": inf.get("height")})
    except Exception:
        pass
    for o in load_objects(rec).get(pno, []):
        out.append({"uid": o["uid"], "kind": o["kind"], "source": "editor",
                    "rect": o["rect"], "props": o.get("props", {})})
    return out


def erase_object_area(rec, page, rect, *, images=True, line_art=True, text=False,
                      fill_under=True):
    """Remove whatever sits inside ``rect`` (used before moving an object)."""
    r = fitz.Rect(rect)
    if fill_under:
        bg = page_bg_color(page, r)
        page.draw_rect(r, color=None, fill=bg, overlay=True, width=0)
        return True
    return redact_rects(page, [r], text=text, images=images, line_art=line_art)


def move_object(rec, page, pno, uid, dx=0.0, dy=0.0, to_rect=None, rotate=None) -> dict:
    """Move (or move+resize) a text span, an image, or an editor object."""
    doc = rec["doc"]
    pool = rec["font_pool"]
    dx, dy = float(dx), float(dy)

    obj = find_object(rec, pno, uid)
    # ------- objects we created (icons, images, stamps) ----------------------
    if obj:
        old = fitz.Rect(obj["rect"])
        props = obj.get("props") or {}
        new = fitz.Rect(to_rect) if to_rect else old + (dx, dy, dx, dy)
        kind = obj["kind"]
        # erase the old artwork (background fill keeps scans intact)
        bg = page_bg_color(page, old + (-1, -1, 1, 1))
        page.draw_rect(old + (-0.8, -0.8, 0.8, 0.8), color=None, fill=bg,
                       overlay=True, width=0)
        rot = rotate if rotate is not None else props.get("rotate", 0)
        if kind == "icon":
            draw_icon(page, new, props.get("icon", "check"),
                      color=tuple(props.get("color") or (0.05, 0.05, 0.05)),
                      fill=tuple(props["fill"]) if props.get("fill") else None,
                      width=float(props.get("width") or 1.6), rotate=float(rot or 0),
                      opacity=float(props.get("opacity") or 1.0))
        elif kind in ("image", "stamp_image"):
            stream = _object_image_bytes(rec, props)
            if not stream:
                return {"ok": False, "error": "image data missing (re-insert the image)"}
            try:
                page.insert_image(new, stream=stream,
                                  keep_proportion=bool(props.get("keep_proportion", True)),
                                  rotate=int(rot or 0))
            except Exception as exc:
                return {"ok": False, "error": f"could not re-place image: {exc}"}
        elif kind == "stamp":
            insert_stamp(page, new, props.get("text", ""), props.get("color", "#b00020"),
                         float(props.get("width") or 1.2), float(rot or 0))
        elif kind == "text":
            style = props.get("style") or {}
            style["_family"] = family_of_font(style.get("font", ""), style.get("flags", 0))
            size = float(props.get("size") or style.get("size") or 11)
            if to_rect:
                ratio = (new.height / old.height) if old.height else 1.0
                size = max(4.0, size * ratio)
            if rotate:
                # rotated text via morph
                res = insert_styled_text(page, doc, pool, new.x0, new.y1 - 0.21 * size,
                                         props.get("text", ""), style, size=size,
                                         max_width=new.width)
            else:
                res = insert_styled_text(page, doc, pool, new.x0, new.y1 - 0.21 * size,
                                         props.get("text", ""), style, size=size,
                                         max_width=new.width)
        obj["rect"] = [new.x0, new.y0, new.x1, new.y1]
        if "size" in props and to_rect and old.height:
            props["size"] = float(props["size"]) * (new.height / old.height)
        save_objects(rec)
        return {"ok": True, "uid": uid, "kind": kind, "rect": obj["rect"]}

    # ------- original PDF image --------------------------------------------
    if uid.startswith("img"):
        try:
            xref = int(uid[3:])
        except ValueError:
            return {"ok": False, "error": "bad object id"}
        info = None
        for inf in page.get_image_info(xrefs=True):
            if inf.get("xref") == xref:
                info = inf
                break
        if info is None:
            return {"ok": False, "error": "image not found on this page"}
        old = fitz.Rect(info["bbox"])
        new = fitz.Rect(to_rect) if to_rect else old + (dx, dy, dx, dy)
        raw = doc.extract_image(xref)
        data = raw.get("image")
        if not data:
            return {"ok": False, "error": "image data not extractable"}
        bg = page_bg_color(page, old + (-1, -1, 1, 1))
        page.draw_rect(old + (-0.6, -0.6, 0.6, 0.6), color=None, fill=bg,
                       overlay=True, width=0)
        page.insert_image(new, stream=data, keep_proportion=True,
                          rotate=int(rotate or 0), overlay=True)
        return {"ok": True, "uid": uid, "kind": "image", "rect": list(new)}

    # ------- text span ------------------------------------------------------
    return {"ok": False, "error": "select the object first (click it in Move mode)"}


def move_text_span(rec, doc_page, pno, bbox, dx=0.0, dy=0.0, to_rect=None,
                   new_text=None, style_override=None) -> dict:
    """Move a *text* span: capture → erase → re-write at the new position."""
    page = doc_page
    r = fitz.Rect(bbox)
    raw = page.get_text("rawdict")
    text_parts, span_refs, area = [], [], None
    for block in raw.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sb = fitz.Rect(span["bbox"])
                if not (sb & r).is_empty and raw_span_text(span).strip():
                    inter = (sb & r).get_area()
                    if inter >= 0.25 * max(1.0, sb.get_area()):
                        text_parts.append(raw_span_text(span))
                        span_refs.append(span)
                        area = sb if area is None else (area | sb)
    if not span_refs or area is None:
        return {"ok": False, "error": "No text in the selection"}
    style = style_from_span(span_refs[0])
    text = new_text if new_text is not None else " ".join(t.strip() for t in text_parts).strip()
    size = float(style.get("size") or 11.0)
    if style_override:
        if style_override.get("size"):
            size = float(style_override["size"])
        if style_override.get("font") in ("helv", "tiro", "cour"):
            style["font"] = {"helv": "Helvetica", "tiro": "Times-Roman",
                             "cour": "Courier"}[style_override["font"]]
    target = fitz.Rect(to_rect) if to_rect else area + (dx, dy, dx, dy)
    # erase the original characters (glyph precise)
    redact_rects(page, [area + (-0.5, -0.5, 0.5, 0.5)], text=True, images=False)
    style["_family"] = family_of_font(style.get("font", ""), style.get("flags", 0))
    res = insert_styled_text(page, rec["doc"], rec["font_pool"], target.x0,
                            target.y1 - 0.21 * size, text, style, size=size,
                            max_width=max(20.0, page.rect.width - target.x0 - 6))
    entry = register_object(rec, pno, "text", fitz.Rect(target.x0, target.y0,
                                                        target.x0 + res["width"],
                                                        target.y1),
                            {"text": text, "style": style, "size": res["size"]})
    return {"ok": True, "kind": "text", "rect": entry["rect"], "uid": entry["uid"],
            "text": text}


def delete_object(rec, page, pno, uid) -> dict:
    obj = find_object(rec, pno, uid)
    if not obj:
        return {"ok": False, "error": "object not tracked (only editor-added objects "
                                      "can be deleted — use Erase for PDF content)"}
    r = fitz.Rect(obj["rect"]) + (-0.8, -0.8, 0.8, 0.8)
    page.draw_rect(r, color=None, fill=page_bg_color(page, r), overlay=True, width=0)
    objs = load_objects(rec).get(pno, [])
    objs[:] = [o for o in objs if o["uid"] != uid]
    save_objects(rec)
    return {"ok": True, "deleted": uid}


def duplicate_object(rec, page, pno, uid, dx=18.0, dy=18.0) -> dict:
    obj = find_object(rec, pno, uid)
    if not obj:
        return {"ok": False, "error": "object not tracked"}
    rect = fitz.Rect(obj["rect"]) + (dx, dy, dx, dy)
    props = dict(obj.get("props") or {})
    if obj["kind"] == "icon":
        return {"ok": True, **insert_icon(rec, page, pno, rect, props.get("icon", "check"),
                                          {"color": props.get("color"),
                                           "fill": props.get("fill"),
                                           "width": props.get("width"),
                                           "rotate": props.get("rotate"),
                                           "opacity": props.get("opacity")})}
    if obj["kind"] == "stamp":
        insert_stamp(page, rect, props.get("text", ""), props.get("color", "#b00020"),
                     float(props.get("width") or 1.2), float(props.get("rotate") or 0))
        return {"ok": True, **register_object(rec, pno, "stamp", rect, props)}
    if obj["kind"] in ("image", "stamp_image"):
        stream = _object_image_bytes(rec, props)
        if not stream:
            return {"ok": False, "error": "image data missing"}
        page.insert_image(rect, stream=stream, keep_proportion=True, overlay=True)
        return {"ok": True, **register_object(rec, pno, "image", rect, props)}
    if obj["kind"] == "text":
        style = dict(props.get("style") or {})
        style["_family"] = family_of_font(style.get("font", ""), style.get("flags", 0))
        size = float(props.get("size") or 11.0)
        res = insert_styled_text(page, rec["doc"], rec["font_pool"], rect.x0,
                                 rect.y1 - 0.21 * size, props.get("text", ""), style,
                                 size=size, max_width=max(20.0, page.rect.width - rect.x0 - 6))
        return {"ok": True, **register_object(rec, pno, "text",
                                              fitz.Rect(rect.x0, rect.y0,
                                                        rect.x0 + res["width"], rect.y1),
                                              props)}
    return {"ok": False, "error": f"cannot duplicate {obj['kind']}"}


# --------------------------------------------------------------------------- #
# Images & stamps
# --------------------------------------------------------------------------- #
def _object_image_bytes(rec, props) -> bytes | None:
    """Pixels of an editor-inserted image: memory first, then the stored file."""
    for key in ("_bytes", "bytes"):
        if props.get(key):
            return props[key]
    fname = props.get("file")
    if fname:
        p = os.path.join(os.path.dirname(rec["path"]), fname)
        if os.path.exists(p):
            try:
                with open(p, "rb") as fh:
                    return fh.read()
            except Exception:
                return None
    return None


def insert_image(rec, page, pno, rect, data: bytes, opts=None) -> dict:
    opts = opts or {}
    r = fitz.Rect(rect)
    page.insert_image(r, stream=data, keep_proportion=bool(opts.get("keep_proportion", True)),
                      rotate=int(opts.get("rotate") or 0), overlay=True,
                      alpha=int(opts.get("alpha", -1)))
    props = {"bytes_len": len(data), "rotate": int(opts.get("rotate") or 0),
             "name": opts.get("name", "image"), "keep_proportion": True}
    entry = register_object(rec, pno, "image", r, props)
    # keep the pixels on disk so the object stays movable after a restart
    try:
        store_path = os.path.join(os.path.dirname(rec["path"]), f"{rec['id']}_{entry['uid']}.img")
        with open(store_path, "wb") as fh:
            fh.write(data)
        props["file"] = os.path.basename(store_path)
        save_objects(rec)
    except Exception:
        pass
    return {"ok": True, **entry}


def insert_stamp(page, rect, text, color="#b00020", width=1.2, rotate=0.0):
    """Boxed stamp text (APPROVED / PAID / DRAFT …), optionally rotated."""
    r = fitz.Rect(rect)
    rgb = _rgb(color, (0.69, 0.0, 0.13))
    page.draw_rect(r, color=rgb, width=width, overlay=True, radius=None)
    size = max(5.0, min(r.height * 0.6, r.width / max(3.0, len(text) * 0.58)))
    ang = float(rotate or 0) % 360
    kwargs = {"fontname": "hebo", "fontsize": size, "color": rgb,
              "align": fitz.TEXT_ALIGN_CENTER}
    if ang:
        if ang % 90 == 0:
            kwargs["rotate"] = int(ang)
        else:                       # insert_textbox only allows multiples of 90°
            pivot = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
            kwargs["morph"] = (pivot, fitz.Matrix(ang))
    page.insert_textbox(r, text, **kwargs)
    return {"text": text, "rect": list(r), "color": list(rgb), "width": width,
            "rotate": rotate}


# --------------------------------------------------------------------------- #
# Annotations & shapes
# --------------------------------------------------------------------------- #
def add_text_highlight(page, rects, color="#ffe14d", kind="highlight", opacity=0.45,
                       width=1.2) -> int:
    n = 0
    for r in rects:
        rr = fitz.Rect(r)
        if rr.is_empty:
            continue
        try:
            if kind == "highlight":
                a = page.add_highlight_annot(rr)
                a.set_colors(stroke=_rgb(color, (1, 0.88, 0.3)))
                a.set_opacity(opacity)
            elif kind == "underline":
                a = page.add_underline_annot(rr)
                a.set_colors(stroke=_rgb(color, (0, 0, 0)))
                a.set_opacity(1.0)
            elif kind == "strikeout":
                a = page.add_strikeout_annot(rr)
                a.set_colors(stroke=_rgb(color, (0, 0, 0)))
                a.set_opacity(1.0)
            elif kind == "squiggly":
                a = page.add_squiggly_annot(rr)
                a.set_colors(stroke=_rgb(color, (0, 0, 0)))
            else:
                continue
            a.update()
            n += 1
        except Exception:
            continue
    return n


def add_freetext(page, rect, text, size=12, color="#000000", bg="#ffffff",
                 align=0, opacity=1.0) -> dict:
    r = fitz.Rect(rect)
    try:
        a = page.add_freetext_annot(r, text, fontsize=max(4, float(size)),
                                    text_color=_rgb(color, (0, 0, 0)),
                                    fill_color=_rgb(bg, (1, 1, 1)),
                                    align=align)
        a.set_opacity(float(opacity))
        a.update()
        return {"ok": True, "annot": True, "rect": list(r)}
    except Exception:
        return {"ok": False, "error": "free text annotation failed"}


def add_note(page, point, text, color="#f6c445") -> dict:
    try:
        a = page.add_text_annot(fitz.Point(point), text)
        a.set_colors(stroke=_rgb(color, (0.96, 0.77, 0.27)))
        a.update()
        return {"ok": True}
    except Exception:
        return {"ok": False, "error": "note failed"}


def add_shape(page, kind, rect=None, p1=None, p2=None, color="#e11d48", width=1.6,
              fill=None, opacity=1.0, dash=None, arrow=False) -> dict:
    shape = page.new_shape()
    col = _rgb(color, (0.88, 0.11, 0.28))
    fill_rgb = _rgb(fill) if fill else None
    kwargs = dict(color=col, width=float(width), stroke_opacity=float(opacity),
                  fill_opacity=float(opacity))
    if dash:
        kwargs["dashes"] = dash
    if kind in ("line", "arrow"):
        a, b = fitz.Point(p1), fitz.Point(p2)
        shape.draw_line(a, b)
        shape.finish(color=col, width=float(width), stroke_opacity=float(opacity),
                     dashes=dash, closePath=False)
        if arrow or kind == "arrow":
            ang = math.atan2(b.y - a.y, b.x - a.x)
            ln = max(6.0, float(width) * 6)
            for delta in (math.radians(155), math.radians(-155)):
                shape.draw_line(b, fitz.Point(b.x + ln * math.cos(ang + delta),
                                              b.y + ln * math.sin(ang + delta)))
            shape.finish(color=col, width=float(width), stroke_opacity=float(opacity))
        shape.commit(overlay=True)
        return {"ok": True, "kind": kind}
    if kind == "rect":
        shape.draw_rect(fitz.Rect(rect))
        shape.finish(fill=fill_rgb, closePath=True, **kwargs)
    elif kind == "ellipse":
        shape.draw_oval(fitz.Rect(rect))
        shape.finish(fill=fill_rgb, closePath=True, **kwargs)
    elif kind == "poly":
        pts = [fitz.Point(p) for p in (p1 or [])]
        if len(pts) > 1:
            shape.draw_polyline(pts)
            shape.finish(fill=fill_rgb, closePath=True, **kwargs)
    else:
        return {"ok": False, "error": f"unknown shape {kind}"}
    shape.commit(overlay=True)
    return {"ok": True, "kind": kind}


def add_ink(page, strokes, color="#1d4ed8", width=2.0, opacity=1.0) -> dict:
    shape = page.new_shape()
    col = _rgb(color, (0.11, 0.31, 0.85))
    for stroke in strokes:
        pts = [fitz.Point(p) for p in stroke]
        if len(pts) < 2:
            if pts:
                shape.draw_circle(pts[0], max(0.6, float(width) / 2))
            continue
        for i in range(len(pts) - 1):
            shape.draw_line(pts[i], pts[i + 1])
    shape.finish(color=col, width=float(width), stroke_opacity=float(opacity),
                 lineCap=1, lineJoin=1)
    shape.commit(overlay=True)
    return {"ok": True, "strokes": len(strokes)}


def paint_over_region(page, rect, kind="highlight", color="#ffe14d", opacity=0.4) -> dict:
    r = fitz.Rect(rect)
    page.draw_rect(r, color=None, fill=_rgb(color, (1, 0.88, 0.3)),
                   overlay=True, fill_opacity=float(opacity), width=0)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Erase tools
# --------------------------------------------------------------------------- #
def erase_region(page, rect, mode="white", *, color=None, images=True, text=True,
                 line_art=False, inpaint=False, engine=None, dpi=200) -> dict:
    """Erase tools.

    mode: ``white``    – paint background over the area (keeps the content below)
          ``remove``   – real redaction: text / images / line art inside are gone
          ``inpaint``  – reconstruct the background (iopaint or cv2 fallback)
          ``text``     – remove only text in the area
          ``image``    – remove only images in the area
          ``black``    – classic black redaction box
    """
    r = fitz.Rect(rect)
    if r.is_empty:
        return {"ok": False, "error": "empty area"}
    if mode == "inpaint":
        if engine is None or getattr(engine, "available_kind", "none") == "none":
            fill = color or page_bg_color(page, r)
            page.draw_rect(r, color=None, fill=fill, overlay=True, width=0)
            return {"ok": True, "mode": "inpaint→fill (engine unavailable)"}
        res = engine.inpaint_page_region(page, r)
        return {"ok": True, "mode": "inpaint", **res}
    if mode == "black":
        page.draw_rect(r, color=None, fill=(0, 0, 0), overlay=True, width=0)
        return {"ok": True, "mode": "black"}
    if mode == "white":
        fill = color or page_bg_color(page, r)
        page.draw_rect(r, color=None, fill=fill, overlay=True, width=0)
        return {"ok": True, "mode": "white"}
    if mode == "text":
        redact_rects(page, [r], text=True, images=False, line_art=False)
        return {"ok": True, "mode": "text"}
    if mode == "image":
        redact_rects(page, [r], text=False, images=True, line_art=False)
        return {"ok": True, "mode": "image"}
    # full remove
    redact_rects(page, [r], text=text, images=images, line_art=line_art)
    fill = color or page_bg_color(page, r)
    page.draw_rect(r, color=None, fill=fill, overlay=True, width=0)
    return {"ok": True, "mode": "remove"}


# --------------------------------------------------------------------------- #
# Page operations
# --------------------------------------------------------------------------- #
def page_op(rec, op, **kw) -> dict:
    doc = rec["doc"]
    pno = int(kw.get("page") or 0)
    op = (op or "").lower()

    if op == "rotate":
        angle = int(kw.get("angle") or 90) % 360
        pages = kw.get("pages")
        targets = _page_list(pages, doc.page_count) if pages else [pno]
        for p in targets:
            doc[p].set_rotation((doc[p].rotation + angle) % 360)
        return {"ok": True, "pages": [p + 1 for p in targets], "angle": angle}

    if op == "delete":
        pages = _page_list(kw.get("pages"), doc.page_count)
        if not pages:
            return {"ok": False, "error": "no pages given"}
        if len(pages) >= doc.page_count:
            return {"ok": False, "error": "cannot delete every page"}
        for p in sorted(pages, reverse=True):
            doc.delete_page(p)
        return {"ok": True, "deleted": [p + 1 for p in pages], "pages": doc.page_count}

    if op in ("insert_blank", "duplicate", "insert_pdf_page"):
        after = bool(kw.get("after", True))
        at = min(max(pno + (1 if after else 0), 0), doc.page_count)
        if op == "insert_blank":
            w, h = doc[pno].rect.width, doc[pno].rect.height
            doc.new_page(pno=at, width=w, height=h)
        elif op == "duplicate":
            src = fitz.open()
            src.insert_pdf(doc, from_page=pno, to_page=pno)
            doc.insert_pdf(src, from_page=0, to_page=0, start_at=at)
            src.close()
        return {"ok": True, "inserted_at": at + 1, "pages": doc.page_count}

    if op == "move":
        target = int(kw.get("target") or 0)
        target = min(max(target, 0), doc.page_count - 1)
        if target == pno:
            return {"ok": True, "pages": doc.page_count}
        snap = fitz.open()
        snap.insert_pdf(doc, from_page=pno, to_page=pno)
        doc.delete_page(pno)
        doc.insert_pdf(snap, from_page=0, to_page=0, start_at=target)
        snap.close()
        return {"ok": True, "moved_to": target + 1, "pages": doc.page_count}

    if op == "crop":
        r = fitz.Rect(kw.get("rect") or doc[pno].rect)
        for p in (kw.get("pages") and _page_list(kw["pages"], doc.page_count) or [pno]):
            page = doc[p]
            new = (fitz.Rect(r) & page.rect)
            if new.is_empty:
                continue
            page.set_cropbox(new)
        return {"ok": True}

    if op == "crop_reset":
        for p in (kw.get("pages") and _page_list(kw["pages"], doc.page_count) or range(doc.page_count)):
            page = doc[p]
            page.set_cropbox(page.mediabox)
        return {"ok": True}

    if op == "scale":
        factor = float(kw.get("factor") or 1.0)
        pages = _page_list(kw.get("pages"), doc.page_count)
        for p in pages:
            page = doc[p]
            mat = fitz.Matrix(factor, factor)
            page.set_mediabox(fitz.Rect(page.rect) * factor)
            page.set_cropbox(page.mediabox)
        return {"ok": True, "factor": factor}

    if op == "extract":
        pages = _page_list(kw.get("pages"), doc.page_count)
        out = fitz.open()
        for p in pages:
            out.insert_pdf(doc, from_page=p, to_page=p)
        data = out.tobytes(garbage=3, deflate=True)
        out.close()
        return {"ok": True, "bytes": data, "pages": [p + 1 for p in pages]}

    if op == "merge":
        data = kw.get("bytes")
        if not data:
            return {"ok": False, "error": "no file data"}
        src = fitz.open(stream=data, filetype="pdf")
        at = int(kw.get("at", doc.page_count))
        at = min(max(at, 0), doc.page_count)
        doc.insert_pdf(src, from_page=0, to_page=src.page_count - 1, start_at=at)
        n = src.page_count
        src.close()
        return {"ok": True, "merged": n, "pages": doc.page_count}

    if op == "watermark":
        text = kw.get("text") or "DRAFT"
        pages = _page_list(kw.get("pages"), doc.page_count) or list(range(doc.page_count))
        color = _rgb(kw.get("color"), (0.5, 0.5, 0.5))
        size = float(kw.get("size") or 48)
        opacity = float(kw.get("opacity") or 0.18)
        angle = float(kw.get("angle") or 45)
        for p in pages:
            page = doc[p]
            pivot = fitz.Point(page.rect.width / 2, page.rect.height / 2)
            try:
                page.insert_text(pivot, text, fontname="hebo", fontsize=size,
                                 color=color, fill_opacity=opacity,
                                 morph=(pivot, fitz.Matrix(angle)), overlay=True)
            except Exception:
                page.insert_textbox(fitz.Rect(0, page.rect.height / 2 - size,
                                              page.rect.width, page.rect.height / 2 + size),
                                    text, fontname="hebo", fontsize=size, color=color,
                                    fill_opacity=opacity, align=fitz.TEXT_ALIGN_CENTER)
        return {"ok": True, "pages": len(pages)}

    if op == "page_numbers":
        fmt = kw.get("format") or "{n}"
        start = int(kw.get("start") or 1)
        pages = _page_list(kw.get("pages"), doc.page_count) or list(range(doc.page_count))
        size = float(kw.get("size") or 10)
        pos = kw.get("position") or "bottom-center"
        color = _rgb(kw.get("color"), (0, 0, 0))
        for i, p in enumerate(pages):
            page = doc[p]
            label = fmt.replace("{n}", str(start + i)).replace("{total}", str(len(pages)))
            w, h = page.rect.width, page.rect.height
            box = {"bottom-center": fitz.Rect(0, h - 34, w, h - 12),
                   "bottom-right": fitz.Rect(w / 2, h - 34, w - 24, h - 12),
                   "bottom-left": fitz.Rect(24, h - 34, w / 2, h - 12),
                   "top-center": fitz.Rect(0, 12, w, 34),
                   "top-right": fitz.Rect(w / 2, 12, w - 24, 34),
                   "top-left": fitz.Rect(24, 12, w / 2, 34)}.get(pos, fitz.Rect(0, h - 34, w, h - 12))
            align = fitz.TEXT_ALIGN_CENTER if "center" in pos else \
                (fitz.TEXT_ALIGN_RIGHT if pos.endswith("right") else fitz.TEXT_ALIGN_LEFT)
            page.insert_textbox(box, label, fontname="helv", fontsize=size, color=color,
                                align=align)
        return {"ok": True, "pages": len(pages)}

    if op == "compress":
        return {"ok": True, "note": "compression happens on download (garbage=4, deflate)"}

    if op == "flatten":
        pages = _page_list(kw.get("pages"), doc.page_count) or list(range(doc.page_count))
        dpi = float(kw.get("dpi") or 150)
        for p in pages:
            page = doc[p]
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
            data = pix.tobytes("jpeg", jpg_quality=int(kw.get("quality") or 80))
            redact_rects(page, [page.rect], text=True, images=True, line_art=True)
            page.insert_image(page.rect, stream=data, overlay=True)
        return {"ok": True, "pages": len(pages)}

    return {"ok": False, "error": f"unknown page operation {op!r}"}


def _page_list(spec, page_count) -> list:
    nums, _bad = [], []
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        items = spec
    else:
        items = re.split(r"[,\s]+", str(spec).strip())
    for tok in items:
        if tok in (None, ""):
            continue
        tok = str(tok)
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            nums.extend(range(a, b + 1))
        elif tok.isdigit():
            nums.append(int(tok))
    return sorted({p - 1 for p in nums if 1 <= p <= page_count})


# --------------------------------------------------------------------------- #
# Undo / redo
# --------------------------------------------------------------------------- #
MAX_HISTORY = 25


def page_snapshot(doc, pno: int) -> bytes:
    tmp = fitz.open()
    tmp.insert_pdf(doc, from_page=pno, to_page=pno)
    data = tmp.tobytes(garbage=3, deflate=True)
    tmp.close()
    return data


def doc_snapshot(doc) -> bytes:
    return doc.tobytes(garbage=3, deflate=True)


class History:
    """Undo/redo stack. Content edits store a single page, structural edits
    store the whole document (only when it is not huge)."""

    def __init__(self):
        self.undo: list = []
        self.redo: list = []

    def clear(self):
        self.undo.clear()
        self.redo.clear()

    def push_page(self, doc, pno, label="edit"):
        try:
            self.undo.append({"kind": "page", "page": pno,
                              "before": page_snapshot(doc, pno), "label": label})
            self.undo = self.undo[-MAX_HISTORY:]
            self.redo.clear()
        except Exception:
            pass

    def push_doc(self, doc, label="page op", max_bytes=120 * 1024 * 1024):
        try:
            data = doc_snapshot(doc)
            if len(data) > max_bytes:
                return False
            self.undo.append({"kind": "doc", "before": data, "label": label})
            self.undo = self.undo[-MAX_HISTORY:]
            self.redo.clear()
            return True
        except Exception:
            return False

    def can_undo(self):
        return bool(self.undo)

    def can_redo(self):
        return bool(self.redo)

    def undo_op(self, rec):
        if not self.undo:
            return {"ok": False, "error": "nothing to undo"}
        entry = self.undo.pop()
        doc = rec["doc"]
        if entry["kind"] == "page":
            pno = entry["page"]
            entry["after"] = page_snapshot(doc, pno)
            _restore_page(doc, pno, entry["before"])
        else:
            entry["after"] = doc_snapshot(doc)
            _restore_doc(rec, entry["before"])
        self.redo.append(entry)
        rec["ocr"].pop(entry.get("page"), None)
        return {"ok": True, "label": entry.get("label"), "pages": rec["doc"].page_count}

    def redo_op(self, rec):
        if not self.redo:
            return {"ok": False, "error": "nothing to redo"}
        entry = self.redo.pop()
        if entry["kind"] == "page":
            _restore_page(rec["doc"], entry["page"], entry["after"])
        else:
            _restore_doc(rec, entry["after"])
        self.undo.append(entry)
        return {"ok": True, "label": entry.get("label"), "pages": rec["doc"].page_count}


def _restore_page(doc, pno, data: bytes):
    src = fitz.open("pdf", data)
    doc.delete_page(pno)
    doc.insert_pdf(src, from_page=0, to_page=0, start_at=pno)
    src.close()


def _restore_doc(rec, data: bytes):
    rec["doc"].close()
    rec["doc"] = fitz.open("pdf", data)
    rec["ocr"].clear()


# --------------------------------------------------------------------------- #
# Text extraction / statistics
# --------------------------------------------------------------------------- #
def page_text(page) -> str:
    """Correctly encoded text of a page.

    ``page.get_text()`` returns *both* the glyph run and the invisible search
    layer of a shaped (Hindi) write — i.e. the garbled spelling twice.  This
    walks the filtered character stream instead, so what the user sees is what
    the API returns.
    """
    try:
        from .matcher import page_chars
        chars = page_chars(page)
        if not chars:
            return page.get_text("text")
        lines: dict = {}
        order: list = []
        for c in chars:
            key = (c.block, c.line)
            if key not in lines:
                lines[key] = {"text": [], "x0": c.x0, "y0": c.y0, "x1": c.x1, "y1": c.y1}
                order.append(key)
            ln = lines[key]
            ln["text"].append(c.raw or c.ch)
            ln["x0"] = min(ln["x0"], c.x0)
            ln["y0"] = min(ln["y0"], c.y0)
            ln["x1"] = max(ln["x1"], c.x1)
            ln["y1"] = max(ln["y1"], c.y1)
        # reading order: top to bottom, left to right (a replacement written
        # later lives in its own block but belongs where it was drawn)
        rows = sorted(lines.values(), key=lambda v: (round(v["y0"], 0), v["x0"]))
        merged: list = []
        for ln in rows:
            if merged and abs(ln["y0"] - merged[-1]["y0"]) < 3 and \
                    ln["x0"] - merged[-1]["x1"] < 40:            # same visual row
                merged[-1]["text"].append(" " + "".join(ln["text"]))
                merged[-1]["x1"] = max(merged[-1]["x1"], ln["x1"])
                continue
            merged.append(ln)
        return "\n".join("".join(str(x) for x in m["text"]).strip()
                          for m in merged).strip()
    except Exception:
        return page.get_text("text")


def extract_text(rec, pno, *, use_ocr=True, layout=True) -> str:
    page = rec["doc"][pno]
    if not layout:
        txt = page_text(page)
    else:
        txt = _filtered_blocks_text(page)
    if isinstance(txt, list):
        parts = []
        for block in txt:
            if isinstance(block, tuple) and len(block) >= 5 and isinstance(block[4], str):
                parts.append(block[4])
        txt = "\n".join(parts)
    if (not txt or not txt.strip()) and use_ocr:
        words = rec.get("ocr", {}).get(pno)
        if words:
            lines = _group_ocr_lines(words)
            txt = "\n".join(" ".join(words[i]["text"] for i in L["idx"]) for L in lines)
    return txt or ""


def _filtered_blocks_text(page) -> str:
    """Block-mode text with shape-overlay spans removed (readable paragraphs)."""
    try:
        from .textutil import filter_overlay_spans, span_text
        blocks = page.get_text("dict").get("blocks", [])
        spans = [sp for b in blocks if b.get("type", 0) == 0
                 for l in b.get("lines", []) for sp in l.get("spans", [])]
        keep = {id(sp) for sp in filter_overlay_spans(spans)}
        parts = []
        for b in blocks:
            if b.get("type", 0) != 0:
                continue
            for line in b.get("lines", []):
                txt = "".join(span_text(sp) for sp in line.get("spans", [])
                              if id(sp) in keep)
                if txt.strip():
                    parts.append(txt)
        if parts:
            return "\n".join(parts)
    except Exception:
        pass
    return page.get_text("blocks")


def page_info(page) -> dict:
    d = {"width": page.rect.width, "height": page.rect.height,
         "rotation": page.rotation, "has_text": bool(page.get_text("text").strip())}
    try:
        d["images"] = len(page.get_image_info())
        d["drawings"] = len(page.get_drawings())
        d["links"] = len(page.get_links())
        d["annots"] = len(list(page.annots() or []))
    except Exception:
        pass
    return d
