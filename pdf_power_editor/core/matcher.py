"""
Find engine — replaces the fragile ``page.search_for()`` based search.

Why a custom matcher?
---------------------
``Page.search_for()`` (used by the first version) fails on:

* runs of spaces / tabs      →  "with tabs here"  is NOT found
* curly quotes / non-breaking spaces  →  "company's" is NOT found
* ligatures                  →  "office"          is NOT found
* matches across spans/lines →  "John Smith" split over two runs is unreliable
* hyphenated line breaks     →  "well known" in "well-\\nknown" is NOT found
* combinations like case-insensitive + whole-word + regex

This module walks the page's ``rawdict`` character stream (and the OCR word
layer) instead. Every hit therefore carries the exact per-character geometry
needed for a *surgical* replacement: only the matched glyphs are removed, the
neighbours are never touched — the root cause of the "replace eats the text
next to it" bug.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# characters that look different but mean the same thing
CHAR_FOLD = {
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00a0": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\u200e": "", "\u200f": "", "\ufeff": "",
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\u00b4": "'", "\u02bc": "'", "\u0640": "",
    # Devanagari / Indic: digits and the danda fold 1:1 onto their Latin
    # equivalents so "110001" finds "\u0967\u0967\u0966\u0966\u0966\u0967" (OCR of a Hindi page
    # happily returns either form) and "Mr." finds "\u0936\u094d\u0930\u0940\u0964".
    "\u0966": "0", "\u0967": "1", "\u0968": "2", "\u0969": "3", "\u096a": "4",
    "\u096b": "5", "\u096c": "6", "\u096d": "7", "\u096e": "8", "\u096f": "9",
    "\u0964": ".", "\u0965": ".", "\u061f": "?", "\u060c": ",",
}

WS = " \t\n\r\f\v"
HYPHENS = "-‐‑‒–—−"


def fold_char(ch: str, case_sensitive: bool = False) -> str:
    ch = CHAR_FOLD.get(ch, ch)
    return ch if case_sensitive else ch.lower()


# combining marks (Mn/Mc), format characters (ZWJ / ZWNJ) and the Devanagari
# virama glue onto the surrounding word: without this, "\u0939\u093f\u0928\u094d\u0926\u0940" was treated as a sequence of
# one-letter words and whole-word search in Hindi found nothing.
_WORD_EXTRA = "_@&#$%"
_GLUE = ("\u200c", "\u200d", "\ufe0f")


def is_combining(ch: str) -> bool:
    """True for combining marks / joiners (they belong to the previous glyph)."""
    if not ch:
        return False
    if ch in _GLUE:
        return True
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in _WORD_EXTRA or is_combining(ch)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class GChar:
    """One visible character with geometry (text layer *or* OCR layer)."""
    ch: str
    raw: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    kind: str = "text"              # 'text' | 'ocr'
    origin: tuple = (0.0, 0.0)
    span_ref: dict = field(default=None, repr=False)
    block: int = -1
    line: int = -1
    span: int = -1
    cindex: int = -1                # index inside its span (text layer)
    word_index: int = -1            # index inside the OCR word list
    word_text: str = ""
    word_offset: int = 0            # offset inside the OCR word
    synthetic: bool = False         # virtual space synthesised from the geometry
    line_break: bool = False        # first char of a visual line

    @property
    def bbox(self):
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def is_space(self):
        return self.ch in WS or self.ch == ""

    @property
    def key(self):
        """Grouping key: one span (text layer) or one OCR word."""
        return ("o", self.word_index) if self.kind == "ocr" else ("t", self.block, self.line, self.span)


@dataclass
class Match:
    chars: list
    text: str = ""
    rect: tuple = (0, 0, 0, 0)
    kind: str = "text"

    def groups(self) -> dict:
        """{group_key: {'chars': [...], 'span': span_ref|None, 'word_index': int,
        'first': GChar, 'last': GChar}} in reading order."""
        out: dict = {}
        for c in self.chars:
            g = out.setdefault(c.key, {"chars": [], "span": c.span_ref,
                                       "word_index": c.word_index})
            g["chars"].append(c)
        for g in out.values():
            g["first"], g["last"] = g["chars"][0], g["chars"][-1]
        return out

    def lines(self) -> dict:
        """Group by visual line (text layer) or OCR word."""
        out: dict = {}
        for c in self.chars:
            k = ("o", c.word_index) if c.kind == "ocr" else (c.block, c.line)
            out.setdefault(k, []).append(c)
        return out

    def overlaps(self, other: "Match", tol: float = 1.5) -> bool:
        ax0, ay0, ax1, ay1 = self.rect
        bx0, by0, bx1, by1 = other.rect
        return not (ax1 < bx0 - tol or bx1 < ax0 - tol or ay1 < by0 - tol or by1 < ay0 - tol)


def _cluster_geometry(chars: list) -> list:
    """Give every character of a grapheme cluster the *cluster's* box.

    Devanagari (and Arabic / Thai / Hebrew) draw vowel signs and viramas around
    the base glyph — a matra can even sit to the LEFT of the consonant it
    follows in the text - and PyMuPDF reports only the ink box of each code
    point.  Redacting per character then left marks behind.  A cluster is
    atomic, so all its members share one box: redaction of any member removes
    the whole cluster (which is what "replace" has to do anyway, since you
    cannot split a cluster).

    Latin text is unaffected (no combining marks -> nothing to merge).
    """
    n = len(chars)
    if n == 0:
        return chars
    clusters = []
    cur = []
    for c in chars:
        if is_combining(c.ch) and cur and not cur[-1].is_space:
            cur.append(c)
        elif cur and is_combining(cur[-1].ch) and not c.is_space and not cur[0].is_space \
                and c.kind == cur[0].kind:
            # keep collecting runs like  base + matra + matra  /  base + virama + base
            cur.append(c)
        else:
            if cur:
                clusters.append(cur)
            cur = [c]
    if cur:
        clusters.append(cur)
    for cl in clusters:
        if len(cl) < 2:
            continue
        x0 = min(c.x0 for c in cl)
        y0 = min(c.y0 for c in cl)
        x1 = max(c.x1 for c in cl)
        y1 = max(c.y1 for c in cl)
        if x1 - x0 <= 0.1 or y1 - y0 <= 0.1:
            continue
        for c in cl:
            c.x0, c.y0, c.x1, c.y1 = x0, y0, x1, y1
    return chars


# --------------------------------------------------------------------------- #
# Atom / char builders
# --------------------------------------------------------------------------- #
def page_chars(page, *, case_sensitive: bool = False,
               synth_spaces: bool = True) -> list:
    """Every character of a page (text layer) in reading order.

    PyMuPDF does **not** report space characters in ``rawdict`` — they only
    exist as gaps between glyph boxes.  To make multi-word searches work we
    synthesise space characters from those gaps (``synth_spaces``), and mark the
    first character of every line so whole-word checks know where words end.
    """
    chars: list = []
    try:
        raw = page.get_text("rawdict")
    except Exception:
        return chars
    # A shaped write leaves two text objects on the page: the glyph run (lossy
    # Unicode) and the invisible search layer (exact Unicode).  Keep only the
    # search layer so a Hindi word is not found twice.
    _all = [sp for _b in raw.get("blocks", []) if _b.get("type", 0) == 0
            for _l in _b.get("lines", []) for sp in _l.get("spans", [])]
    try:
        from .textutil import filter_overlay_spans
        _keep = {id(sp) for sp in filter_overlay_spans(_all)}
    except Exception:
        _keep = {id(sp) for sp in _all}
    for bi, block in enumerate(raw.get("blocks", [])):
        if block.get("type", 0) != 0:
            continue
        for li, line in enumerate(block.get("lines", [])):
            first_in_line = True
            _spans = [sp for sp in line.get("spans", []) if id(sp) in _keep]
            if len(_spans) != len(line.get("spans", [])):
                for sp in line.get("spans", []):
                    pass
            for si, span in enumerate(_spans):
                size = float(span.get("size") or 10)
                span_ref = {"bbox": span.get("bbox"), "origin": span.get("origin"),
                            "size": size, "font": span.get("font", ""),
                            "color": span.get("color", 0), "flags": span.get("flags", 0),
                            "ascender": span.get("ascender"), "descender": span.get("descender"),
                            "text": span.get("text") or "".join(
                                ch.get("c", "") for ch in (span.get("chars") or []))}
                real = []
                for ci, ch in enumerate(span.get("chars") or []):
                    c = ch.get("c", "")
                    if not c:
                        continue
                    cb = ch.get("bbox") or span.get("bbox") or (0, 0, 0, 0)
                    real.append((ci, c, cb, ch.get("origin")))
                # gaps inside a span -> virtual spaces
                for k, (ci, c, cb, orig) in enumerate(real):
                    if synth_spaces and not first_in_line:
                        prev = real[k - 1] if k else None
                        if prev is not None:
                            gap = cb[0] - prev[2][2]
                            if gap > 0.22 * size:
                                chars.append(GChar(
                                    ch=" ", raw=" ", x0=prev[2][2], y0=cb[1],
                                    x1=cb[0], y1=cb[3], size=size, kind="text",
                                    origin=(prev[2][2], cb[3]), span_ref=span_ref,
                                    block=bi, line=li, span=si, cindex=ci,
                                    synthetic=True))
                    chars.append(GChar(
                        ch=c, raw=c, x0=cb[0], y0=cb[1], x1=cb[2], y1=cb[3], size=size,
                        kind="text",
                        origin=tuple(orig or span.get("origin") or (cb[0], cb[3])),
                        span_ref=span_ref, block=bi, line=li, span=si, cindex=ci,
                        line_break=first_in_line))
                    first_in_line = False
                # gap between spans (same line) -> virtual space
                if synth_spaces and len(real) >= 2 and si + 1 < len(_spans):
                    nxt = _spans[si + 1]
                    nb = nxt.get("bbox")
                    if nb and nb[0] - real[-1][2][2] > 0.22 * size:
                        chars.append(GChar(
                            ch=" ", raw=" ", x0=real[-1][2][2], y0=real[-1][2][1],
                            x1=nb[0], y1=real[-1][2][3], size=size, kind="text",
                            origin=(real[-1][2][2], real[-1][2][3]), span_ref=span_ref,
                            block=bi, line=li, span=si, cindex=real[-1][0],
                            synthetic=True))
    return _cluster_geometry(chars)


def ocr_chars(words: list, *, case_sensitive: bool = False) -> list:
    """OCR words -> characters (word boxes subdivided proportionally).

    Subdivision is only used for highlight rectangles; rewriting always happens
    on whole words, which is why the OCR layer re-flows a full line.
    """
    chars: list = []
    for wi, w in enumerate(words or []):
        txt = (w.get("text") or "").strip()
        if not txt:
            continue
        bb = list(w.get("bbox") or (0, 0, 0, 0))
        n = len(txt)
        wdt = max(0.1, bb[2] - bb[0])
        for k, ch in enumerate(txt):
            x0 = bb[0] + wdt * k / n
            x1 = bb[0] + wdt * (k + 1) / n
            chars.append(GChar(ch=ch, raw=ch,
                               x0=x0, y0=bb[1], x1=x1, y1=bb[3],
                               size=max(4.0, bb[3] - bb[1]), kind="ocr",
                               origin=(x0, bb[3]), word_index=wi, word_text=txt,
                               word_offset=k, line_break=(k == 0)))
    return chars


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def _union(chars):
    if not chars:
        return (0, 0, 0, 0)
    return (min(c.x0 for c in chars), min(c.y0 for c in chars),
            max(c.x1 for c in chars), max(c.y1 for c in chars))


class _Stream:
    """Character list + folded text (folding depends on the case sensitivity,
    which is only known when searching — so it happens here, not at build time)."""

    __slots__ = ("chars", "folded", "n")

    def __init__(self, chars, case_sensitive: bool):
        self.chars = chars
        self.folded = [fold_char(c.raw, case_sensitive) for c in chars]
        self.n = len(chars)

    def is_space(self, i: int) -> bool:
        f = self.folded[i]
        return f == "" or f in WS

    def line_break_at(self, i: int) -> bool:
        """True when position i starts a new visual line (or new word/ocr block)."""
        c = self.chars[i]
        if c.line_break:
            return True
        if i <= 0:
            return False
        p = self.chars[i - 1]
        if c.kind != p.kind:
            return True
        if c.y0 > p.y1 + 0.5:
            return True
        if c.kind == "ocr" and c.word_index != p.word_index:
            return True
        return False


def _match_token(st: _Stream, pos: int, token: str):
    """Consume ``token`` starting at ``pos``; index after it, or None."""
    i, ti = pos, 0
    while ti < len(token):
        if i >= st.n:
            return None
        if st.is_space(i):
            return None
        f = st.folded[i]
        if f and token.startswith(f, ti):
            ti += len(f)
            i += 1
        else:
            return None
    return i


def _consume_gap(st: _Stream, i: int, *, dehyphenate: bool, allow_line_break: bool):
    """Consume the break between two tokens -> (new_index, real_break_found)."""
    j, broke = i, False
    # A token may end in the middle of an OCR word ("Amt" inside "Amt:") — the
    # rest of that word belongs to the gap (and is preserved on replacement).
    if j > 0 and st.chars[j - 1].kind == "ocr":
        prev = st.chars[j - 1]
        k = j
        # skip the un-spaced remainder of that OCR word ("Amt" inside "Amt:"),
        # but stop at whitespace so lines grouped as one OCR word still work
        while k < st.n and st.chars[k].kind == "ocr" and \
                st.chars[k].word_index == prev.word_index and not st.is_space(k):
            k += 1
        if k > j:
            j = k
            broke = True
    while j < st.n:
        if st.is_space(j):
            broke = True
            j += 1
            continue
        ch = st.folded[j]
        if dehyphenate and ch in HYPHENS:
            # a hyphen only acts as a separator when it is NOT glued to the
            # following word:  "well-" + newline,  "well - known",  "well – known"
            nxt = j + 1
            glued = nxt < st.n and not st.is_space(nxt) and not st.line_break_at(nxt)
            if not glued:
                broke = True
                j += 1
                continue
        if allow_line_break and st.line_break_at(j):
            # chars[j] starts a new line/word: the break is *before* it, so the
            # next token starts right here (never consume the char itself).
            return j, True
        break
    return j, broke


def find_matches(chars: list, needle: str, *, case_sensitive: bool = False,
                 whole_word: bool = False, regex: bool = False,
                 dehyphenate: bool = True, allow_line_break: bool = True,
                 max_hits: int = 3000) -> list:
    """Search a character list for ``needle``; returns :class:`Match` objects."""
    if not needle or not chars:
        return []
    if regex:
        return _find_regex(chars, needle, case_sensitive, whole_word, max_hits)

    st = _Stream(chars, case_sensitive)
    raw_tokens = [t for t in "".join(fold_char(c, case_sensitive) for c in needle).split() if t]
    # hyphen/dash-only tokens ("offer - well known") are separators, not tokens
    tokens = [t for t in raw_tokens if any(c.isalnum() for c in t)]
    if not tokens:
        return []
    out: list = []
    first = tokens[0]
    for start in range(st.n):
        if st.is_space(start) or not st.folded[start] or \
                not first.startswith(st.folded[start]):
            continue
        end = _match_token(st, start, first)
        if end is None:
            continue
        consumed = list(range(start, end))
        ok = True
        for tk in tokens[1:]:
            gap_start = end
            j, broke = _consume_gap(st, end, dehyphenate=dehyphenate,
                                    allow_line_break=allow_line_break)
            if not broke:
                ok = False
                break
            end2 = _match_token(st, j, tk)
            if end2 is None:
                ok = False
                break
            consumed.extend(range(gap_start, end2))   # gap + token characters
            end = end2
        if not ok:
            continue
        if whole_word:
            lo, hi = consumed[0], consumed[-1]
            if lo > 0 and not st.is_space(lo - 1) and not st.line_break_at(lo) \
                    and is_word_char(st.chars[lo - 1].raw):
                continue
            if hi + 1 < st.n and not st.is_space(hi + 1) \
                    and not st.line_break_at(hi + 1) and is_word_char(st.chars[hi + 1].raw):
                continue
        hit = [st.chars[k] for k in consumed]
        out.append(Match(chars=hit, text="".join(h.raw for h in hit), rect=_union(hit),
                         kind="ocr" if hit[0].kind == "ocr" else "text"))
        if len(out) >= max_hits:
            break
    return out


def _find_regex(chars, pattern, case_sensitive, whole_word, max_hits) -> list:
    if not chars:
        return []
    st = _Stream(chars, case_sensitive)
    buf, idx_map = [], []
    for idx, c in enumerate(chars):
        if idx and st.line_break_at(idx):
            buf.append("\n")            # so ^ and $ work per visual line
            idx_map.append(idx)
        for ch in st.folded[idx]:
            buf.append(ch)
            idx_map.append(idx)
    text = "".join(buf)
    flags = re.MULTILINE | (0 if case_sensitive else re.IGNORECASE)
    pat = r"(?<!\w)(?:%s)(?!\w)" % pattern if whole_word else pattern
    try:
        rx = re.compile(pat, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regular expression: {exc}") from exc
    out: list = []
    for m in rx.finditer(text):
        if m.start() == m.end():
            continue
        idxs = sorted(set(idx_map[m.start():m.end()]))
        hit = [chars[i] for i in idxs]
        out.append(Match(chars=hit, text="".join(h.raw for h in hit),
                         rect=_union(hit),
                         kind="ocr" if hit[0].kind == "ocr" else "text"))
        if len(out) >= max_hits:
            break
    return out


def search_page(page, needle: str, **kw) -> list:
    return find_matches(page_chars(page, case_sensitive=kw.get("case_sensitive", False)),
                        needle, **kw)


# --------------------------------------------------------------------------- #
# Context + geometry helpers for the UI and the replace engine
# --------------------------------------------------------------------------- #
def context_for(chars: list, match: Match, radius: int = 45) -> str:
    ids = {id(c) for c in match.chars}
    lo = hi = None
    for i, c in enumerate(chars):
        if id(c) in ids:
            lo = i if lo is None else lo
            hi = i
    if lo is None:
        return match.text
    before = "".join(c.raw for c in chars[max(0, lo - radius):lo])
    after = "".join(c.raw for c in chars[hi + 1:hi + 1 + radius])
    return (re.sub(r"\s+", " ", before).strip() + " ⟦" + match.text + "⟧ " +
            re.sub(r"\s+", " ", after).strip()).strip()


def line_window(chars: list, match: Match, page_width: float | None = None):
    """Where a replacement may be written and how much room it has."""
    first, last = match.chars[0], match.chars[-1]
    limit = None
    for c in chars:
        if c is last or c.kind != last.kind:
            continue
        same_line = (c.word_index == last.word_index) if c.kind == "ocr" else \
            (c.block == last.block and c.line == last.line)
        if same_line and c.x0 > last.x1 - 1e-6 and not c.is_space:
            limit = c.x0 if limit is None else min(limit, c.x0)
    if limit is None:
        limit = page_width
    avail = (limit - first.x0) if limit else None
    return {"x": first.x0, "baseline": first.origin[1] if first.origin else first.y1,
            "y0": min(c.y0 for c in match.chars), "y1": max(c.y1 for c in match.chars),
            "size": first.size, "limit": limit, "available": avail,
            "width": last.x1 - first.x0}


def page_has_text(page) -> bool:
    try:
        return bool(page.get_text("text").strip())
    except Exception:
        return False
