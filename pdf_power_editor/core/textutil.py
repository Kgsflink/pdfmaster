"""
Text / font / colour utilities shared by every editing tool.

Highlights
----------
* Latin-1 sanitiser for the 14 built-in PDF fonts.
* Font mapper for the built-in base-14 fonts (Helvetica / Times / Courier).
* ``FontPool``: resolves the *best* font for edited text —
    1. the original embedded font of the span (perfect style match) when it
       contains every glyph of the new text (subset fonts are detected!),
    2. a matching system font (Arial / Times / Courier / DejaVu / Liberation …),
    3. the built-in base-14 font with Latin-1 substitution as last resort.
  This is what makes replacements keep the ORIGINAL look and stops non-Latin
  text from turning into "?".
* Style helpers: PyMuPDF span flags -> bold / italic / serif / mono / super.
"""
from __future__ import annotations

import os
import re
import sys
import threading

import pymupdf as fitz

# --------------------------------------------------------------------------- #
# Latin-1 substitution table (only used when no real font can be embedded)
# --------------------------------------------------------------------------- #
LATIN1_FIX = {
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "`": "'",
    "\u2014": "-", "\u2013": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": "...", "\u2022": "*", "\u00b7": ".", "\u00b0": " deg",
    "\u00d7": "x", "\u00f7": "/", "\u20b9": "Rs", "\u20ac": "EUR",
    "\u00a3": "GBP", "\u00a5": "Y", "\u00a9": "(c)", "\u00ae": "(R)",
    "\u2122": "(TM)", "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
    "\ufb03": "ffi", "\ufb04": "ffl", "\u00a0": " ", "\u2009": " ",
    "\u202f": " ", "\u200b": "", "\u200c": "", "\u200d": "",
    "\u2192": "->", "\u2190": "<-", "\u21d2": "=>", "\u2264": "<=", "\u2265": ">=",
    "\u2260": "!=", "\u221e": "inf", "\u03b1": "alpha", "\u03b2": "beta",
    "\u03c0": "pi", "\u00b1": "+/-", "\u2153": "1/3", "\u00bc": "1/4",
}


def sanitize_text(s: str) -> str:
    """Make text safe for the 14 built-in (Latin-1) PDF fonts."""
    if not s:
        return s or ""
    return "".join(LATIN1_FIX.get(ch, ch if ord(ch) < 256 else "?") for ch in s)


def needs_unicode_font(s: str) -> bool:
    """True when the text contains characters Latin-1 cannot encode."""
    return any(ord(ch) > 255 for ch in (s or ""))


# --------------------------------------------------------------------------- #
# Base-14 font families
# --------------------------------------------------------------------------- #
FONT_GROUPS = {
    "helv": ("helv", "hebo", "heit", "hebi"),
    "tiro": ("tiro", "tibo", "tiit", "tibi"),
    "cour": ("cour", "cobo", "coit", "cobi"),
}
FONT_ROOT = {
    "hebo": "helv", "heit": "helv", "hebi": "helv",
    "tibo": "tiro", "tiit": "tiro", "tibi": "tiro",
    "cobo": "cour", "coit": "cour", "cobi": "cour",
}
BOLD_SUFFIXES = ("bo", "bi")
ITALIC_SUFFIXES = ("it", "bi")

# nicer labels for the UI
FONT_LABELS = {
    "helv": "Sans (Helvetica/Arial)", "tiro": "Serif (Times)",
    "cour": "Mono (Courier)",
}


def font_root(name: str) -> str:
    return FONT_ROOT.get(name, name if name in FONT_GROUPS else "helv")


def style_font(family: str, bold: bool = False, italic: bool = False) -> str:
    base, b, i, bi = FONT_GROUPS.get(family or "helv", FONT_GROUPS["helv"])
    return bi if (bold and italic) else b if bold else i if italic else base


def map_font(fontname: str, flags: int = 0) -> str:
    """Map an arbitrary PDF font name + span flags to a built-in base-14 name."""
    f = (fontname or "").lower()
    mono = bool(flags & 8) or "courier" in f or "mono" in f
    serif = bool(flags & 4) or any(k in f for k in ("times", "serif", "roman",
                                                    "georgia", "book", "palatino",
                                                    "garamond", "cambria"))
    bold = bool(flags & 16) or any(k in f for k in ("bold", "black", "heavy",
                                                    "semibold", "demi"))
    italic = bool(flags & 2) or "italic" in f or "oblique" in f
    if mono:
        return style_font("cour", bold, italic)
    if serif:
        return style_font("tiro", bold, italic)
    return style_font("helv", bold, italic)


def style_from_flags(flags: int) -> dict:
    """PyMuPDF span flags -> style switches (bit0 super, bit1 ital, bit2 serif,
    bit3 mono, bit4 bold)."""
    return {"bold": bool(flags & 16), "italic": bool(flags & 2),
            "serif": bool(flags & 4), "mono": bool(flags & 8),
            "superscript": bool(flags & 1)}


def family_of_font(fontname: str, flags: int = 0) -> str:
    """'helv' | 'tiro' | 'cour' for an arbitrary font name."""
    return font_root(map_font(fontname, flags))


# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #
def int_to_rgb(c) -> tuple:
    if isinstance(c, (tuple, list)):
        vals = [float(x) for x in c[:3]]
        return tuple(v / 255.0 if v > 1.0 else v for v in vals)
    c = int(c or 0)
    return ((c >> 16 & 255) / 255.0, (c >> 8 & 255) / 255.0, (c & 255) / 255.0)


def parse_color(s, default=None):
    """'#rrggbb' / 'rgb(1,2,3)' / [r,g,b] -> (r,g,b) floats; else default."""
    if s is None:
        return default
    if isinstance(s, (list, tuple)):
        try:
            vals = [float(x) for x in s[:3]]
            if max(vals) > 1.0:
                vals = [v / 255.0 for v in vals]
            return tuple(vals)
        except Exception:
            return default
    txt = str(s).strip()
    try:
        if txt.startswith("rgb"):
            parts = txt[txt.index("(") + 1:txt.rindex(")")].split(",")
            vals = [float(p.strip()) for p in parts[:3]]
            if max(vals) > 1.0:
                vals = [v / 255.0 for v in vals]
            return tuple(vals)
        txt = txt.lstrip("#")
        if len(txt) == 3:
            txt = "".join(ch * 2 for ch in txt)
        return tuple(int(txt[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        return default


def rgb_to_hex(rgb) -> str:
    try:
        return "#%02x%02x%02x" % tuple(int(max(0.0, min(1.0, float(v))) * 255) for v in rgb[:3])
    except Exception:
        return "#000000"


# --------------------------------------------------------------------------- #
# System fonts
# --------------------------------------------------------------------------- #
IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"

# Fonts shipped *with the app* (``<root>/fonts``) always win: they make Hindi /
# Devanagari (and any other bundled script) work on a machine that has no
# system fonts at all — which is exactly the case on a bare Linux box, in a
# container and on Termux.
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_FONT_DIR = os.path.join(APP_DIR, "fonts")

FONT_DIRS = [
    LOCAL_FONT_DIR,
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    os.path.expanduser(r"~\AppData\Local\Microsoft\Windows\Fonts"),
    "/usr/share/fonts/truetype",
    "/usr/share/fonts/TTF",
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "/system/fonts",                                   # Android / Termux
    "/data/data/com.termux/files/usr/share/fonts",     # Termux
    "/Library/Fonts", "/System/Library/Fonts",         # macOS
]

# candidate file names per family and style (first existing + glyph-covering wins)
SYSTEM_FONT_NAMES = {
    "sans": {
        "normal": ["arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf",
                   "DejaVuSans.ttf", "NotoSans-Regular.ttf", "Roboto-Regular.ttf",
                   "segoeui.ttf", "calibri.ttf", "Helvetica.ttc"],
        "bold": ["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf",
                 "DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf", "Roboto-Bold.ttf",
                 "segoeuib.ttf", "calibrib.ttf"],
        "italic": ["ariali.ttf", "Arial Italic.ttf", "LiberationSans-Italic.ttf",
                   "DejaVuSans-Oblique.ttf", "NotoSans-Italic.ttf", "Roboto-Italic.ttf",
                   "segoeuii.ttf", "calibrii.ttf"],
        "bolditalic": ["arialbi.ttf", "Arial Bold Italic.ttf",
                       "LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf",
                       "NotoSans-BoldItalic.ttf", "Roboto-BoldItalic.ttf",
                       "segoeuiz.ttf", "calibriz.ttf"],
    },
    "serif": {
        "normal": ["times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf",
                   "DejaVuSerif.ttf", "NotoSerif-Regular.ttf", "georgia.ttf",
                   "Times.ttc"],
        "bold": ["timesbd.ttf", "Times New Roman Bold.ttf",
                 "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf",
                 "NotoSerif-Bold.ttf", "georgiab.ttf"],
        "italic": ["timesi.ttf", "Times New Roman Italic.ttf",
                   "LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf",
                   "NotoSerif-Italic.ttf", "georgiai.ttf"],
        "bolditalic": ["timesbi.ttf", "Times New Roman Bold Italic.ttf",
                       "LiberationSerif-BoldItalic.ttf", "DejaVuSerif-BoldItalic.ttf",
                       "NotoSerif-BoldItalic.ttf", "georgiaz.ttf"],
    },
    "mono": {
        "normal": ["cour.ttf", "Courier New.ttf", "LiberationMono-Regular.ttf",
                   "DejaVuSansMono.ttf", "NotoSansMono-Regular.ttf", "consola.ttf"],
        "bold": ["courbd.ttf", "Courier New Bold.ttf", "LiberationMono-Bold.ttf",
                 "DejaVuSansMono-Bold.ttf", "NotoSansMono-Bold.ttf", "consolab.ttf"],
        "italic": ["couri.ttf", "Courier New Italic.ttf", "LiberationMono-Italic.ttf",
                   "DejaVuSansMono-Oblique.ttf"],
        "bolditalic": ["courbi.ttf", "Courier New Bold Italic.ttf",
                       "LiberationMono-BoldItalic.ttf", "DejaVuSansMono-BoldOblique.ttf"],
    },
}

# Unicode-capable fonts per script (Windows / Linux / Android / macOS / app-local)
_WINFONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
_LF = LOCAL_FONT_DIR


def _L(name: str) -> str:
    return os.path.join(_LF, name)


SCRIPT_FONTS = {
    "devanagari": [_L("NotoSansDevanagari-Regular.ttf"), _L("NotoSerifDevanagari-Regular.ttf"),
                   _L("NotoSansDevanagari-Bold.ttf"),
                   os.path.join(_WINFONTS, "nirmala.ttf"), os.path.join(_WINFONTS, "mangal.ttf"),
                   "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
                   "/usr/share/fonts/truetype/Gargi/Gargi.ttf",
                   "/system/fonts/NotoSansDevanagari-Regular.ttf",
                   "/system/fonts/DroidSansDevanagari-Regular.ttf"],
    "bengali": [_L("NotoSansBengali-Regular.ttf"),
                os.path.join(_WINFONTS, "nrkblk.ttf"), os.path.join(_WINFONTS, "vrinda.ttf"),
                "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"],
    "tamil": [_L("NotoSansTamil-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
              os.path.join(_WINFONTS, "latha.ttf"),
              "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"],
    "telugu": [_L("NotoSansTelugu-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
               "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf"],
    "gujarati": [_L("NotoSansGujarati-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
                 os.path.join(_WINFONTS, "shruti.ttf")],
    "gurmukhi": [_L("NotoSansGurmukhi-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
                 os.path.join(_WINFONTS, "raavi.ttf")],
    "kannada": [_L("NotoSansKannada-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
                "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf"],
    "malayalam": [_L("NotoSansMalayalam-Regular.ttf"), os.path.join(_WINFONTS, "nirmala.ttf"),
                  "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf"],
    "arabic": [_L("NotoSansArabic-Regular.ttf"),
               os.path.join(_WINFONTS, "arial.ttf"), os.path.join(_WINFONTS, "tahoma.ttf"),
               os.path.join(_WINFONTS, "segoeui.ttf"),
               "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "hebrew": [_L("NotoSansHebrew-Regular.ttf"), os.path.join(_WINFONTS, "arial.ttf"),
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "cyrillic": [os.path.join(_WINFONTS, "arial.ttf"),
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "greek": [os.path.join(_WINFONTS, "arial.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "thai": [_L("NotoSansThai-Regular.ttf"), os.path.join(_WINFONTS, "leelawui.ttf"),
             "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"],
    "chinese": [_L("NotoSansSC-Regular.otf"),
                os.path.join(_WINFONTS, "msyh.ttc"), os.path.join(_WINFONTS, "simsun.ttc"),
                "/system/fonts/NotoSansCJK-Regular.ttc", "/system/fonts/DroidSansFallback.ttf",
                "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"],
    "japanese": [_L("NotoSansJP-Regular.otf"), os.path.join(_WINFONTS, "meiryo.ttc"),
                 os.path.join(_WINFONTS, "msgothic.ttc"),
                 "/system/fonts/NotoSansCJK-Regular.ttc"],
    "korean": [_L("NotoSansKR-Regular.otf"), os.path.join(_WINFONTS, "malgun.ttf"),
               "/system/fonts/NotoSansCJK-Regular.ttc"],
}

# Bold face per script (used when the original span was bold)
SCRIPT_FONT_BOLD = {
    "devanagari": [_L("NotoSansDevanagari-Bold.ttf"), os.path.join(_WINFONTS, "nirmalab.ttf"),
                   os.path.join(_WINFONTS, "mangalb.ttf")],
}


def script_paths(script: str | None, bold: bool = False) -> list:
    out = list(SCRIPT_FONTS.get(script or "", []))
    if bold and script in SCRIPT_FONT_BOLD:
        out = list(SCRIPT_FONT_BOLD[script]) + out
    return out


def local_font_files() -> list:
    """Font files bundled inside the app (``<root>/fonts``)."""
    try:
        return sorted(os.path.join(LOCAL_FONT_DIR, f) for f in os.listdir(LOCAL_FONT_DIR)
                      if f.lower().endswith((".ttf", ".otf", ".ttc")))
    except Exception:
        return []


# Unicode-capable general purpose fonts (last resort)
UNICODE_FALLBACKS = [
    "/system/fonts/NotoSansCJK-Regular.ttc",
    "/system/fonts/DroidSansFallback.ttf",
    "/system/fonts/NotoSans-Regular.ttf",
    os.path.join(_WINFONTS, "arialuni.ttf"),
    os.path.join(_WINFONTS, "seguisym.ttf"),
    os.path.join(_WINFONTS, "nirmala.ttf"),
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

_SCRIPT_RANGES = [
    ("devanagari", (0x0900, 0x097F)), ("bengali", (0x0980, 0x09FF)),
    ("gurmukhi", (0x0A00, 0x0A7F)), ("gujarati", (0x0A80, 0x0AFF)),
    ("tamil", (0x0B80, 0x0BFF)), ("telugu", (0x0C00, 0x0C7F)),
    ("kannada", (0x0C80, 0x0CFF)), ("malayalam", (0x0D00, 0x0D7F)),
    ("thai", (0x0E00, 0x0E7F)), ("arabic", (0x0600, 0x06FF)),
    ("hebrew", (0x0590, 0x05FF)), ("cyrillic", (0x0400, 0x04FF)),
    ("greek", (0x0370, 0x03FF)), ("japanese", (0x3040, 0x30FF)),
    ("chinese", (0x4E00, 0x9FFF)), ("korean", (0xAC00, 0xD7AF)),
]


def script_of_text(text: str):
    """Dominant non-Latin script of a string (or None)."""
    counts: dict = {}
    for ch in text or "":
        cp = ord(ch)
        for name, (lo, hi) in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return None
    return max(counts, key=counts.get)


_scan_cache: dict = {}


def find_unicode_font(text: str):
    """Best font for non-Latin text: script fonts first, then a directory scan."""
    script = script_of_text(text)
    if script:
        for p in SCRIPT_FONTS.get(script, []):
            if os.path.exists(p) and font_covers(p, text):
                return p
    for p in UNICODE_FALLBACKS:
        if os.path.exists(p) and font_covers(p, text):
            return p
    key = "".join(sorted(set(text)))[:40]
    if key in _scan_cache:
        return _scan_cache[key]
    found = None
    tried = 0
    for d in FONT_DIRS:
        if found or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for fn in files:
                if not fn.lower().endswith((".ttf", ".otf", ".ttc")):
                    continue
                tried += 1
                if tried > 600:
                    break
                p = os.path.join(root, fn)
                if font_covers(p, text):
                    found = p
                    break
            if found or tried > 600:
                break
    _scan_cache[key] = found
    return found


def _find_in_dirs(filename: str):
    for d in FONT_DIRS:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


_glyph_cache: dict = {}
_glyph_lock = threading.Lock()


def font_covers(fontfile: str, text: str) -> bool:
    """Cheap glyph-coverage test for a font file (cached)."""
    if not fontfile or not text:
        return bool(fontfile)
    key = (fontfile, text)
    with _glyph_lock:
        if key in _glyph_cache:
            return _glyph_cache[key]
    ok = False
    try:
        fnt = fitz.Font(fontfile=fontfile)
        ok = all(fnt.has_glyph(ord(ch)) for ch in text if ch not in " \t\r\n")
    except Exception:
        ok = False
    with _glyph_lock:
        _glyph_cache[key] = ok
    return ok


def find_system_font(family: str, bold: bool = False, italic: bool = False,
                     text: str | None = None):
    """Best system font file for family/style that also covers ``text``."""
    style = ("bolditalic" if (bold and italic) else "bold" if bold
             else "italic" if italic else "normal")
    names = SYSTEM_FONT_NAMES.get(family, SYSTEM_FONT_NAMES["sans"])[style]
    fallback = None
    for name in names:
        p = _find_in_dirs(name)
        if not p:
            continue
        if text is None or font_covers(p, text):
            return p
        fallback = fallback or p
    if text:                                   # try the other families / unicode fonts
        for fam in ("sans", "serif"):
            if fam == family:
                continue
            for name in SYSTEM_FONT_NAMES[fam][style]:
                p = _find_in_dirs(name)
                if p and font_covers(p, text):
                    return p
        for p in UNICODE_FALLBACKS:
            if os.path.exists(p) and font_covers(p, text):
                return p
    return fallback


# --------------------------------------------------------------------------- #
# FontPool — resolve the font used to write *new* text on a page
# --------------------------------------------------------------------------- #
class FontPool:
    """Caches fonts extracted from the PDF (so replacements keep the original
    typeface) and system fonts. Thread-safe."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._extracted: dict = {}        # xref -> (path|None, basefont, ext)
        self._embedded_names: dict = {}   # (path) -> fontname registered on page
        self.warnings: list = []

    # ---------------------------------------------------------------- extract
    def extract_embedded(self, doc, xref: int):
        """Extract an embedded font file to disk (cached). Returns path|None."""
        with self._lock:
            if xref in self._extracted:
                return self._extracted[xref]
        path = None
        try:
            name, ext, _t, buf = doc.extract_font(xref)
            if buf and ext.lower() in ("ttf", "otf", "cff", "pfa", "pfb", "ttc"):
                path = os.path.join(self.cache_dir, f"emb_{xref}.{ext.lower()}")
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(buf)
        except Exception:
            path = None
        with self._lock:
            self._extracted[xref] = path
        return path

    def span_font_path(self, doc, page, span_font_name: str):
        """Find the embedded file behind a span's font name (or None)."""
        try:
            for entry in page.get_fonts(full=True):
                xref, ext, _type, basefont, resname, _enc, _refs = entry[:7]
                if (resname or "") == span_font_name or (basefont or "") == span_font_name:
                    return self.extract_embedded(doc, xref)
        except Exception:
            pass
        return None

    # ---------------------------------------------------------------- resolve
    def resolve(self, doc, page, span: dict, text: str):
        """Return (fontname, fontfile|None, note).

        fontname is the name to hand to PyMuPDF; fontfile may be None for the
        built-in base-14 fonts.
        """
        family = family_of_font(span.get("font", ""), span.get("flags", 0))
        flags = span.get("flags", 0)
        bold = bool(flags & 16) or "bold" in (span.get("font") or "").lower()
        italic = bool(flags & 2) or any(k in (span.get("font") or "").lower()
                                        for k in ("italic", "oblique"))

        # 1) the page's own embedded font — exact look, if it has all glyphs
        emb = self.span_font_path(doc, page, span.get("font", ""))
        if emb and font_covers(emb, text):
            return ("PPE_" + os.path.basename(emb).split(".")[0][:24], emb, "embedded")

        # 1b) "base-14" names (Helvetica / Times / Courier and their clones) are
        #     built into every PDF reader: for Latin-1 text they give the exact
        #     original look with no font embedding at all.
        fname = (span.get("font") or "").lower()
        base14_name = None
        if family == "cour" or any(k in fname for k in ("courier", "mono")):
            base14_name = "cour"
        elif family == "tiro" or any(k in fname for k in ("times", "roman", "serif")):
            base14_name = "tiro"
        elif any(k in fname for k in ("helvet", "helv", "arial", "sans")):
            base14_name = "helv"
        if base14_name and not needs_unicode_font(text):
            return (style_font(base14_name, bold, italic), None, "base14")

        # 2) a system font of the same family/style that covers the text
        sysfont = find_system_font(family, bold, italic, text)
        if sysfont and (not text or font_covers(sysfont, text)):
            return ("PPE_" + os.path.basename(sysfont).split(".")[0][:24], sysfont, "system")

        # 3) a script-specific / any Unicode font (Devanagari, CJK, Arabic …)
        if text and needs_unicode_font(text):
            p = find_unicode_font(text)
            if p:
                return ("PPE_" + os.path.basename(p).split(".")[0][:24], p, "unicode-fallback")
            self.warnings.append(f"no font with glyphs for: {text[:40]!r}")

        # 4) built-in base-14 (with Latin-1 substitution by the caller)
        return (map_font(span.get("font", ""), flags), None, "base14")


def resolve_font_for_text(doc, page, span: dict, text: str,
                          pool: FontPool | None = None):
    """Convenience wrapper (creates a throwaway pool when none is given)."""
    pool = pool or FontPool(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "_fontcache"))
    return pool.resolve(doc, page, span, text)


def write_text(page, point, text, fontname, fontfile, size, color,
               render_mode: int = 0):
    """insert_text wrapper that tolerates the fontname/fontfile combination."""
    kwargs = dict(fontname=fontname, fontsize=size, color=color, overlay=True)
    if fontfile:
        kwargs["fontfile"] = fontfile
    if render_mode:
        kwargs["render_mode"] = render_mode
    return page.insert_text(point, text, **kwargs)


def text_width(text: str, fontname: str, fontfile: str | None, size: float) -> float:
    """Width of ``text`` in points, robust for embedded/system fonts."""
    if fontfile:
        try:
            fnt = fitz.Font(fontfile=fontfile)
            return fnt.text_length(text, fontsize=size)
        except Exception:
            pass
    try:
        return fitz.get_text_length(text, fontname=fontname, fontsize=size)
    except Exception:
        return size * 0.55 * len(text)


# --------------------------------------------------------------------------- #
# Complex-script shaping (Hindi / Devanagari and friends)
# --------------------------------------------------------------------------- #
# Indic / Arabic / Thai text cannot be written glyph-by-glyph: a consonant
# cluster such as "न्द" or a vowel sign such as "ि" is *re-shaped* around its
# base character (reordering + ligatures), and ``insert_text()`` simply draws
# the raw code points in logical order — which is why "हिन्दी" used to come out
# as "हिन ् दी".  PyMuPDF's HTML box runs a real text shaper (HarfBuzz), so the
# only correct way to write these scripts is an HTML box with the right font.
COMPLEX_SCRIPTS = {"devanagari", "bengali", "gurmukhi", "gujarati", "tamil",
                   "telugu", "kannada", "malayalam", "arabic", "hebrew", "thai"}


def needs_shaping(text: str) -> bool:
    """True when ``text`` must go through the shaper (Indic / Arabic / …)."""
    return script_of_text(text) in COMPLEX_SCRIPTS


def _css_family(fontfile: str) -> str:
    return "PPEShape_" + os.path.basename(fontfile).split(".")[0].replace(" ", "")


def _shape_css(fontfile: str, size: float, color=(0, 0, 0), opacity: float = 1.0,
               align: str = "left") -> str:
    fam = _css_family(fontfile)
    fname = os.path.basename(fontfile)
    rgb = "rgb(%d,%d,%d)" % tuple(int(max(0.0, min(1.0, float(c))) * 255) for c in color[:3])
    stack = "%s,'Noto Sans','DejaVu Sans','Noto Sans Devanagari',sans-serif" % fam
    return ("@font-face{font-family:%s;src:url(%s);}\n"
            "*{font-family:%s;font-size:%gpx;color:%s;white-space:nowrap;"
            "margin:0;padding:0;text-align:%s;line-height:1.18;%s}"
            % (fam, fname, stack, float(size), rgb, align,
               "" if opacity >= 1 else "opacity:%g;" % float(opacity)))


def _ink_rows(page, clip, limit=3_000_000):
    """Rough ink bounding box (x0, x1 rows) of a page clip — pure python, cheap
    for the small calibration strips this is used on."""
    try:
        pix = page.get_pixmap(clip=clip, colorspace=fitz.csGRAY)
        data = pix.samples
        if len(data) > limit:
            return None
        w, h = pix.width, pix.height
        n = pix.n
        xs, ys = [], []
        for y in range(h):
            row = data[y * w * n:(y + 1) * w * n:n]
            if min(row, default=255) < 200:
                ys.append(y)
        if not ys:
            return None
        for x in range(w):
            col = data[x * n:x * n + h * w * n:w * n]
            if min(col, default=255) < 200:
                xs.append(x)
        if not xs:
            return None
        # pixmap pixels are at 1:1 with PDF points for a clip without a matrix
        return (clip.x0 + xs[0], clip.y0 + ys[0], clip.x0 + xs[-1] + 1, clip.y0 + ys[-1] + 1)
    except Exception:
        return None


_SHAPE_CAL: dict = {}
_SHAPE_LOCK = threading.Lock()
_SHAPE_SAMPLE = "\u0915\u0943\u092a\u092f\u093e \u0928\u092e\u0938\u094d\u0924\u0947 \u0936\u094d\u0930\u0940 Ag 123"


def shape_metrics(fontfile: str, size: float) -> dict:
    """Measure, once per (font, size), how the shaper lays text out.

    Returns ``{"offset": top→baseline distance, "ratio": shaped/naive width,
    "ah": ascender height above the baseline in the shaper's line box}``.
    """
    if not fontfile:
        return {"offset": 0.90 * size + 1.0, "ratio": 1.0, "ok": False}
    key = (fontfile, round(float(size), 2))
    with _SHAPE_LOCK:
        if key in _SHAPE_CAL:
            return _SHAPE_CAL[key]
    res = {"offset": 0.90 * size + 1.0, "ratio": 1.0, "ok": False}
    try:
        doc = fitz.open()
        page = doc.new_page(width=1400, height=200)
        top = 40.0
        page.insert_htmlbox(fitz.Rect(20, top, 1380, top + size * 2.6),
                            "<div>%s</div>" % _SHAPE_SAMPLE,
                            css=_shape_css(fontfile, size), archive=LOCAL_FONT_DIR)
        ink = _ink_rows(page, fitz.Rect(0, 0, 700, 160))
        if ink:
            naive = 0.0
            try:
                naive = fitz.Font(fontfile=fontfile).text_length(_SHAPE_SAMPLE, fontsize=size)
            except Exception:
                naive = 0.0
            res["ratio"] = round(max(0.5, min(1.4, (ink[2] - ink[0]) / naive)), 4) if naive else 1.0
            # the sample's tallest ink is the head-stroke area; find the baseline
            # by shaping a string with a known flat bottom (Latin digits)
            doc2 = fitz.open()
            p2 = doc2.new_page(width=400, height=200)
            p2.insert_htmlbox(fitz.Rect(20, top, 380, top + size * 2.6), "<div>0</div>",
                              css=_shape_css(fontfile, size), archive=LOCAL_FONT_DIR)
            ink2 = _ink_rows(p2, fitz.Rect(0, 0, 200, 160))
            if ink2:
                res["offset"] = round((ink2[3] - top) - 0.011 * size, 3)   # digit sits on the baseline
            doc2.close()
            res["ok"] = True
        doc.close()
    except Exception:
        pass
    with _SHAPE_LOCK:
        _SHAPE_CAL[key] = res
    return res


def shaped_width(text: str, fontfile: str, size: float) -> float:
    """Advance width of ``text`` as the shaper will draw it."""
    if not text:
        return 0.0
    m = shape_metrics(fontfile, size)
    try:
        naive = fitz.Font(fontfile=fontfile).text_length(text, fontsize=size)
    except Exception:
        naive = size * 0.55 * len(text)
    return naive * (m.get("ratio") or 1.0)


def write_shaped_text(page, x: float, baseline: float, text: str, fontfile: str,
                      size: float, color=(0, 0, 0), *, opacity: float = 1.0,
                      rotate: int = 0, archive: str | None = None) -> dict:
    """Write ``text`` with a real text shaper — the only way complex scripts
    come out right.  ``x``/``baseline`` follow the usual PyMuPDF convention."""
    if not text:
        return {"x": x, "baseline": baseline, "width": 0.0, "size": size, "shaped": False}
    m = shape_metrics(fontfile, size)
    width = shaped_width(text, fontfile, size)
    top = baseline - float(m.get("offset") or (0.9 * size + 1.0))
    h = size * 2.4
    w = max(4.0, width + max(6.0, size) * 2.0)
    rect = fitz.Rect(x - max(0.0, size * 0.12), top, x + w, top + h)
    # keep the box on the page (the box may be clamped, the text may not)
    pr = page.rect
    if rect.x1 > pr.x1:
        rect.x1 = pr.x1
    if rect.x0 < 0:
        rect.x0 = 0
    if rect.y1 > pr.y1:
        rect.y1 = pr.y1
    if rect.y0 < 0:
        rect.y0 = 0
    html = "<div>%s</div>" % (text.replace("&", "&amp;").replace("<", "&lt;")
                              .replace(">", "&gt;").replace("\n", "<br>"))
    css = _shape_css(fontfile, size, color, opacity)
    kwargs = {"archive": archive or LOCAL_FONT_DIR, "css": css, "overlay": True,
              "scale_low": 0.4}
    if rotate:
        kwargs["rotate"] = int(rotate) % 360
    try:
        page.insert_htmlbox(rect, html, **kwargs)
    except TypeError:                      # very old PyMuPDF: no "archive" keyword
        page.insert_htmlbox(rect, html, css=css, overlay=True)
    searchable = write_search_layer(page, x, baseline, text, fontfile, size, color)
    return {"x": x, "baseline": baseline, "width": width, "size": size,
            "shaped": True, "text_layer": searchable, "rect": tuple(rect)}


def shaped_rotate_for_matrix(matrix) -> int:
    """Best 0/90/180/270 approximation of an arbitrary rotation matrix."""
    try:
        ang = round(math.degrees(math.atan2(matrix.b, matrix.a)) / 90.0) * 90
        return int(ang) % 360
    except Exception:
        return 0

def prepare_text(s: str, *, family: str = "helv", bold: bool = False,
                 italic: bool = False) -> str:
    """Keep non-Latin text as-is when a font can draw it.

    The old code ran every user string through :func:`sanitize_text`, which
    turns anything above U+00FF into ``"?"`` — so typing ``नमस्ते`` produced
    ``?????``.  Now Latin-1 folding only happens when *no* font on the machine
    can render the text at all.
    """
    if not s or not needs_unicode_font(s):
        return s
    if find_system_font(family, bold, italic, s) or find_unicode_font(s):
        return s
    return sanitize_text(s)


def script_part(text: str) -> str:
    """The characters of ``text`` that *need* a script font.

    Latin letters, digits and ASCII punctuation are dropped: the HTML box we
    render through falls back to a Latin font for those, so a Devanagari font
    (which usually has no Latin glyphs) is still the right choice for a mixed
    line such as ``"कर बीजक — Tax Invoice"``.
    """
    return "".join(ch for ch in text if not (0x20 <= ord(ch) <= 0x7E))


def font_covers_script(fontfile: str, text: str) -> bool:
    """Like :func:`font_covers` but only for the non-Latin part of ``text``."""
    need = script_part(text)
    return font_covers(fontfile, need) if need else font_covers(fontfile, text)


def script_font_for(text: str, *, bold: bool = False, italic: bool = False,
                    family: str = "helv") -> str | None:
    """Font file able to draw ``text`` (bundled script fonts first).

    Coverage is only required for the script characters, so mixed
    Hindi + English strings resolve to the Devanagari font (the Latin part is
    drawn by the HTML renderer's fallback font)."""
    script = script_of_text(text)
    if script:
        for p in script_paths(script, bold):
            if os.path.exists(p) and font_covers_script(p, text):
                return p
    return find_system_font(family, bold, italic, text) or find_unicode_font(text)


def write_script_block(page, box, text, *, size: float = 12.0, color=(0, 0, 0),
                       family: str = "helv", bold: bool = False, italic: bool = False,
                       align: str = "left", opacity: float = 1.0, wrap: bool = True,
                       min_size: float = 3.5) -> dict:
    """Write a *block* of complex-script text into ``box`` (shaped, wrapped).

    ``insert_textbox`` cannot shape Indic text, so an HTML box is used with the
    bundled font; ``scale_low`` lets PyMuPDF shrink the text when the box is
    small instead of spilling over the page.
    """
    fontfile = script_font_for(text, bold=bold, italic=italic, family=family)
    if not fontfile:
        return {"ok": False, "error": "no font for this script"}
    css = _shape_css(fontfile, size, color, opacity, align=align)
    if not wrap:
        css = css.replace("white-space:nowrap", "white-space:nowrap")   # already nowrap
    else:
        css = css.replace("white-space:nowrap", "white-space:pre-wrap")
    html = "<div>%s</div>" % (text.replace("&", "&amp;").replace("<", "&lt;")
                              .replace(">", "&gt;").replace("\n", "<br>"))
    try:
        res = page.insert_htmlbox(fitz.Rect(box), html, css=css,
                                  archive=LOCAL_FONT_DIR, overlay=True, scale_low=0.2)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    spare, scale = (res if isinstance(res, (tuple, list)) and len(res) == 2 else (0, 1.0))
    return {"ok": True, "font": fontfile, "scale": float(scale or 1.0),
            "spare": float(spare or 0.0), "size": size, "fontsize": size * float(scale or 1.0)}


def write_any_text(page, point, text, *, size: float = 12.0, color=(0, 0, 0),
                   family: str = "helv", bold: bool = False, italic: bool = False,
                   fontname: str | None = None, fontfile: str | None = None,
                   rotate: int = 0, opacity: float = 1.0) -> dict:
    """One call that writes *any* script at ``point`` (baseline).

    Latin -> ``insert_text`` (fast, exact).  Hindi / Devanagari / Arabic / Thai
    -> the shaper (:func:`write_shaped_text`), because those scripts cannot be
    written character by character.
    """
    if fontfile is None and (needs_shaping(text) or needs_unicode_font(text)):
        fontfile = script_font_for(text, bold=bold, italic=italic, family=family)
    if fontfile and needs_shaping(text):
        rot = int(rotate or 0) % 360
        if rot in (0, 90, 180, 270):
            return write_shaped_text(page, point[0], point[1], text, fontfile, size,
                                     color, opacity=opacity, rotate=rot)
    if fontfile and needs_unicode_font(text) and not font_covers(fontfile, text):
        text = sanitize_text(text)
    name = fontname or style_font(family, bold, italic)
    if not fontfile and needs_unicode_font(text):
        text = sanitize_text(text)
        name = style_font(family, bold, italic)
    try:
        if fontfile:
            page.insert_text(point, text, fontname="PPE_" + os.path.basename(fontfile)[:20],
                             fontfile=fontfile, fontsize=size, color=color,
                             overlay=True, rotate=int(rotate or 0))
        else:
            page.insert_text(point, text, fontname=name, fontsize=size, color=color,
                             overlay=True, rotate=int(rotate or 0))
    except Exception:
        page.insert_text(point, sanitize_text(text), fontname=style_font(family, bold, italic),
                         fontsize=size, color=color, overlay=True)
    try:
        w = shaped_width(text, fontfile, size) if fontfile else \
            fitz.get_text_length(text, fontname=name, fontsize=size)
    except Exception:
        w = size * 0.55 * len(text)
    return {"x": point[0], "baseline": point[1], "width": w, "size": size,
            "font": fontfile or name, "shaped": bool(fontfile and needs_shaping(text))}

def grapheme_clusters(text: str) -> list:
    """Split into display units: base character + its combining marks."""
    out: list = []
    for ch in text or "":
        if out and (is_combining_mark(ch) or (len(out[-1]) > 1 and ch in _GLUE_CHARS)):
            out[-1] += ch
        elif out and out[-1] and is_combining_mark(out[-1][-1]) and ch not in " \t\n":
            out[-1] += ch
        else:
            out.append(ch)
    return out


def is_combining_mark(ch: str) -> bool:
    if not ch:
        return False
    if ch in _GLUE_CHARS:
        return True
    import unicodedata
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFE\uFFFF]")


def span_text(sp: dict) -> str:
    """Text of a span from ``get_text("rawdict")`` (no "text" key there).

    Control characters are stripped: some PDFs (and a few OCR engines) leave
    NULs behind, and those used to crash the DOCX export / break search.
    """
    if sp.get("text") is not None:
        return _CTRL.sub("", sp.get("text") or "")
    return _CTRL.sub("", "".join(ch.get("c", "") for ch in (sp.get("chars") or [])))


def write_search_layer(page, x: float, baseline: float, text: str, fontfile: str,
                       size: float, color=(0, 0, 0)) -> bool:
    """Invisible but *correctly encoded* copy of shaped text.

    The shaper draws glyphs whose Unicode round-trip is lossy for conjuncts
    (``हिन्दी`` came back as ``हȠ õदी``), so search / copy / the DOCX export get
    their own invisible text layer — the same trick a scanned PDF uses for its
    OCR layer.  Written as one run so words and spaces stay intact.
    """
    if not text or not fontfile:
        return False
    try:
        name = "PPE_" + os.path.basename(fontfile).split(".")[0][:20]
        for i, line in enumerate(str(text).split("\n")):
            if not line.strip():
                continue
            page.insert_text((x, baseline + i * size * 1.25), line, fontname=name,
                             fontfile=fontfile, fontsize=size, color=color,
                             render_mode=3, overlay=True)
        return True
    except Exception:
        return False


_GLUE_CHARS = ("\u200c", "\u200d", "\ufe0f")


def filter_overlay_spans(spans: list) -> list:
    """Drop the *visible* span of a shaped write when it is shadowed by the
    invisible search layer written on top of it.

    A shaped span carries lossy Unicode (that is a PyMuPDF/HarfBuzz limitation,
    not a bug of ours), an invisible span carries the exact text.  Whenever both
    cover the same place in a line, the invisible one wins.  Spans from the
    user's own PDFs (no invisible twin) are never touched.
    """
    try:
        real = [i for i, sp in enumerate(spans) if sp.get("alpha", 1) not in (0, None)]
        hidden = [i for i, sp in enumerate(spans) if sp.get("alpha", 1) == 0
                  and len(span_text(sp)) >= 3]
        if not hidden or not real:
            return list(spans)
        drop = set()
        for hi in hidden:
            hb = spans[hi].get("bbox") or (0, 0, 0, 0)
            hlen = len(span_text(spans[hi]))
            for vi in real:
                vb = spans[vi].get("bbox") or (0, 0, 0, 0)
                ovx = min(hb[2], vb[2]) - max(hb[0], vb[0])
                ovy = min(hb[3], vb[3]) - max(hb[1], vb[1])
                if ovx <= 0 or ovy <= 0:                 # must overlap in BOTH axes
                    continue
                frac = ovx / max(1e-6, min(hb[2] - hb[0], vb[2] - vb[0]))
                vfrac = ovy / max(1e-6, min(hb[3] - hb[1], vb[3] - vb[1]))
                if frac > 0.4 and vfrac > 0.5 and \
                        len(span_text(spans[vi])) <= hlen * 2.2:
                    drop.add(vi)
        return [sp for i, sp in enumerate(spans) if i not in drop]
    except Exception:
        return list(spans)

