#!/usr/bin/env python3
"""
PDF Power Editor — Flask web app
================================
* Edit ANY PDF (digital + scanned/image) in the original layout.
* FIND (case-insensitive, with context) and REPLACE (one page / whole doc),
  format-aware span re-flow.
* OCR engine (Tesseract) with style detection: per-word colour, bold and
  background detection → OCR replacements blend in with the scan.
* Handles 200-300+ page documents (lazy rendering, native MuPDF search).
* Auth: signup / login / logout (SQLite3) — new users must be APPROVED
  by the admin first.
* Admin panel: approve/block/delete users, set per-user PDF quota
  (how many PDFs a user may upload & edit), reset usage, see stats.

Run:  python3 app.py   →  http://localhost:8000
Default admin: kgopalsahani8@gmail.com  (change the password after first login!)
"""

import io
import os
import re
import sqlite3
import shutil
import threading
import uuid
import traceback
from functools import wraps
from datetime import datetime, timezone

from flask import (Flask, request, jsonify, render_template, send_file,
                   abort, redirect, session, url_for, g)
from PIL import Image
from werkzeug.security import generate_password_hash, check_password_hash

try:
    import pymupdf as fitz          # PyMuPDF >= 1.24
except ImportError:
    import fitz

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "user_files")
DB_PATH = os.path.join(APP_DIR, "pdf_editor.db")
KEY_FILE = os.path.join(APP_DIR, ".secret_key")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_UPLOAD_MB = 500
OCR_DPI = 200
MAX_SEARCH_RESULTS = 500
DEFAULT_USER_QUOTA = 5            # PDFs a new user may edit (admin changes it)
ADMIN_EMAIL = "kgopalsahani8@gmail.com"
ADMIN_PASSWORD = "Raam@7565"      # seeded on first run only — see README

# ------------------------------ OCR setup ---------------------------------- #
# ------------------------------ OCR setup ---------------------------------- #
TESS_LOCAL = os.path.expanduser("~/tess-local/usr")
TESS_BIN = os.path.join(TESS_LOCAL, "bin", "tesseract")

# Extra locations to look for Tesseract (Windows path from the user request,
# plus a couple of common fallbacks).
TESS_EXTRA_DIRS = [
    r"G:\tesseract",
    r"G:\tesseract\bin",
    r"C:\Program Files\Tesseract-OCR",
    r"C:\Program Files (x86)\Tesseract-OCR",
]

OCR_OK = False
try:
    import pytesseract
    if os.path.exists(TESS_BIN):
        pytesseract.pytesseract.tesseract_cmd = TESS_BIN
        os.environ.setdefault("TESSDATA_PREFIX",
                              os.path.join(TESS_LOCAL, "share", "tesseract-ocr", "5", "tessdata"))
        tess_lib = os.path.join(TESS_LOCAL, "lib", "x86_64-linux-gnu")
        os.environ["LD_LIBRARY_PATH"] = tess_lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    else:
        # Try the extra directories (e.g. G:\tesseract on Windows).
        for d in TESS_EXTRA_DIRS:
            exe = os.path.join(d, "tesseract.exe")
            if not os.path.exists(exe):
                exe = os.path.join(d, "tesseract")   # non-Windows fallback
            if os.path.exists(exe):
                pytesseract.pytesseract.tesseract_cmd = exe
                # Point TESSDATA_PREFIX at a tessdata folder inside/next to it.
                for td in (os.path.join(d, "tessdata"),
                           os.path.join(d, "share", "tessdata"),
                           os.path.join(d, "share", "tesseract-ocr", "5", "tessdata")):
                    if os.path.isdir(td):
                        os.environ.setdefault("TESSDATA_PREFIX", td)
                        break
                break
    OCR_OK = (shutil.which(pytesseract.pytesseract.tesseract_cmd) is not None
              or os.path.exists(pytesseract.pytesseract.tesseract_cmd))
except Exception:
    OCR_OK = False

# --------------------------------------------------------------------------- #
# Flask + session key
# --------------------------------------------------------------------------- #
app = Flask(__name__)
if os.path.exists(KEY_FILE):
    app.secret_key = open(KEY_FILE).read().strip()
else:
    app.secret_key = os.urandom(24).hex()
    with open(KEY_FILE, "w") as fh:
        fh.write(app.secret_key)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

DOCS = {}                    # doc_id -> in-memory record
DOCS_LOCK = threading.Lock()

# --------------------------------------------------------------------------- #
# SQLite3 database
# --------------------------------------------------------------------------- #
def db():
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE NOT NULL,
        name TEXT DEFAULT '',
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user',          -- 'admin' | 'user'
        status TEXT NOT NULL DEFAULT 'pending',     -- 'pending'|'active'|'blocked'|'rejected'
        pdf_quota INTEGER NOT NULL DEFAULT 5,       -- -1 = unlimited
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS documents(
        doc_id TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL,
        filename TEXT NOT NULL,
        path TEXT NOT NULL,
        pages INTEGER NOT NULL,
        size INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id)
    );
    """)
    if not con.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone():
        con.execute(
            "INSERT INTO users(email,name,password_hash,role,status,pdf_quota,created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (ADMIN_EMAIL, "Administrator", generate_password_hash(ADMIN_PASSWORD),
             "admin", "active", -1, now_iso()))
        con.commit()
    con.close()


def get_user(uid):
    con = db()
    row = con.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    con.close()
    return row


def find_user(email):
    con = db()
    row = con.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    con.close()
    return row

init_db()

# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #
def current_user():
    uid = session.get("uid")
    if not uid:
        return None
    u = get_user(uid)
    if not u:
        session.clear()
    return u


def wants_json():
    return request.path.startswith("/api/")


def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        u = current_user()
        if not u:
            if wants_json():
                return jsonify(error="Login required"), 401
            return redirect(url_for("login_page"))
        if u["role"] != "admin" and u["status"] != "active":
            if wants_json():
                return jsonify(error="Your account is not approved yet."), 403
            return redirect(url_for("pending_page"))
        g.user = u
        return fn(*a, **kw)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        u = current_user()
        if not u or u["role"] != "admin":
            if wants_json():
                return jsonify(error="Admin access required"), 403
            return redirect(url_for("login_page"))
        g.user = u
        return fn(*a, **kw)
    return wrapper

# --------------------------------------------------------------------------- #
# PDF helpers (format-aware editing)
# --------------------------------------------------------------------------- #
def int_to_rgb(c):
    if isinstance(c, (tuple, list)):
        return tuple(float(x) for x in c[:3])
    c = int(c or 0)
    return ((c >> 16 & 255) / 255.0, (c >> 8 & 255) / 255.0, (c & 255) / 255.0)


_LATIN1_FIX = {
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "`": "'",
    "—": "-", "–": "-", "−": "-", "‐": "-", "‑": "-",
    "…": "...", "•": "*", "·": ".", "°": " deg", "×": "x", "÷": "/",
    "₹": "Rs", "€": "EUR", "£": "GBP", "¥": "Y", "©": "(c)", "®": "(R)", "™": "(TM)",
}

def sanitize_text(s):
    """Make user text safe for the 14 built-in (Latin-1) PDF fonts."""
    if not s:
        return s
    return "".join(_LATIN1_FIX.get(ch, ch if ord(ch) < 256 else "?") for ch in s)


def map_font(fontname, flags=0):
    f = (fontname or "").lower()
    mono = bool(flags & 8) or "courier" in f or "mono" in f
    serif = bool(flags & 4) or any(k in f for k in ("times", "serif", "roman", "georgia", "book", "palatino"))
    bold = bool(flags & 16) or any(k in f for k in ("bold", "black", "heavy", "semibold", "demi"))
    italic = bool(flags & 2) or "italic" in f or "oblique" in f
    if mono:
        return "cobi" if (bold and italic) else "cobo" if bold else "coit" if italic else "cour"
    if serif:
        return "tibi" if (bold and italic) else "tibo" if bold else "tiit" if italic else "tiro"
    return "hebi" if (bold and italic) else "hebo" if bold else "heit" if italic else "helv"


OCR_FONT_CHOICES = {"auto": "helv", "helv": "helv", "tiro": "tiro", "cour": "cour"}

_FONTS = {"helv": ("helv", "hebo", "heit", "hebi"),
          "tiro": ("tiro", "tibo", "tiit", "tibi"),
          "cour": ("cour", "cobo", "coit", "cobi")}
_FONT_ROOT = {"hebo": "helv", "heit": "helv", "hebi": "helv",
              "tibo": "tiro", "tiit": "tiro", "tibi": "tiro",
              "cobo": "cour", "coit": "cour", "cobi": "cour"}


def font_root(name):
    return _FONT_ROOT.get(name, name if name in _FONTS else "helv")


def style_font(family, bold=False, italic=False):
    """Pick a base-14 font name from family + bold/italic switches."""
    base, b, i, bi = _FONTS.get(family, _FONTS["helv"])
    return bi if (bold and italic) else b if bold else i if italic else base


def ocr_font(base, bold):
    return {"helv": "hebo", "tiro": "tibo", "cour": "cobo"}.get(base, base) if bold else base


def parse_color(s, default=None):
    """'#rrggbb' -> (r,g,b) floats; anything else -> default."""
    try:
        s = str(s).lstrip("#")
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        return default


def parse_page_spec(spec, page_count):
    """'6-23, 45, 3' (1-based, user friendly) -> ([0-based pages], invalid tokens).
    Also accepts a JSON list of 1-based numbers."""
    nums, invalid = set(), []
    if isinstance(spec, (list, tuple)):
        for v in spec:
            try:
                nums.add(int(v))
            except (TypeError, ValueError):
                invalid.append(str(v))
    else:
        for tok in re.split(r"[,\s]+", str(spec).strip()):
            if not tok:
                continue
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
            if m:
                a, b = sorted((int(m.group(1)), int(m.group(2))))
                nums.update(range(a, b + 1))
            elif tok.isdigit():
                nums.add(int(tok))
            else:
                invalid.append(tok)
    pages = sorted(set(p - 1 for p in nums if 1 <= p <= page_count))
    bad = invalid + [str(p) for p in sorted(nums) if not (1 <= p <= page_count)]
    return pages, bad


def draw_under(page, x0, x1, y_base, fontsize, color):
    """Vector underline for a single inserted line (baseline origin)."""
    page.draw_line((x0, y_base + fontsize * 0.14), (x1, y_base + fontsize * 0.14),
                   color=color, width=max(0.5, fontsize * 0.05), overlay=True)


def underline_spans_in_box(page, box, color):
    """Underline every text line found inside box (used after box/region inserts)."""
    try:
        d = page.get_text("dict", clip=fitz.Rect(box) + (-1, -1, 1, 1))
    except Exception:
        return 0
    drawn = 0
    for block in d.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s["text"].strip()]
            if not spans:
                continue
            lb = fitz.Rect(line["bbox"])
            fs = max(s["size"] for s in spans)
            y = lb.y1 - fs * 0.06
            page.draw_line((lb.x0, y), (lb.x1, y), color=color,
                           width=max(0.5, fs * 0.05), overlay=True)
            drawn += 1
    return drawn


def style_for_rect(page_dict, rect):
    best, best_area = None, 0.0
    r = fitz.Rect(rect)
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                inter = r & fitz.Rect(span["bbox"])
                if inter.is_empty:
                    continue
                area = inter.get_area()
                if area > best_area and span["text"].strip():
                    best_area, best = area, span
    if best:
        return {"size": best["size"], "font": best["font"], "color": best["color"],
                "flags": best["flags"], "origin_y": best["origin"][1]}
    h = r.height or 8
    return {"size": max(4.0, h / 1.15), "font": "helv", "color": 0, "flags": 0, "origin_y": None}


def apply_redactions_safe(page):
    try:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE,
                              graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    except (AttributeError, TypeError):
        try:
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
        except TypeError:
            page.apply_redactions()


def insert_replacement(page, rect, text, style):
    r = fitz.Rect(rect)
    fs = float(style.get("size") or max(4.0, (r.height or 8) / 1.15))
    fontname = style.get("_force_fontname") or map_font(style.get("font"), style.get("flags", 0))
    rgb = style.get("_force_rgb") or int_to_rgb(style.get("color", 0))
    baseline = style.get("origin_y") or (r.y1 - 0.21 * fs)
    try:
        tw = fitz.get_text_length(text, fontname=fontname, fontsize=fs)
    except Exception:
        tw = fs * 0.55 * len(text)
    cap = page.rect.width - r.x0 - 6
    if tw > cap > 0:
        fs = max(3.5, fs * cap / tw)
    page.insert_text((r.x0, baseline), text, fontname=fontname, fontsize=fs,
                     color=rgb, overlay=True)
    return {"x1": r.x0 + tw, "fontsize": fs, "baseline": baseline, "tw": tw}


def replace_in_text_layer(page, needle, repl):
    """Format-aware replace: full-span re-flow so longer replacements never
    overlap neighbours; falls back to surgical redact+insert."""
    rects = page.search_for(needle, quads=False)
    if not rects:
        return 0
    raw = page.get_text("rawdict")

    def find_span(r):
        for bi, block in enumerate(raw.get("blocks", [])):
            if block.get("type", 0) != 0:
                continue
            for li, line in enumerate(block.get("lines", [])):
                for si, span in enumerate(line.get("spans", [])):
                    sr = fitz.Rect(span["bbox"])
                    if r.x0 >= sr.x0 - 1 and r.x1 <= sr.x1 + 1 and not (r & sr).is_empty \
                            and span.get("chars"):
                        return (bi, li, si), span, sr
        return None, None, None

    span_jobs, fallback = {}, []
    for rect in rects:
        r = fitz.Rect(rect)
        key, span, sr = find_span(r)
        if span is None:
            fallback.append(r)
            continue
        job = span_jobs.setdefault(key, {"span": span, "bbox": sr, "ranges": []})
        i1 = i2 = None
        for ci, ch in enumerate(span["chars"]):
            cb = fitz.Rect(ch["bbox"])
            if i1 is None and cb.x1 > r.x0 + 1e-3:
                i1 = ci
            if cb.x0 < r.x1 - 1e-3:
                i2 = ci
        if i1 is None or i2 is None or i2 < i1:
            fallback.append(r)
            continue
        job["ranges"].append((i1, i2))

    redact_rects, span_inserts = [], []
    for job in span_jobs.values():
        span, ranges = job["span"], job["ranges"]
        ranges.sort()
        merged = []
        for (a, b) in ranges:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        chars = [ch["c"] for ch in span["chars"]]
        for (a, b) in reversed(merged):
            chars[a:b + 1] = [repl]
        style = {"size": span["size"], "font": span["font"], "color": span["color"],
                 "flags": span["flags"], "origin_y": span["origin"][1]}
        redact_rects.append(fitz.Rect(job["bbox"]) + (-0.5, -0.5, 0.5, 0.5))
        span_inserts.append({"x0": span["origin"][0], "style": style, "text": "".join(chars)})

    pdict = page.get_text("dict") if fallback else None
    for r in fallback:
        redact_rects.append(r + (-0.5, -0.5, 0.5, 0.5))
    for r in redact_rects:
        page.add_redact_annot(r, cross_out=False)
    apply_redactions_safe(page)
    for ins in span_inserts:
        st = ins["style"]
        fs = float(st["size"])
        fontname = map_font(st["font"], st["flags"])
        try:
            tw = fitz.get_text_length(ins["text"], fontname=fontname, fontsize=fs)
        except Exception:
            tw = fs * 0.55 * len(ins["text"])
        cap = page.rect.width - ins["x0"] - 6
        if tw > cap > 0:
            fs = max(3.5, fs * cap / tw)
        page.insert_text((ins["x0"], st["origin_y"]), ins["text"], fontname=fontname,
                         fontsize=fs, color=int_to_rgb(st["color"]), overlay=True)
    for r in fallback:
        insert_replacement(page, r, repl, style_for_rect(pdict, r))
    return len(rects)

# --------------------------------------------------------------------------- #
# OCR with style detection
# --------------------------------------------------------------------------- #
def image_regions(page):
    """Significant embedded-image areas on the page (merged), in PDF coords."""
    try:
        infos = page.get_image_info()
    except Exception:
        return []
    parea = page.rect.get_area() or 1
    boxes = []
    for inf in infos:
        r = fitz.Rect(inf.get("bbox", (0, 0, 0, 0)))
        if r.is_empty or r.is_infinite:
            continue
        if r.get_area() < 45 * 45:                 # skip icons/bullets
            continue
        if r.get_area() / parea < 0.004:           # must be meaningful (>0.4% of page)
            continue
        boxes.append(r)
    merged = []
    for r in boxes:
        for m in merged:
            if not (m & r).is_empty:               # merge overlapping regions
                m |= r
                break
        else:
            merged.append(r)
    return merged


def page_needs_ocr(page):
    """True when the page has no text layer, or embeds images worth OCR-ing."""
    if not page.get_text().strip():
        return True
    return bool(image_regions(page))


def analyze_word_patch(img, box):
    """Pixel analysis of one OCR word: text colour, background colour,
    bold estimate (ink density). Works on raw bytes (no deprecated APIs)."""
    try:
        w = max(1, int(box[2] - box[0]))
        h = max(1, int(box[3] - box[1]))
        crop = img.crop((int(box[0]), int(box[1]), int(box[0]) + w, int(box[1]) + h))
        if crop.width < 2 or crop.height < 2:
            return None
        raw = crop.tobytes()                       # RGBRGB…
        rs, gs, bs = raw[0::3], raw[1::3], raw[2::3]
        n = len(rs)
        lum = [(r * 299 + g * 587 + b * 114) // 1000
               for r, g, b in zip(rs, gs, bs)]
        mean = sum(lum) / n
        thr = max(40, min(200, mean * 0.72))
        dsr = dsg = dsb = nd = lsr = lsg = lsb = nl = 0
        for r, g, b, l in zip(rs, gs, bs, lum):
            if l < thr:
                dsr += r; dsg += g; dsb += b; nd += 1
            else:
                lsr += r; lsg += g; lsb += b; nl += 1
        if not nd or not nl:
            return None
        density = nd / n
        return {"color": (dsr // nd, dsg // nd, dsb // nd),
                "bg": (lsr // nl, lsg // nl, lsb // nl),
                "bold": density > 0.30, "density": round(density, 3)}
    except Exception:
        return None


def ocr_pix(page, clip=None):
    """OCR a page (clip=None) or a clipped region (e.g. an embedded image).
    Coordinates are mapped back to PDF space; words carry detected style."""
    zoom = OCR_DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)
    ox = oy = 0.0
    if clip is not None:
        clip = fitz.Rect(clip)
        pix = page.get_pixmap(matrix=mat, clip=clip)
        ox, oy = clip.x0, clip.y0
    else:
        pix = page.get_pixmap(matrix=mat)
    if pix.width < 4 or pix.height < 4:
        return []
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words = []
    for i, txt in enumerate(data["text"]):
        txt = (txt or "").strip()
        if not txt:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        style = analyze_word_patch(img, (x, y, x + w, y + h)) or {}
        word = {"bbox": [ox + x / zoom, oy + y / zoom,
                         ox + (x + w) / zoom, oy + (y + h) / zoom],
                "text": txt, "conf": conf}
        if style.get("color"):
            word["color"] = [round(c / 255, 3) for c in style["color"]]
            word["bg"] = [round(c / 255, 3) for c in style["bg"]]
            word["bold"] = bool(style["bold"])
        words.append(word)
    return words


def ocr_page(rec, pno):
    """Deep OCR: full-page OCR for pure scans; for mixed pages (text layer +
    embedded images) OCR every image region so photo/scan text is editable."""
    page = rec["doc"][pno]
    if not page.get_text().strip():
        return ocr_pix(page)
    words = []
    for region in image_regions(page):
        words.extend(ocr_pix(page, region))
    return words


def ocr_worker(rec, pages):
    st = rec["ocr_status"]
    st.update(running=True, done=0, total=len(pages), error=None)
    try:
        for pno in pages:
            with rec["lock"]:
                if pno not in rec["ocr"]:
                    rec["ocr"][pno] = ocr_page(rec, pno)
            st["done"] += 1
    except Exception:
        st["error"] = traceback.format_exc(limit=3)
    finally:
        st["running"] = False


def find_in_ocr_words(words, phrase):
    """[(start, end, trailing)] — trailing keeps the remainder of a partially
    matched word ('Falcon-2024' matched by 'Falcon' → trailing '-2024')."""
    target = "".join(phrase.lower().split())
    if not target:
        return []
    hits, n = [], len(words)
    for i in range(n):
        buf = ""
        for j in range(i, min(i + 30, n)):
            wj = "".join(words[j]["text"].lower().split())
            buf_prev = buf
            buf += wj
            if len(buf) >= len(target):
                if buf[:len(target)] == target:
                    consumed_in_j = len(target) - len(buf_prev)
                    trailing = wj[consumed_in_j:] if consumed_in_j < len(wj) else ""
                    hits.append((i, j, trailing))
                break
    return hits


def union_rect_of(words, i, j):
    r = fitz.Rect(words[i]["bbox"])
    for k in range(i + 1, j + 1):
        r |= fitz.Rect(words[k]["bbox"])
    return r


def sample_bg_color(page, rect):
    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if img.width * img.height > 180 * 130:
            img.thumbnail((180, 130))
        raw = img.tobytes()
        buckets = {}
        for r_, g_, b in zip(raw[0::3], raw[1::3], raw[2::3]):
            key = (r_ >> 5, g_ >> 5, b >> 5)
            sr, sg, sb, n = buckets.get(key, (0, 0, 0, 0))
            buckets[key] = (sr + r_, sg + g_, sb + b, n + 1)
        key = max(buckets, key=lambda k: buckets[k][3])
        sr, sg, sb, n = buckets[key]
        return (sr / n / 255.0, sg / n / 255.0, sb / n / 255.0)
    except Exception:
        return (1, 1, 1)


def ocr_em_size(text, h):
    """Estimate the font's em-size and baseline from a tight OCR glyph box,
    using whether the word has ascenders/caps/descenders:
      asc+desc box ≈ .95em · asc-only ≈ .74em · x-height-only ≈ .54em"""
    has_asc = any(c.isupper() or c.isdigit() or c in "bdfhklt" for c in text)
    has_des = any(c in "gjpqy" for c in text.lower())
    if has_asc and has_des:
        em = h / 0.95; drop = 0.22 * em
    elif has_asc:
        em = h / 0.74; drop = 0.03 * em
    elif has_des:
        em = h / 0.74; drop = 0.25 * em
    else:
        em = h / 0.54; drop = 0.03 * em
    return max(4.0, em), drop


def ocr_hit_style(words, i, j, font_choice="auto"):
    """Aggregate detected style of words i..j: colour, bold, font family, size."""
    colored = [w for w in words[i:j + 1] if w.get("color")]
    c = colored[0]["color"] if colored else [0, 0, 0]
    bold = any(w.get("bold") for w in words[i:j + 1])
    base = OCR_FONT_CHOICES.get(font_choice, "helv")
    return {"color": tuple(c), "fontname": ocr_font(base, bold), "bold": bold}


def group_ocr_lines(words):
    """Group OCR words into visual lines (index lists, left-to-right)."""
    lines = []
    for i, w in enumerate(words):
        if not w["text"]:
            continue
        cy = (w["bbox"][1] + w["bbox"][3]) / 2
        h = w["bbox"][3] - w["bbox"][1]
        for L in lines:
            if abs(L["cy"] - cy) < max(3.0, h * 0.5):
                L["idx"].append(i)
                break
        else:
            lines.append({"cy": cy, "idx": [i]})
    lines.sort(key=lambda L: L["cy"])
    for L in lines:
        L["idx"].sort(key=lambda k: words[k]["bbox"][0])
    return lines


def _ocr_insert(page, words, i, j, font_choice, text, u, fit_width=None,
                size_scale=1.0, ovr=None):
    """Cover area u and write text at the detected style inside it.
    `ovr` may override size/bold/italic/color/font; otherwise the auto-detected
    scan style is kept. Shrinks to fit_width (line footprint) before allowing
    overflow to the page edge. Returns (text_width, fontsize, baseline)."""
    ovr = ovr or {}
    st = ocr_hit_style(words, i, j, font_choice)
    page.draw_rect(u, color=None, fill=sample_bg_color(page, u), overlay=True, width=0)
    if not text.strip():
        return 0.0, 0.0, 0.0
    fam = ovr.get("font") or font_root(st["fontname"])
    bold = ovr["bold"] if "bold" in ovr else st["bold"]
    italic = ovr.get("italic", False)
    st["fontname"] = style_font(fam, bold, italic)
    st["color"] = ovr.get("rgb", st["color"])
    fs0, drop = ocr_em_size(text, max(4.0, u.height))
    fs0 *= min(3.0, max(0.3, float(size_scale or 1.0)))
    if ovr.get("size"):
        fs0 = float(ovr["size"])
    fs = fs0
    baseline = u.y1 - drop
    def width_at(f):
        try:
            return fitz.get_text_length(text, fontname=st["fontname"], fontsize=f)
        except Exception:
            return f * 0.55 * len(text)
    tw = width_at(fs)
    if fit_width and tw > fit_width:                # shrink to the line footprint
        fs = max(fs0 * 0.45, fs0 * fit_width / tw)
        tw = width_at(fs)
    cap = page.rect.width - u.x0 - 6
    if tw > cap > 0:                                # absolute page-edge cap
        fs = max(3.5, fs * cap / tw)
        tw = width_at(fs)
    page.insert_text((u.x0 + 1, baseline), text, fontname=st["fontname"],
                     fontsize=fs, color=st["color"], overlay=True)
    if ovr.get("underline"):
        draw_under(page, u.x0 + 1, u.x0 + 1 + tw, baseline, fs, st["color"])
    return tw, fs, baseline


def replace_in_ocr_layer(rec, page, pno, needle, repl, font_choice="auto", size_scale=1.0):
    """OCR/image-text replace with LINE re-flow: the whole line is recomposed
    and rewritten at the same spot — longer replacements never overlap the
    following words."""
    words = rec["ocr"].get(pno)
    if not words:
        return 0
    hits = find_in_ocr_words(words, needle)
    if not hits:
        return 0

    lines = group_ocr_lines(words)
    w2l = {}
    for li, L in enumerate(lines):
        for k in L["idx"]:
            w2l[k] = li

    line_edits, fallback = {}, []
    for (i, j, trailing) in hits:
        li = w2l.get(i)
        if li is None or w2l.get(j) != li:      # hit spans lines → surgical mode
            fallback.append((i, j, trailing))
            continue
        idxs = lines[li]["idx"]
        line_edits.setdefault(li, []).append(
            (idxs.index(i), idxs.index(j), repl + (trailing or "")))

    done = 0
    for li, edits in sorted(line_edits.items()):
        idxs = lines[li]["idx"]
        edits.sort()
        merged = []
        for (a, b, t) in edits:
            if merged and a <= merged[-1][1]:
                pa, pb, pt = merged[-1]
                merged[-1] = (pa, max(pb, b), pt)
            else:
                merged.append((a, b, t))
        u = fitz.Rect(words[idxs[0]]["bbox"])
        for k in idxs[1:]:
            u |= fitz.Rect(words[k]["bbox"])
        cover = u + (-1.5, -1.5, 1.5, 2)
        new_texts = [words[k]["text"] for k in idxs]
        for (a, b, t) in reversed(merged):
            new_texts[a:b + 1] = [t]
        new_line = sanitize_text(" ".join(t for t in new_texts if t).strip())
        tw, _fs, _bl = _ocr_insert(page, words, idxs[0], idxs[-1], font_choice,
                         new_line, cover, fit_width=u.width, size_scale=size_scale)
        words[idxs[0]]["text"] = new_line
        words[idxs[0]]["bbox"] = [u.x0, u.y0, u.x0 + max(tw, 2), u.y1]
        for k in idxs[1:]:
            words[k]["text"] = ""
        done += len(edits)

    for (i, j, trailing) in fallback:
        final_text = repl + (trailing or "")
        u = union_rect_of(words, i, j) + (-1, -1, 1, 1.5)
        tw, _fs, _bl = _ocr_insert(page, words, i, j, font_choice, final_text, u,
                                   size_scale=size_scale)
        words[i]["text"] = final_text
        words[i]["bbox"] = [u.x0, u.y0, u.x0 + max(tw, 2), u.y1]
        for k in range(i + 1, j + 1):
            words[k]["text"] = ""
        done += 1
    return done

# --------------------------------------------------------------------------- #
# Document registry (per-user)
# --------------------------------------------------------------------------- #
def register_doc(did, path, filename, owner_id, pages, size):
    doc = fitz.open(path)
    rec = {"id": did, "doc": doc, "path": path, "name": filename, "size": size,
           "owner": owner_id, "lock": threading.RLock(), "ocr": {},
           "ocr_status": {"running": False, "done": 0, "total": 0, "error": None}}
    with DOCS_LOCK:
        DOCS[did] = rec
    return rec


def get_rec(did, user):
    rec = DOCS.get(did)
    if rec is None:                                  # lazy re-open after restart
        con = db()
        row = con.execute("SELECT * FROM documents WHERE doc_id=?", (did,)).fetchone()
        con.close()
        if not row or not os.path.exists(row["path"]):
            abort(404, description="Document not found (upload it again)")
        rec = register_doc(did, row["path"], row["filename"], row["user_id"],
                           row["pages"], row["size"])
    if user["role"] != "admin" and rec["owner"] != user["id"]:
        abort(403, description="This document belongs to another user")
    return rec


def usage_of(user_id):
    con = db()
    n = con.execute("SELECT COUNT(*) c FROM documents WHERE user_id=?", (user_id,)).fetchone()["c"]
    con.close()
    return n

# --------------------------------------------------------------------------- #
# Auth pages
# --------------------------------------------------------------------------- #
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@app.route("/login", methods=["GET"])
def login_page():
    u = current_user()
    if u:
        return redirect(url_for("admin_page" if u["role"] == "admin" else "index"))
    return render_template("login.html", error=None)


@app.route("/login", methods=["POST"])
def login_post():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    u = find_user(email)
    if not u or not check_password_hash(u["password_hash"], password):
        return render_template("login.html", error="Invalid email or password"), 401
    session.clear()
    session["uid"] = u["id"]
    if u["role"] == "admin":
        return redirect(url_for("admin_page"))
    if u["status"] != "active":
        return redirect(url_for("pending_page"))
    return redirect(url_for("index"))


@app.route("/signup", methods=["GET"])
def signup_page():
    return render_template("signup.html", error=None)


@app.route("/signup", methods=["POST"])
def signup_post():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    if not EMAIL_RE.match(email):
        return render_template("signup.html", error="Please enter a valid email address"), 400
    if len(password) < 6:
        return render_template("signup.html", error="Password must be at least 6 characters"), 400
    if find_user(email):
        return render_template("signup.html", error="This email is already registered"), 409
    con = db()
    con.execute("INSERT INTO users(email,name,password_hash,role,status,pdf_quota,created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (email, name, generate_password_hash(password), "user", "pending",
                 DEFAULT_USER_QUOTA, now_iso()))
    con.commit(); con.close()
    return render_template("login.html",
                           error="Account created ✅  An admin must approve it before you can log in.")


@app.route("/pending")
def pending_page():
    u = current_user()
    if not u:
        return redirect(url_for("login_page"))
    if u["role"] == "admin" or u["status"] == "active":
        return redirect(url_for("index"))
    return render_template("pending.html", status=u["status"], email=u["email"])


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


@app.route("/api/me")
def api_me():
    u = current_user()
    if not u:
        return jsonify(error="Login required"), 401
    used = usage_of(u["id"])
    quota = u["pdf_quota"]
    return jsonify(id=u["id"], email=u["email"], name=u["name"], role=u["role"],
                   status=u["status"], quota=quota, used=used,
                   remaining=("∞" if quota < 0 else max(0, quota - used)), ocr=OCR_OK)

# --------------------------------------------------------------------------- #
# Admin panel
# --------------------------------------------------------------------------- #
@app.route("/admin")
@admin_required
def admin_page():
    return render_template("admin.html", admin_email=g.user["email"])


@app.route("/api/admin/users")
@admin_required
def admin_users():
    con = db()
    rows = con.execute("""
        SELECT u.*, COUNT(d.doc_id) AS used
        FROM users u LEFT JOIN documents d ON d.user_id = u.id
        GROUP BY u.id ORDER BY u.id""").fetchall()
    docs = con.execute("SELECT doc_id,user_id,filename,pages,size,created_at"
                       " FROM documents ORDER BY created_at DESC LIMIT 200").fetchall()
    con.close()
    return jsonify(users=[dict(r) for r in rows], documents=[dict(r) for r in docs],
                   stats={"users": len(rows),
                          "pending": sum(1 for r in rows if r["status"] == "pending"),
                          "documents": len(docs)})


@app.route("/api/admin/user/<int:uid>/status", methods=["POST"])
@admin_required
def admin_set_status(uid):
    status = (request.get_json(force=True, silent=True) or {}).get("status", "")
    if status not in ("active", "blocked", "rejected", "pending"):
        return jsonify(error="Invalid status"), 400
    if uid == g.user["id"] and status != "active":
        return jsonify(error="You cannot block yourself"), 400
    con = db(); con.execute("UPDATE users SET status=? WHERE id=?", (status, uid)); con.commit(); con.close()
    return jsonify(ok=True, status=status)


@app.route("/api/admin/user/<int:uid>/quota", methods=["POST"])
@admin_required
def admin_set_quota(uid):
    quota = int((request.get_json(force=True, silent=True) or {}).get("quota", DEFAULT_USER_QUOTA))
    con = db(); con.execute("UPDATE users SET pdf_quota=? WHERE id=?", (quota, uid)); con.commit(); con.close()
    return jsonify(ok=True, quota=quota)


@app.route("/api/admin/user/<int:uid>/reset", methods=["POST"])
@admin_required
def admin_reset_usage(uid):
    con = db()
    ids = [r["doc_id"] for r in con.execute("SELECT doc_id FROM documents WHERE user_id=?", (uid,))]
    for did in ids:
        rec = DOCS.pop(did, None)
        if rec:
            try: rec["doc"].close()
            except Exception: pass
        row = con.execute("SELECT path FROM documents WHERE doc_id=?", (did,)).fetchone()
        if row and os.path.exists(row["path"]):
            os.remove(row["path"])
        con.execute("DELETE FROM documents WHERE doc_id=?", (did,))
    con.commit(); con.close()
    return jsonify(ok=True, removed=len(ids))


@app.route("/api/admin/user/<int:uid>", methods=["DELETE"])
@admin_required
def admin_delete_user(uid):
    if uid == g.user["id"]:
        return jsonify(error="You cannot delete yourself"), 400
    con = db()
    ids = [r["doc_id"] for r in con.execute("SELECT doc_id FROM documents WHERE user_id=?", (uid,))]
    for did in ids:
        rec = DOCS.pop(did, None)
        if rec:
            try: rec["doc"].close()
            except Exception: pass
        row = con.execute("SELECT path FROM documents WHERE doc_id=?", (did,)).fetchone()
        if row and os.path.exists(row["path"]):
            os.remove(row["path"])
    con.execute("DELETE FROM documents WHERE user_id=?", (uid,))
    con.execute("DELETE FROM users WHERE id=?", (uid,))
    con.commit(); con.close()
    return jsonify(ok=True)

# --------------------------------------------------------------------------- #
# Editor pages / API
# --------------------------------------------------------------------------- #
@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify(ok=True, ocr=OCR_OK, max_upload_mb=MAX_UPLOAD_MB)


@app.route("/api/upload", methods=["POST"])
@login_required
def upload():
    user = g.user
    used = usage_of(user["id"])
    if user["role"] != "admin" and user["pdf_quota"] >= 0 and used >= user["pdf_quota"]:
        return jsonify(error=f"PDF quota reached ({used}/{user['pdf_quota']}). "
                             "Ask the admin to raise your limit or reset your usage."), 403
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="No file uploaded"), 400
    if not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Only PDF files are supported"), 400
    did = uuid.uuid4().hex[:12]
    path = os.path.join(UPLOAD_DIR, f"{did}_{f.filename.replace('/', '_')}")
    f.save(path)
    try:
        doc = fitz.open(path)
        pages = doc.page_count
        doc.close()
    except Exception as e:
        os.remove(path)
        return jsonify(error=f"Could not open PDF: {e}"), 400

    rec = register_doc(did, path, f.filename, user["id"], pages, os.path.getsize(path))
    if rec["doc"].needs_pass:
        rec["doc"].close(); os.remove(path); DOCS.pop(did, None)
        return jsonify(error="PDF is password-protected (decrypt it first)"), 400

    con = db()
    con.execute("INSERT INTO documents(doc_id,user_id,filename,path,pages,size,created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (did, user["id"], f.filename, path, pages, rec["size"],
                 now_iso()))
    con.commit(); con.close()

    scanned = 0
    with rec["lock"]:
        for p in rec["doc"]:
            if not p.get_text().strip():
                scanned += 1
    return jsonify(id=did, name=f.filename, pages=pages, size=rec["size"],
                   scanned_pages=scanned, ocr=OCR_OK,
                   used=used + 1, quota=user["pdf_quota"])


@app.route("/api/<did>/page/<int:pno>/render")
@login_required
def render_page(did, pno):
    rec = get_rec(did, g.user)
    zoom = min(max(float(request.args.get("zoom", 1.6)), 0.2), 4.0)
    with rec["lock"]:
        if not (0 <= pno < rec["doc"].page_count):
            abort(404)
        pix = rec["doc"][pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        data = pix.tobytes("png")
    resp = send_file(io.BytesIO(data), mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/<did>/page/<int:pno>/words")
@login_required
def page_words(did, pno):
    rec = get_rec(did, g.user)
    with rec["lock"]:
        page = rec["doc"][pno]
        d = page.get_text("dict")
        spans = []
        for block in d.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span["text"].strip():
                        spans.append({"bbox": list(span["bbox"]), "text": span["text"],
                                      "size": span["size"], "font": span["font"],
                                      "color": span["color"], "flags": span["flags"]})
        ocr = rec["ocr"].get(pno, [])
        return jsonify(spans=spans[:4000], ocr=ocr[:4000],
                       has_text=bool(spans), width=page.rect.width, height=page.rect.height)


@app.route("/api/<did>/search")
@login_required
def search(did):
    rec = get_rec(did, g.user)
    q = request.args.get("q", "")
    use_ocr = request.args.get("ocr", "1") == "1"
    if not q.strip():
        return jsonify(error="Empty query"), 400
    results, truncated = [], False
    with rec["lock"]:
        doc = rec["doc"]
        for pno in range(doc.page_count):
            page = doc[pno]
            if page.get_text().strip():
                try:
                    rects = page.search_for(q, quads=False)
                except Exception:
                    rects = []
                for r in rects:
                    clip = fitz.Rect(r) + (-45, -3, 45, 3)
                    ctx = page.get_text("text", clip=clip).replace("\n", " ").strip()
                    results.append({"page": pno, "rect": list(r), "kind": "text",
                                    "context": ctx[:140]})
            if use_ocr and pno in rec["ocr"] and rec["ocr"][pno]:
                words = rec["ocr"][pno]
                for (i, j, _t) in find_in_ocr_words(words, q):
                    ctx = " ".join(w["text"] for w in words[max(0, i - 4):j + 5])
                    results.append({"page": pno, "rect": list(union_rect_of(words, i, j)),
                                    "kind": "ocr", "context": ctx[:140]})
            if len(results) >= MAX_SEARCH_RESULTS:
                truncated = True
                break
    return jsonify(query=q, count=len(results), truncated=truncated, results=results)


@app.route("/api/<did>/replace", methods=["POST"])
@login_required
def replace(did):
    rec = get_rec(did, g.user)
    d = request.get_json(force=True, silent=True) or {}
    find, repl = d.get("find", ""), sanitize_text(d.get("replace", ""))
    scope = d.get("scope", "all")
    use_ocr = bool(d.get("ocr", True))
    font_choice = d.get("font", "auto")
    try:
        size_scale = min(3.0, max(0.3, float(d.get("size_scale", 1.0))))
    except (TypeError, ValueError):
        size_scale = 1.0
    if not find:
        return jsonify(error="'find' must not be empty"), 400
    total, touched = 0, 0
    with rec["lock"]:
        doc = rec["doc"]
        pages = [int(d.get("page", 0))] if scope == "page" else range(doc.page_count)
        for pno in pages:
            page = doc[pno]
            n = 0
            if page.get_text().strip():
                n += replace_in_text_layer(page, find, repl)
            # also search the OCR layer (deep-OCR'd images / scanned pages) —
            # a page can have BOTH a text layer and image text
            if use_ocr and pno in rec["ocr"] and rec["ocr"][pno]:
                n += replace_in_ocr_layer(rec, page, pno, find, repl, font_choice, size_scale)
            if n:
                total += n
                touched += 1
    return jsonify(replaced=total, pages_touched=touched)


@app.route("/api/<did>/edit_span", methods=["POST"])
@login_required
def edit_span(did):
    rec = get_rec(did, g.user)
    d = request.get_json(force=True, silent=True) or {}
    pno = int(d.get("page", 0))
    bbox = d.get("bbox")
    new_text = sanitize_text(d.get("text", ""))
    kind = d.get("kind", "text")
    if bbox is None or len(bbox) != 4:
        return jsonify(error="bbox required"), 400
    with rec["lock"]:
        page = rec["doc"][pno]
        r = fitz.Rect(bbox)
        if kind == "ocr":
            words = rec["ocr"].get(pno, [])
            idxs = [i for i, w in enumerate(words)
                    if w["text"] and not (fitz.Rect(w["bbox"]) & r).is_empty]
            if not idxs:
                return jsonify(error="No OCR word at that spot"), 400
            u = fitz.Rect(words[idxs[0]]["bbox"])
            for i in idxs[1:]:
                u |= fitz.Rect(words[i]["bbox"])
            st = ocr_hit_style(words, idxs[0], idxs[-1], "auto")
            fam = d.get("font") or font_root(st["fontname"])
            bold = d["bold"] if "bold" in d else st["bold"]
            italic = bool(d.get("italic", False))
            fontname = style_font(fam, bold, italic)
            color = parse_color(d.get("color"), st["color"]) if d.get("color") else st["color"]
            h = max(4.0, u.height)
            fs, drop = ocr_em_size(new_text, h)
            if d.get("size_scale"):
                fs *= min(3.0, max(0.3, float(d["size_scale"])))
            if d.get("size"):
                fs = float(d["size"])
            repl_u = u + (-1, -1, 1, 1.5)
            page.draw_rect(repl_u, color=None, fill=sample_bg_color(page, repl_u),
                           overlay=True, width=0)
            if new_text.strip():
                baseline = u.y1 - drop
                page.insert_text((u.x0 + 1, baseline), new_text,
                                 fontname=fontname, fontsize=fs,
                                 color=color, overlay=True)
                if d.get("underline"):
                    try:
                        tw = fitz.get_text_length(new_text, fontname=fontname, fontsize=fs)
                    except Exception:
                        tw = fs * 0.55 * len(new_text)
                    draw_under(page, u.x0 + 1, u.x0 + 1 + tw, baseline, fs, color)
            words[idxs[0]]["text"] = new_text
            for i in idxs[1:]:
                words[i]["text"] = ""
        else:
            pdict = page.get_text("dict")
            # Expand the incoming bbox to ALL overlapping spans, so editing a
            # search-hit rect (part of a span) never overlaps the remainder.
            sel = []
            for block in pdict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        sb = fitz.Rect(span["bbox"])
                        if span["text"].strip() and not (sb & r).is_empty:
                            sel.append(sb)
            if not sel:
                return jsonify(error="No text at that spot"), 400
            r = sel[0]
            for sb in sel[1:]:
                r |= sb
            style = style_for_rect(pdict, r)
            orig_font = map_font(style["font"], style["flags"])
            fam = d.get("font") or font_root(orig_font)
            bold = d["bold"] if "bold" in d else (orig_font in _FONT_ROOT and "bo" in orig_font or orig_font.endswith("bi"))
            italic = d["italic"] if "italic" in d else (orig_font in _FONT_ROOT and ("it" in orig_font or orig_font.endswith("bi")))
            style["_force_fontname"] = style_font(fam, bold, italic)
            if d.get("color"):
                style["_force_rgb"] = parse_color(d["color"], int_to_rgb(style["color"]))
            if d.get("size"):
                style["size"] = float(d["size"])
            elif d.get("size_scale"):
                style["size"] = style["size"] * min(3.0, max(0.3, float(d["size_scale"])))
            page.add_redact_annot(r, cross_out=False)
            apply_redactions_safe(page)
            if new_text.strip():
                res = insert_replacement(page, r, new_text, style)
                if d.get("underline"):
                    c = style.get("_force_rgb") or int_to_rgb(style["color"])
                    draw_under(page, r.x0, res["x1"], res["baseline"], res["fontsize"], c)
    return jsonify(ok=True)


@app.route("/api/<did>/replace_region", methods=["POST"])
@login_required
def replace_region(did):
    """Replace everything inside a user-dragged rectangle (multi-line).
    Removes the selected text spans and/or OCR words and writes the new
    (possibly multi-line) text into the freed area, keeping the style."""
    rec = get_rec(did, g.user)
    d = request.get_json(force=True, silent=True) or {}
    pno = int(d.get("page", 0))
    rect = d.get("rect")
    new_text = sanitize_text(d.get("text", ""))
    if not rect or len(rect) != 4:
        return jsonify(error="rect [x0,y0,x1,y1] required"), 400
    r = fitz.Rect(rect)
    with rec["lock"]:
        page = rec["doc"][pno]
        # ---- collect selected text spans --------------------------------- #
        dct = page.get_text("dict")
        targets, first_span = [], None
        for block in dct.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    sb = fitz.Rect(span["bbox"])
                    inter = sb & r
                    if not inter.is_empty and span["text"].strip() and \
                            inter.get_area() >= 0.5 * max(1.0, sb.get_area()):
                        targets.append(sb)
                        if first_span is None:
                            first_span = span
        targets = [sb + (-0.3, -0.3, 0.3, 0.3) for sb in targets]
        # ---- collect selected OCR words ---------------------------------- #
        ocrws = []
        if pno in rec["ocr"]:
            for w in rec["ocr"][pno]:
                wb = fitz.Rect(w["bbox"])
                if w["text"] and not (wb & r).is_empty and \
                        (wb & r).get_area() >= 0.5 * max(1.0, wb.get_area()):
                    ocrws.append(w)
        if not targets and not ocrws:
            return jsonify(error="No text inside the selection"), 400

        # ---- erase -------------------------------------------------------- #
        for sb in targets:
            page.add_redact_annot(sb, cross_out=False)
        if targets:
            apply_redactions_safe(page)
        for w in ocrws:
            wb = fitz.Rect(w["bbox"]) + (-1, -1, 1, 1)
            page.draw_rect(wb, color=None, fill=sample_bg_color(page, wb),
                           overlay=True, width=0)
            w["text"] = ""

        # ---- insert new text --------------------------------------------- #
        if new_text.strip():
            area = targets[0] if targets else fitz.Rect(ocrws[0]["bbox"])
            for sb in targets[1:]:
                area |= sb
            for w in ocrws:
                area |= fitz.Rect(w["bbox"])
            right = min(page.rect.width - 30,
                        max(area.x1 + 60, r.x1 if r.x1 > area.x1 else area.x1))
            box = fitz.Rect(area.x0, area.y0 - 1, right, area.y1 + 1)

            if first_span is not None:
                base_font = map_font(first_span["font"], first_span["flags"])
                fs = float(first_span["size"])
                color = int_to_rgb(first_span["color"])
                cur_bold = "bo" in base_font or base_font.endswith("bi")
                cur_ital = "it" in base_font or base_font.endswith("bi")
            else:
                st = ocr_hit_style(ocrws, 0, len(ocrws) - 1) if ocrws else None
                base_font = st["fontname"] if st else "helv"
                fs, _drop = ocr_em_size(new_text, max(4.0, area.height))
                color = st["color"] if st else (0, 0, 0)
                cur_bold = bool(st and st["bold"])
                cur_ital = False
            # ---- user style overrides (defaults keep detected/original) ----
            fam = d.get("font") or font_root(base_font)
            bold = d["bold"] if "bold" in d else cur_bold
            italic = d["italic"] if "italic" in d else cur_ital
            fontname = style_font(fam, bold, italic)
            if d.get("color"):
                color = parse_color(d["color"], color)
            if d.get("size"):
                fs = float(d["size"])

            # grow the box downward until the (possibly multi-line) text fits
            def est_need(fontsize):
                lines = 0
                for raw_line in new_text.split("\n"):
                    line = raw_line or " "
                    try:
                        lw = fitz.get_text_length(line, fontname=fontname, fontsize=fontsize)
                    except Exception:
                        lw = fontsize * 0.55 * len(line)
                    lines += max(1, int(lw / max(20.0, box.width)) + 1)
                return lines * fontsize * 1.28

            inserted = False
            while fs > 3.0:
                need = est_need(fs)
                if box.y1 - box.y0 >= need:
                    rc = page.insert_textbox(box, new_text, fontname=fontname,
                                             fontsize=fs, color=color,
                                             align=fitz.TEXT_ALIGN_LEFT)
                    if rc >= 0:
                        inserted = True
                        break
                ext = min(page.rect.height - 30, box.y1 + max(need, fs * 3))
                if ext <= box.y1 + 0.5:        # cannot grow any more
                    fs = max(3.0, fs * 0.9)
                else:
                    box.y1 = ext
            if inserted and d.get("underline"):
                underline_spans_in_box(page, box, color)
    return jsonify(ok=True, replaced_spans=len(targets), ocr_words=len(ocrws))


@app.route("/api/<did>/add_text", methods=["POST"])
@login_required
def add_text(did):
    """Add new text: point mode (x,y = baseline) or BOX mode (`rect` given →
    text wraps and auto-shrinks into the user-drawn adjustable box).
    Full styling: font family, size, colour, bold, italic, underline."""
    rec = get_rec(did, g.user)
    d = request.get_json(force=True, silent=True) or {}
    pno = int(d.get("page", 0))
    text = sanitize_text(d.get("text", ""))
    size = min(max(float(d.get("size", 14)), 4), 144)
    rgb = parse_color(d.get("color", "#000000"), (0, 0, 0))
    fontname = style_font(d.get("font") if d.get("font") in OCR_FONT_CHOICES else "helv",
                          bool(d.get("bold")), bool(d.get("italic")))
    if not text.strip():
        return jsonify(error="Empty text"), 400
    rect = d.get("rect")
    with rec["lock"]:
        page = rec["doc"][pno]
        if rect and len(rect) == 4:                       # adjustable box mode
            box = fitz.Rect(rect) & page.rect
            fs = size
            while fs > 3.0:
                rc = page.insert_textbox(box, text, fontname=fontname, fontsize=fs,
                                         color=rgb, align=fitz.TEXT_ALIGN_LEFT)
                if rc >= 0:
                    break
                fs -= 0.5
            if d.get("underline"):
                underline_spans_in_box(page, box, rgb)
            return jsonify(ok=True, mode="box", fontsize=fs)
        x, y = float(d.get("x", 72)), float(d.get("y", 72))
        page.insert_text((x, y), text, fontname=fontname,
                         fontsize=size, color=rgb, overlay=True)
        if d.get("underline"):
            try:
                tw = fitz.get_text_length(text, fontname=fontname, fontsize=size)
            except Exception:
                tw = size * 0.55 * len(text)
            draw_under(page, x, x + tw, y, size, rgb)
    return jsonify(ok=True, mode="point")


@app.route("/api/<did>/ocr/page/<int:pno>", methods=["POST"])
@login_required
def ocr_single(did, pno):
    rec = get_rec(did, g.user)
    if not OCR_OK:
        return jsonify(error="Tesseract OCR engine is not available on this server"), 500
    with rec["lock"]:
        rec["ocr"][pno] = ocr_page(rec, pno)
    return jsonify(ok=True, page=pno, words=len(rec["ocr"][pno]))


@app.route("/api/<did>/ocr/start", methods=["POST"])
@login_required
def ocr_start(did):
    rec = get_rec(did, g.user)
    if not OCR_OK:
        return jsonify(error="Tesseract OCR engine is not available on this server"), 500
    if rec["ocr_status"]["running"]:
        return jsonify(ok=True, message="OCR already running", **rec["ocr_status"])
    d = request.get_json(force=True, silent=True) or {}
    force = bool(d.get("force", False))
    spec = d.get("pages")                              # "6-23, 45, 3" or [6,45]
    with rec["lock"]:
        doc = rec["doc"]
        if force and not spec:
            rec["ocr"].clear()                       # re-OCR everything
        if spec:
            wanted, bad = parse_page_spec(spec, doc.page_count)
            pages = [p for p in wanted if force or p not in rec["ocr"]]
        else:
            bad = []
            pages = [p for p in range(doc.page_count)
                     if p not in rec["ocr"] and (force or page_needs_ocr(doc[p]))]
    if not pages:
        return jsonify(ok=True, queued=0, invalid=bad,
                       message="Those pages are already OCR'd" if spec and not bad
                       else "Nothing to OCR")
    threading.Thread(target=ocr_worker, args=(rec, pages), daemon=True).start()
    return jsonify(ok=True, queued=len(pages), invalid=bad,
                   pages_1based=[p + 1 for p in pages])


@app.route("/api/<did>/ocr/status")
@login_required
def ocr_status(did):
    rec = get_rec(did, g.user)
    return jsonify(done_pages=len(rec["ocr"]), **rec["ocr_status"])


@app.route("/api/<did>/revert", methods=["POST"])
@login_required
def revert(did):
    rec = get_rec(did, g.user)
    with rec["lock"]:
        rec["doc"].close()
        rec["doc"] = fitz.open(rec["path"])
        rec["ocr"].clear()
        rec["ocr_status"] = {"running": False, "done": 0, "total": 0, "error": None}
    return jsonify(ok=True)


@app.route("/api/<did>", methods=["DELETE"])
@login_required
def delete_doc(did):
    rec = get_rec(did, g.user)
    with rec["lock"]:
        rec["doc"].close()
    DOCS.pop(did, None)
    con = db()
    row = con.execute("SELECT path FROM documents WHERE doc_id=?", (did,)).fetchone()
    if row and os.path.exists(row["path"]):
        os.remove(row["path"])
    con.execute("DELETE FROM documents WHERE doc_id=?", (did,))
    con.commit(); con.close()
    return jsonify(ok=True)


@app.route("/api/<did>/download")
@login_required
def download(did):
    rec = get_rec(did, g.user)
    with rec["lock"]:
        data = rec["doc"].tobytes(garbage=4, deflate=True)
    base = os.path.splitext(rec["name"])[0]
    return send_file(io.BytesIO(data), as_attachment=True,
                     download_name=f"edited_{base}.pdf", mimetype="application/pdf")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File too large (limit {MAX_UPLOAD_MB} MB)"), 413


@app.errorhandler(404)
def not_found(e):
    if wants_json():
        return jsonify(error=getattr(e, "description", "Not found")), 404
    return redirect(url_for("login_page"))


@app.errorhandler(403)
def forbidden(e):
    return jsonify(error=getattr(e, "description", "Forbidden")), 403


if __name__ == "__main__":
    print(f" * OCR engine available: {OCR_OK}")
    print(f" * Database: {DB_PATH}")
    app.run(host="0.0.0.0", port=8000, threaded=True, use_reloader=False)
