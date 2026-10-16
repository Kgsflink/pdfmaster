"""
Pluggable, multi-language OCR engine.

Language support
----------------
Every language is described once in :data:`LANG_PACKS` (script, tesseract code,
RapidOCR model).  The engine then picks whatever the *active backend* can do:

===========  ==========================================  ====================
backend      how a language is handled                   notes
===========  ==========================================  ====================
tesseract    ``-l hin+eng`` (native multi-language)      needs the .traineddata
rapidocr     one ONNX rec model per script, results are   ships English; other
             merged line-by-line (see ``merge_word_lists``) scripts come from
                                                        ``models/<script>_rec.onnx``
easyocr      language list handed to the reader           optional heavy backend
===========  ==========================================  ====================

Mixed Hindi + English documents therefore work in **both** backends:

* Tesseract is asked for ``hin+eng`` — it decides per word.
* RapidOCR runs the English model and the Devanagari model over the same page
  image and :func:`merge_word_lists` keeps, for every visual line, the reading
  of the model whose script dominates that line (word-level fall-back for lines
  that really are mixed).

Quality improvements over the first version
-------------------------------------------
* small/low-res scans are up-scaled before recognition (and the boxes scaled
  back), which is the single biggest win on 72–150 dpi scans,
* Unicode NFC normalisation (Devanagari matras arrive in a dozen spellings),
* junk filtering by confidence (Tesseract happily returns ``॥१56#/_``),
* **Devanagari numerals are folded to ASCII** so a search for ``110001`` finds
  ``११०००१`` and vice-versa (see ``folder``),
* a second Tesseract pass with ``--psm 6`` when a page looks empty,
* per-line grouping exposed for the UI / cache (``lines_of``).

Every engine returns the same normalised structure so the editor does not care
which one ran::

    [{"text": "Invoice", "conf": 92.4,
      "bbox": [x0, y0, x1, y1],          # PDF points
      "color": [r, g, b],                # 0..1 detected text colour
      "bg": [r, g, b],                   # 0..1 detected background colour
      "bold": False, "line": 3}, ...]
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import unicodedata

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(APP_DIR, "models")

# --------------------------------------------------------------------------- #
# Language packs
# --------------------------------------------------------------------------- #
#   code -> (label, script, tesseract code, rapidocr model, aliases)
LANG_PACKS = [
    ("en", "English", "latin", "eng", "english", ("eng", "english")),
    ("hi", "Hindi — हिन्दी", "devanagari", "hin", "devanagari", ("hin", "hindi")),
    ("mr", "Marathi — मराठी", "devanagari", "mar", "devanagari", ("mar", "marathi")),
    ("sa", "Sanskrit — संस्कृतम्", "devanagari", "san", "devanagari", ("san", "sanskrit")),
    ("ne", "Nepali — नेपाली", "devanagari", "nep", "devanagari", ("nep", "nepali")),
    ("bn", "Bengali — বাংলা", "bengali", "ben", None, ("ben", "bengali")),
    ("gu", "Gujarati — ગુજરાતી", "gujarati", "guj", None, ("guj", "gujarati")),
    ("pa", "Punjabi — ਪੰਜਾਬੀ", "gurmukhi", "pan", None, ("pan", "punjabi")),
    ("ta", "Tamil — தமிழ்", "tamil", "tam", None, ("tam", "tamil")),
    ("te", "Telugu — తెలుగు", "telugu", "tel", None, ("tel", "telugu")),
    ("kn", "Kannada — ಕನ್ನಡ", "kannada", "kan", None, ("kan", "kannada")),
    ("ml", "Malayalam — മലയാളം", "malayalam", "mal", None, ("mal", "malayalam")),
    ("ur", "Urdu — اردو", "arabic", "urd", "arabic", ("urd", "urdu")),
    ("ar", "Arabic — العربية", "arabic", "ara", "arabic", ("ara", "arabic")),
]
LANG_INFO = {code: {"code": code, "label": label, "script": script,
                    "tess": tess, "rapid": rapid, "aliases": aliases}
             for code, label, script, tess, rapid, aliases in LANG_PACKS}
ALIAS_TO_CODE = {"auto": "auto", "": "auto"}
for _c, _i in LANG_INFO.items():
    ALIAS_TO_CODE[_c] = _c
    for _a in _i["aliases"]:
        ALIAS_TO_CODE[_a] = _c

# Char-class helpers ------------------------------------------------------- #
_DEV_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
_SCRIPT_TEST = [
    ("devanagari", re.compile(r"[\u0900-\u097F]")),
    ("bengali", re.compile(r"[\u0980-\u09FF]")),
    ("gurmukhi", re.compile(r"[\u0A00-\u0A7F]")),
    ("gujarati", re.compile(r"[\u0A80-\u0AFF]")),
    ("tamil", re.compile(r"[\u0B80-\u0BFF]")),
    ("telugu", re.compile(r"[\u0C00-\u0C7F]")),
    ("kannada", re.compile(r"[\u0C80-\u0CFF]")),
    ("malayalam", re.compile(r"[\u0D00-\u0D7F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F]")),
    ("latin", re.compile(r"[A-Za-z\u00C0-\u024F]")),
    ("digit", re.compile(r"[0-9\u0966-\u096F]")),
]


def normalize_langs(langs) -> list:
    """``None`` / ``'auto'`` / ``'hin+eng'`` / ``['hi','en']`` -> ``['hi','en']``.

    ``[]`` means "decide automatically" (see :func:`OcrEngine.run_image`).
    """
    if langs is None:
        return []
    if isinstance(langs, str):
        txt = langs.strip().lower()
        if not txt or txt in ("auto", "all", "*"):
            return []
        parts = re.split(r"[+,;|/\s]+", txt)
    else:
        parts = []
        for item in langs:
            parts.extend(re.split(r"[+,;|/\s]+", str(item).lower()))
    out = []
    for p in parts:
        code = ALIAS_TO_CODE.get(p.strip())
        if code and code != "auto" and code not in out:
            out.append(code)
    return out


def script_of(text: str) -> str:
    """Dominant script of a string (``latin`` / ``devanagari`` / ``mixed`` / '')."""
    if not text:
        return ""
    counts = {}
    for name, rx in _SCRIPT_TEST:
        n = len(rx.findall(text))
        if n:
            counts[name] = n
    if not counts:
        return ""
    if "digit" in counts and len(counts) == 1:
        return "digit"
    counts.pop("digit", None)
    if not counts:
        return "digit"
    top = max(counts, key=counts.get)
    total = sum(counts.values())
    if total >= 4 and counts[top] / total < 0.72:
        return "mixed"
    return top


def fold_digits(text: str) -> str:
    """Devanagari ०-९ -> ASCII 0-9 (1:1, so match offsets stay valid)."""
    if not text:
        return text
    if all(ord(c) < 0x0966 or ord(c) > 0x096F for c in text):
        return text
    return "".join(_DEV_DIGITS.get(c, c) for c in text)


def clean_word(text: str) -> str:
    """NFC-normalise, drop control characters, repair the usual OCR noise."""
    if not text:
        return ""
    txt = unicodedata.normalize("NFC", str(text))
    txt = txt.replace("\u094d\u200d", "\u094d").replace("\u200d", "").replace("\u200c", "")
    txt = "".join(ch for ch in txt if ch == "\n" or unicodedata.category(ch)[0] != "C")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


# --------------------------------------------------------------------------- #
# Tesseract discovery
# --------------------------------------------------------------------------- #
TESS_LOCAL = os.path.expanduser("~/tess-local/usr")
TESS_CANDIDATES = [
    os.environ.get("TESSERACT_CMD", ""),
    os.path.join(APP_DIR, ".tessenv", "bin", "tesseract"),        # app-local build
    os.path.join(APP_DIR, ".tessenv", "bin", "tesseract.exe"),
    os.path.join(TESS_LOCAL, "bin", "tesseract"),
    r"G:\tesseract\tesseract.exe",
    r"G:\tesseract\bin\tesseract.exe",
    r"G:\tesseract\tesseract",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/data/data/com.termux/files/usr/bin/tesseract",
]
TESSDATA_CANDIDATES = [
    os.environ.get("TESSDATA_PREFIX", ""),
    os.path.join(APP_DIR, ".tessenv", "share", "tessdata"),       # app-local build
    os.path.join(TESS_LOCAL, "share", "tesseract-ocr", "5", "tessdata"),
    os.path.join(TESS_LOCAL, "share", "tessdata"),
    r"G:\tesseract\tessdata",
    r"C:\Program Files\Tesseract-OCR\tessdata",
    "/usr/share/tesseract-ocr/5/tessdata",
    "/usr/share/tesseract-ocr/4.00/tessdata",
    "/usr/share/tessdata",
]


def find_tesseract():
    """(exe, tessdata_dir) or (None, None)."""
    exe = None
    for cand in TESS_CANDIDATES:
        if not cand:
            continue
        if os.path.exists(cand):
            exe = cand
            break
    if not exe:
        exe = shutil.which("tesseract")
    if not exe:
        return None, None
    tdata = None
    for cand in TESSDATA_CANDIDATES:
        if cand and os.path.isdir(cand) and any(f.endswith(".traineddata") for f in os.listdir(cand)):
            tdata = cand
            break
    if not tdata:
        guess = os.path.join(os.path.dirname(os.path.dirname(exe)), "share", "tessdata")
        if os.path.isdir(guess):
            tdata = guess
    return exe, tdata


# --------------------------------------------------------------------------- #
# Style detection (numpy)
# --------------------------------------------------------------------------- #
def analyze_word_patch(arr: np.ndarray, box) -> dict:
    """Text colour / background colour / bold estimate of one word patch.

    ``arr`` is an RGB uint8 numpy array of the page image; ``box`` is
    (x0, y0, x1, y1) inside that array.
    """
    try:
        x0 = max(0, int(box[0]))
        y0 = max(0, int(box[1]))
        x1 = min(arr.shape[1], int(box[2]))
        y1 = min(arr.shape[0], int(box[3]))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return {}
        patch = arr[y0:y1, x0:x1]
        lum = (patch[..., 0].astype(np.int32) * 299 + patch[..., 1].astype(np.int32) * 587
               + patch[..., 2].astype(np.int32) * 114) / 1000.0
        mean = float(lum.mean())
        thr = max(40.0, min(200.0, mean * 0.72))
        dark = lum < thr
        light = ~dark
        nd, nl = int(dark.sum()), int(light.sum())
        if nd == 0 or nl == 0:
            return {}
        fg = patch[dark].mean(axis=0)
        bg = patch[light].mean(axis=0)
        density = nd / float(dark.size)
        return {"color": [float(v) / 255.0 for v in fg],
                "bg": [float(v) / 255.0 for v in bg],
                "bold": density > 0.30,
                "density": round(density, 3)}
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# Line grouping / merging (also used by the API to show multi-language output)
# --------------------------------------------------------------------------- #
def group_lines(words: list, y_tol: float | None = None) -> list:
    """Word list -> visual lines: ``[{"text", "words", "bbox", "index"}]``."""
    ws = [w for w in (words or []) if (w.get("text") or "").strip()]
    if not ws:
        return []
    heights = [max(1.0, (w.get("bbox") or (0, 0, 0, 1))[3] - (w.get("bbox") or (0, 0, 0, 1))[1])
               for w in ws]
    tol = y_tol if y_tol is not None else max(2.0, float(np.median(heights)) * 0.55)
    ws = sorted(ws, key=lambda w: ((w["bbox"][1] + w["bbox"][3]) / 2.0, w["bbox"][0]))
    lines, cur = [], []
    for w in ws:
        bb = w["bbox"]
        cy = (bb[1] + bb[3]) / 2.0
        if cur:
            cys = [(c["bbox"][1] + c["bbox"][3]) / 2.0 for c in cur]
            if abs(cy - (sum(cys) / len(cys))) <= tol:
                cur.append(w)
                continue
        if cur:
            lines.append(cur)
        cur = [w]
    if cur:
        lines.append(cur)
    out = []
    for li, line in enumerate(lines):
        line.sort(key=lambda w: w["bbox"][0])
        for w in line:
            w["line"] = li
        xs0 = min(w["bbox"][0] for w in line)
        ys0 = min(w["bbox"][1] for w in line)
        xs1 = max(w["bbox"][2] for w in line)
        ys1 = max(w["bbox"][3] for w in line)
        out.append({"index": li, "text": " ".join(w["text"] for w in line),
                    "script": script_of(" ".join(w["text"] for w in line)),
                    "bbox": [xs0, ys0, xs1, ys1], "words": line})
    return out


_DIGITS = re.compile(r"[0-9\u0966-\u096F]")


def mem_available_mb() -> float:
    """Free memory in MB (-1 when unknown).  Used to avoid OOM-killing the worker."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    try:                                    # not Linux: fall back to cgroup limit
        with open("/sys/fs/cgroup/memory.max") as fh:
            return round(int(fh.read().strip()) / 1048576.0, 1)
    except Exception:
        return -1.0


def _numeric_token(txt: str) -> bool:
    """Numbers / amounts / ids carry meaning even when Tesseract is unsure —
    '1,250.00', '110001', '₹450'.  Keep them (they used to be filtered away,
    which silently broke search-and-replace on invoices)."""
    if not txt:
        return False
    core = txt.strip(" .,:;/-–—()[]|'\"\u20b9$\u20ac\u00a3")
    if not core:
        return False
    digits = len(_DIGITS.findall(core))
    return digits >= 2 and digits / max(1, len(core)) >= 0.5


def _ix(a, b) -> float:
    """Intersection over the smaller box (a,b are [x0,y0,x1,y1])."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    small = min(max(1e-6, (a[2] - a[0]) * (a[3] - a[1])),
                max(1e-6, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / small


def merge_word_lists(primary: list, secondary: list, *, min_ix: float = 0.45) -> list:
    """Merge two readings of the *same* image (different scripts).

    ``primary`` is the specialist reading (e.g. Devanagari), ``secondary`` the
    general one (English).  Per visual line: if the line is essentially one
    script, that model's reading wins outright; genuinely mixed lines are merged
    word by word (the model whose script matches the word wins; unmatched words
    are kept from whichever list has them).
    """
    if not primary:
        return list(secondary or [])
    if not secondary:
        return list(primary)
    p_lines = group_lines(primary)
    s_lines = group_lines(secondary)
    used_s = set()
    out: list = []
    for pl in p_lines:
        match = None
        for si, sl in enumerate(s_lines):
            if si in used_s:
                continue
            if _ix(pl["bbox"], sl["bbox"]) > 0.3 or abs(
                    (pl["bbox"][1] + pl["bbox"][3]) / 2 - (sl["bbox"][1] + sl["bbox"][3]) / 2) < 4:
                match = (si, sl)
                break
        if match is None:
            out.extend(pl["words"])
            continue
        si, sl = match
        used_s.add(si)
        p_script, s_script = script_of(pl["text"]), script_of(sl["text"])
        if p_script == "devanagari" and s_script in ("latin", "digit", ""):
            out.extend(pl["words"])
        elif s_script == "latin" and p_script in ("digit", ""):
            out.extend(sl["words"])
        else:                                     # mixed line -> word by word
            kept = list(pl["words"])
            for sw in sl["words"]:
                if not any(_ix(sw["bbox"], pw["bbox"]) > min_ix for pw in pl["words"]):
                    kept.append(sw)
                elif script_of(sw["text"]) == "latin" and script_of(
                        next((pw["text"] for pw in pl["words"]
                              if _ix(sw["bbox"], pw["bbox"]) > min_ix), "")) == "devanagari":
                    kept = [pw for pw in kept if _ix(sw["bbox"], pw["bbox"]) <= min_ix]
                    kept.append(sw)
            out.extend(kept)
    for si, sl in enumerate(s_lines):
        if si not in used_s:
            out.extend(sl["words"])
    return group_lines_flat(out)


# Scripts whose Tesseract models read Indic words well but *corrupt* the Latin
# words / amounts / ids next to them when used in a combined ``-l`` pass
# ("1,250.00" -> "7,250.00", "110001" -> "70007").
COMPLEX_SCRIPTS = {"devanagari", "bengali", "gurmukhi", "gujarati", "tamil",
                   "telugu", "kannada", "malayalam", "arabic"}
COMPLEX_TESS = {c for c, i in LANG_INFO.items() if i["script"] in COMPLEX_SCRIPTS}


def _in_script(txt: str, script: str) -> bool:
    m = dict(_SCRIPT_TEST).get(script)
    return bool(m and m.search(txt or ""))


def _ascii_ish(txt: str) -> bool:
    return bool(txt) and all(0x20 <= ord(ch) <= 0x7E for ch in txt)


def merge_script_passes(primary: list, secondary: list, *, min_ix: float = 0.5) -> list:
    """Merge an Indic reading with an English reading **of the same image**.

    Tesseract's Devanagari model reads Devanagari far better than ``eng`` does,
    but it also mangles the Latin/digit tokens around it — on our own test
    invoice ``-l hin+eng`` turned ``1,250.00`` into ``7,250.00`` and
    ``110001`` into ``70007``, while ``-l eng`` got every number right and every
    Devanagari word wrong.  So each token that contains an Indic character is
    kept from the Indic pass, every other token prefers the English pass, and
    Latin words the Indic pass missed entirely are appended.  This is what
    makes "Hindi *together with* English" actually work on invoices/scans.
    """
    if not primary:
        return list(secondary or [])
    if not secondary:
        return list(primary)
    indic_scripts = ("devanagari", "bengali", "gurmukhi", "gujarati", "tamil",
                     "telugu", "kannada", "malayalam", "arabic")
    def is_indic(t: str) -> bool:
        return any(_in_script(t, sc) for sc in indic_scripts)
    out, used = [], set()
    for pw in primary:
        txt = pw.get("text") or ""
        best, bi = 0.0, None
        for i, sw in enumerate(secondary):
            if i in used:
                continue
            ix = _ix(pw["bbox"], sw["bbox"])
            if ix > best:
                best, bi = ix, i
        if bi is not None and best >= min_ix:
            used.add(bi)
            sw = secondary[bi]
            stxt = (sw.get("text") or "").strip()
            # only swap one plain-Latin token for another: if the Indic pass
            # read a currency sign (₹) or other symbol, that reading is better
            if (stxt and stxt != txt and _ascii_ish(stxt) and _ascii_ish(txt)
                    and not is_indic(stxt) and not is_indic(txt)):
                merged = dict(pw)
                merged["text"] = stxt
                merged["conf"] = max(float(pw.get("conf") or 0.0),
                                     float(sw.get("conf") or 0.0))
                merged["merged"] = "latin-pass"
                out.append(merged)
                continue
        out.append(pw)
    for i, sw in enumerate(secondary):                 # words the Indic pass lost
        stxt = (sw.get("text") or "").strip()
        if i in used or not _ascii_ish(stxt) or is_indic(stxt):
            continue
        if any(_ix(sw["bbox"], pw["bbox"]) >= min_ix for pw in primary):
            continue
        sw = dict(sw)
        sw["merged"] = "latin-pass-added"
        out.append(sw)
    return group_lines_flat(out)


def group_lines_flat(words: list) -> list:
    """Sort + (re)number words into reading order without dropping any."""
    try:
        lines = group_lines(words)
        flat = [w for line in lines for w in line["words"]]
        return flat or list(words or [])
    except Exception:
        return list(words or [])


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class OcrEngine:
    """One object per process; ``run_image`` is thread-safe enough for the
    background jobs used by the editor."""

    MIN_FREE_MB = 900          # refuse to load RapidOCR below this (2 GB boxes)
    KEEP_FREE_MB = 950         # drop the models again when memory gets this tight

    def __init__(self, lang: str = "auto"):
        self.lang = lang                     # default when a caller passes None
        self.name = "none"                   # backend id: tesseract|rapidocr|easyocr|none
        self.last_error: str | None = None    # last backend failure (memory, model…)
        self.detail = ""
        self._lock = threading.Lock()
        self._rapids: dict = {}              # "english" -> the ONE shared RapidOCR
        self._recs: dict = {}                # script model -> swapped-in recognizer
        self._easy = None
        self._tess_exe = self._tess_data = None
        self.tess_langs: list = []           # codes available in tessdata
        self.rapid_models: dict = {}         # model name -> onnx path
        self.rapid_ok = False                # rapidocr-onnxruntime importable?
        self.easy_ok = False
        self._detect()

    # ------------------------------------------------------------------ detect
    def _discover_rapid_models(self) -> dict:
        """RapidOCR rec models: the built-in English one + every
        ``models/<name>_rec.onnx`` shipped with (or dropped into) the app."""
        models = {"english": None}           # None = bundled default model
        try:
            for p in sorted(glob.glob(os.path.join(MODEL_DIR, "*_rec.onnx"))):
                name = os.path.basename(p)[:-len("_rec.onnx")]
                models[name] = p
        except Exception:
            pass
        return models

    def _detect(self):
        self.rapid_models = self._discover_rapid_models()
        try:
            import rapidocr_onnxruntime                     # noqa: F401
            self.rapid_ok = True
        except Exception:
            self.rapid_ok = False
        try:
            import easyocr                                  # noqa: F401
            self.easy_ok = True
        except Exception:
            self.easy_ok = False
        exe, tdata = find_tesseract()
        if exe:
            try:
                env = dict(os.environ)
                if tdata:
                    env["TESSDATA_PREFIX"] = tdata
                out = subprocess.run([exe, "--version"], capture_output=True, text=True,
                                     timeout=20, env=env)
                if out.returncode == 0:
                    self._tess_exe, self._tess_data = exe, tdata
                    self.name = "tesseract"
                    self.detail = (out.stdout or out.stderr).splitlines()[0].strip()
                    self.tess_langs = self._tess_list(data_dir=tdata, exe=exe)
                    return
            except Exception:
                pass
        try:
            from rapidocr_onnxruntime import RapidOCR        # type: ignore
            self.rapid_ok = True
            with self._lock:
                self._rapids["english"] = RapidOCR()
            self.name = "rapidocr"
            extra = [k for k in self.rapid_models if k != "english"]
            self.detail = ("RapidOCR (onnxruntime, offline)" +
                           ("" if not extra else " + models: " + ", ".join(extra)))
            return
        except Exception:
            pass
        try:
            import easyocr                                     # type: ignore
            with self._lock:
                self._easy = easyocr.Reader(["en"], gpu=False, verbose=False)
            self.name = "easyocr"
            self.detail = "EasyOCR"
        except Exception:
            self.name = "none"
            self.detail = ("No OCR engine found. Install one with:  "
                           "pip install rapidocr-onnxruntime   (offline, recommended)  "
                           "or install Tesseract and 'pip install pytesseract'.")

    def _tess_list(self, data_dir=None, exe=None) -> list:
        try:
            env = dict(os.environ)
            if data_dir:
                env["TESSDATA_PREFIX"] = data_dir
            out = subprocess.run([exe or self._tess_exe, "--list-langs"], capture_output=True,
                                 text=True, timeout=30, env=env)
            lines = [l.strip() for l in (out.stdout or "").splitlines()]
            return [l for l in lines[1:] if l and " " not in l]
        except Exception:
            return []

    @property
    def available(self) -> bool:
        return self.name != "none"

    # ------------------------------------------------------------------ langs
    def lang_status(self) -> list:
        """UI-ready list: every pack with the backends that can run it."""
        out = []
        for code, info in LANG_INFO.items():
            tess_ok = bool(info["tess"]) and (not self.tess_langs or info["tess"] in self.tess_langs)
            rapid_ok = bool(info["rapid"]) and info["rapid"] in (self.rapid_models or {})
            easy_ok = self.name == "easyocr"
            ok = {"tesseract": tess_ok, "rapidocr": rapid_ok, "easyocr": easy_ok}.get(self.name, False)
            out.append({"code": code, "label": info["label"], "script": info["script"],
                        "tess": info["tess"], "rapid": info["rapid"], "ok": bool(ok)})
        return out

    def supported(self, code: str) -> bool:
        info = LANG_INFO.get(code)
        if not info:
            return False
        if self.name == "tesseract":
            return bool(info["tess"]) and (not self.tess_langs or info["tess"] in self.tess_langs)
        if self.name == "rapidocr":
            return bool(info["rapid"]) and info["rapid"] in (self.rapid_models or {})
        if self.name == "easyocr":
            return code in ("en", "hi")
        return False

    def resolve_langs(self, langs=None) -> dict:
        """-> ``{"requested": [...], "usable": [...], "dropped": [...],
        "auto": bool}``."""
        req = normalize_langs(langs if langs is not None else self.lang)
        auto = not req
        usable = [c for c in req if self.supported(c)]
        dropped = [c for c in req if c not in usable]
        if not usable and not auto:
            usable = ["en"] if self.supported("en") else []
        return {"requested": req, "usable": usable, "dropped": dropped, "auto": auto}

    def describe(self) -> dict:
        return {"engine": self.name, "detail": self.detail,
                "backends": self.backends(), "rapid_ok": self.rapid_ok,
                "easy_ok": self.easy_ok,
                "tesseract": self._tess_exe, "tessdata": self._tess_data,
                "tess_langs": self.tess_langs, "rapid_models": sorted(self.rapid_models),
                "languages": self.lang_status(), "models_dir": MODEL_DIR}

    # ------------------------------------------------------------------- run
    def backends(self) -> list:
        """Backends that can actually run right now (for the UI dropdown)."""
        out = []
        if self._tess_exe:
            out.append({"id": "tesseract", "label": "Tesseract" +
                        (" (%d languages)" % len(self.tess_langs) if self.tess_langs else ""),
                        "multi_lang": True})
        if self.rapid_ok:
            extra = [k for k in (self.rapid_models or {}) if k != "english"]
            out.append({"id": "rapidocr",
                        "label": "RapidOCR (offline)" + (" + " + ", ".join(extra) if extra else ""),
                        "multi_lang": bool(extra)})
        if self.easy_ok:
            out.append({"id": "easyocr", "label": "EasyOCR", "multi_lang": False})
        return out

    def pick_backend(self, backend, lang_codes) -> str:
        """Resolve 'auto' to a concrete backend for the requested languages."""
        if backend and backend not in ("auto", "", None):
            if backend == "tesseract" and not self._tess_exe:
                return self.name
            if backend == "rapidocr" and not self.rapid_ok:
                return self.name
            if backend == "easyocr" and not self.easy_ok:
                return self.name
            return backend
        need_complex = any(LANG_INFO.get(c, {}).get("script") != "latin" for c in (lang_codes or []))
        avail = mem_available_mb()
        room = avail < 0 or avail >= self.MIN_FREE_MB
        if not need_complex:
            # plain Latin: RapidOCR reads scans better than Tesseract when present
            # (but not when there is no room for its ONNX sessions)
            if self.rapid_ok and "english" in (self.rapid_models or {}) and room:
                return "rapidocr"
        if self._tess_exe:
            return "tesseract"
        if self.rapid_ok:
            return "rapidocr"
        if self.easy_ok:
            return "easyocr"
        return self.name

    def run_image(self, img, langs=None, backend=None, merge: bool = True) -> list:
        """OCR a PIL image -> normalised words in *image pixel* coordinates.

        ``backend``: ``None``/``'auto'`` | ``'tesseract'`` | ``'rapidocr'`` |
        ``'easyocr'`` (see :meth:`backends`).  ``merge`` enables the two-pass
        "Hindi + English together" reading (see :func:`merge_script_passes`).
        """
        if not self.available:
            return []
        info = self.resolve_langs(langs)
        info["merge"] = bool(merge)
        which = self.pick_backend(backend, info["usable"])
        info["backend"] = which
        if which == "tesseract":
            return self._run_tesseract(img, info)
        if which == "rapidocr":
            return self._run_rapid(img, info)
        if which == "easyocr":
            return self._run_easy(img, info)
        return []

    # -- shared helpers ---------------------------------------------------- #
    @staticmethod
    def _prep(img):
        """Upscale small scans (biggest single OCR win) and return (img, scale)."""
        try:
            from PIL import ImageOps
            w, h = img.size
            scale = 1.0
            if max(w, h) < 1000:                 # very low-res scan / thumbnail
                scale = min(3.0, 1600.0 / max(1, max(w, h)))
            if scale > 1.05:
                img = img.resize((int(w * scale), int(h * scale)))
            return img, scale
        except Exception:
            return img, 1.0

    @staticmethod
    def _finish(out, arr, scale, min_conf):
        words = []
        for wd in out or []:
            txt = clean_word(wd.get("text"))
            if not txt:
                continue
            conf = float(wd.get("conf") or 0.0)
            if min_conf and conf < min_conf:
                continue
            bb = [float(v) / scale for v in wd["bbox"]]
            wd = {"text": txt, "conf": round(conf, 1), "bbox": bb}
            st = analyze_word_patch(arr, [v * scale for v in bb])
            if st:
                wd.update(st)
            words.append(wd)
        return words

    # -- tesseract --------------------------------------------------------- #
    def _tess_env(self):
        env = dict(os.environ)
        if self._tess_data:
            env["TESSDATA_PREFIX"] = self._tess_data
        return env

    def _tess_args(self, lang_codes) -> str:
        codes = [LANG_INFO[c]["tess"] for c in lang_codes if c in LANG_INFO and LANG_INFO[c]["tess"]]
        codes = [c for c in codes if not self.tess_langs or c in self.tess_langs]
        if not codes:
            codes = ["eng"]
        # de-duplicate, keep order, English last (Hindi-first reads Devanagari
        # words better, "eng" still catches the Latin ones)
        seen, ordered = set(), []
        for c in sorted(codes, key=lambda c: (c == "eng", c)):
            if c not in seen:
                seen.add(c)
                ordered.append(c)
        return "+".join(ordered)

    def _tess_pass(self, img, lang_str, *, allow_fallback: bool = True,
                   psms=("3", "6")) -> list:
        """One pytesseract pass -> raw tokens (no styling, no filtering)."""
        try:
            import pytesseract
        except Exception:
            return []
        attempts = (lang_str, "eng", None) if allow_fallback else (lang_str,)
        for attempt in attempts:
            for psm in psms:
                try:
                    kw = dict(output_type=pytesseract.Output.DICT,
                              config="--psm %s" % psm)
                    if attempt:
                        kw["lang"] = attempt
                    data = pytesseract.image_to_data(img, **kw)
                except Exception as exc:
                    msg = str(exc)
                    if attempt and ("Failed loading" in msg or "tessdata" in msg.lower()):
                        break                      # language pack missing
                    return []
                words = []
                for i, txt in enumerate(data.get("text", [])):
                    txt = (txt or "").strip()
                    if not txt:
                        continue
                    try:
                        conf = float(data["conf"][i])
                    except (TypeError, ValueError):
                        conf = -1.0
                    x, y, w, h = (data["left"][i], data["top"][i],
                                  data["width"][i], data["height"][i])
                    if w <= 0 or h <= 0:
                        continue
                    words.append({"text": txt, "conf": conf,
                                  "bbox": [float(x), float(y),
                                           float(x + w), float(y + h)], "_tess": True})
                if words:
                    return words
        return []

    def _run_tesseract(self, img, info: dict) -> list:
        try:
            import pytesseract
        except Exception:
            return []
        pytesseract.pytesseract.tesseract_cmd = self._tess_exe
        img, scale = self._prep(img)
        arr = np.asarray(img.convert("RGB"))
        lang_codes = info["usable"]
        if info["auto"] or not lang_codes:
            # auto: every script this build knows, English included
            lang_codes = [c for c in ("hi", "en") if self.supported(c)] or ["en"]
        words = self._tess_pass(img, self._tess_args(lang_codes))
        if not words:
            return []
        # -- "Hindi together with English": a second, Latin-only pass ----------
        # The Indic models read Devanagari well but corrupt Latin words, amounts
        # and ids; the English model is right about those and wrong about the
        # Devanagari.  Merge the two per token (see merge_script_passes).
        needs_merge = (info.get("merge", True)
                       and any(c in COMPLEX_TESS for c in lang_codes)
                       and self.supported("en") and lang_codes != ["en"])
        if needs_merge:
            eng = self._tess_pass(img, "eng", allow_fallback=False, psms=("3",))
            if eng:
                words = merge_script_passes(words, eng)
        min_conf = 40.0 if lang_codes != ["en"] else 30.0
        words = [w for w in words
                 if float(w.get("conf") or 0.0) >= min_conf
                 or _numeric_token(w.get("text") or "")]
        return self._finish(words, arr, scale, 0.0)

    def _rapid_for(self, model_name: str):
        """The RapidOCR pipeline for ``model_name``.

        Only **one** pipeline is kept in memory: a script model such as
        Devanagari swaps the *recognizer* in under the lock instead of loading a
        second detector/classifier (a full second pipeline used to get the
        worker OOM-killed on a 2 GB box).

        Returns either the shared ``RapidOCR`` object (english) or a bare
        ``TextRecognizer`` (script models).
        """
        if model_name == "english" or not (self.rapid_models or {}).get(model_name):
            with self._lock:
                if "english" not in self._rapids:
                    avail = mem_available_mb()
                    if 0 <= avail < self.MIN_FREE_MB:
                        raise RuntimeError(
                            "Only %.0f MB of free memory; the RapidOCR ONNX models "
                            "need ~%d MB and this box is too small for them right now. "
                            "Use the Tesseract engine (it reads Hindi + English with "
                            "the two-pass merge), or close other documents."
                            % (avail, self.MIN_FREE_MB))
                    from rapidocr_onnxruntime import RapidOCR      # type: ignore
                    self._rapids["english"] = RapidOCR()
                    self.last_error = None
                return self._rapids["english"]
        with self._lock:
            if model_name in self._recs:
                return self._recs[model_name]
        path = self.rapid_models[model_name]
        keys = None
        for cand in (model_name + "_dict.txt", model_name + "_keys.txt",
                     "devanagari_dict.txt" if model_name == "devanagari" else ""):
            if cand and os.path.exists(os.path.join(MODEL_DIR, cand)):
                keys = os.path.join(MODEL_DIR, cand)
                break
        rec = self._script_recognizer(path, keys) if keys else None
        if rec is None:
            return self._rapid_for("english")
        with self._lock:
            self._recs[model_name] = rec
        return rec

    def release(self) -> bool:
        """Drop the RapidOCR ONNX sessions (they are the memory hogs).

        Called when a job finishes and automatically when free memory runs low,
        so a long session cannot end up OOM-killed on a small box.
        """
        import gc
        with self._lock:
            had = bool(self._rapids or self._recs)
            self._rapids.clear()
            self._recs.clear()
        if had:
            gc.collect()
        return had

    def _rapid_call(self, arr_bgr, model_name: str):
        """Run the shared pipeline, swapping the recognizer in for scripts."""
        try:
            base = self._rapid_for("english")
        except Exception as exc:
            self.last_error = str(exc)
            return []
        if base is None:
            return []
        rec = None
        if model_name != "english":
            r = self._rapid_for(model_name)
            if r is not None and r is not base:
                rec = r
        try:
            with self._lock:
                prev = getattr(base, "text_recognizer", None)
                if rec is not None:
                    base.text_recognizer = rec
                try:
                    result, _elapse = base(arr_bgr)
                finally:
                    if rec is not None and prev is not None:
                        base.text_recognizer = prev
            return result
        except Exception as exc:
            self.last_error = str(exc)
            return []

    @staticmethod
    def _script_recognizer(model_path: str, keys_path: str):
        """A CTCLabelDecode-based recognizer for an external ONNX rec model.

        ``rapidocr-onnxruntime`` can only read an external character dictionary
        from its own YAML config, so we build the recognizer ourselves
        (otherwise a model without embedded metadata — every PaddleOCR mobile
        rec model — fails with 'character_dict_path should not be None').
        """
        cfg = {"use_cuda": False, "model_path": model_path, "keys_path": keys_path,
               "rec_img_shape": [3, 48, 320], "rec_batch_num": 6,
               "module_name": "ch_ppocr_v3_rec", "class_name": "TextRecognizer"}
        for mod in ("rapidocr_onnxruntime.ch_ppocr_v3_rec.text_recognize",
                    "rapidocr_onnxruntime.ch_ppocr_v4_rec.text_recognize",
                    "rapidocr_onnxruntime.ch_ppocr_v2_rec.text_recognize"):
            try:
                import importlib
                cls = getattr(importlib.import_module(mod), "TextRecognizer")
                return cls(cfg)
            except Exception:
                continue
        return None

    def _rapid_finish(self):
        """Give the ONNX models back when the box is getting tight."""
        avail = mem_available_mb()
        if 0 <= avail < self.KEEP_FREE_MB:
            self.release()

    def _rapid_once(self, arr_bgr, model_name: str) -> list:
        result = self._rapid_call(arr_bgr, model_name)
        out = []
        for item in (result or []):
            try:
                box, txt, conf = item[0], item[1], float(item[2])
            except Exception:
                continue
            txt = (txt or "").strip()
            if not txt:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            out.append({"text": txt, "conf": conf * 100.0 if conf <= 1.0 else conf,
                        "bbox": [min(xs), min(ys), max(xs), max(ys)]})
        return out

    def _run_rapid(self, img, info: dict) -> list:
        img, scale = self._prep(img)
        arr = np.asarray(img.convert("RGB"))
        bgr = arr[:, :, ::-1].copy()
        codes = info["usable"] if not info["auto"] else []
        if info["auto"]:
            codes = [c for c in ("hi", "en") if self.supported(c)]
        models = []
        for c in codes:
            m = LANG_INFO.get(c, {}).get("rapid")
            if m and m in (self.rapid_models or {}) and m not in models:
                models.append(m)
        if not models:
            models = ["english"] if "english" in (self.rapid_models or {}) else []
        if not models:
            return []
        if len(models) == 1:
            words = self._rapid_once(bgr, models[0])
        else:
            readings = [(m, self._rapid_once(bgr, m)) for m in models]
            # the specialist (non-English) reading is the "primary" one: it is
            # the model that actually recognises the complex script.
            specialist = [(m, w) for m, w in readings if m != "english" and w]
            general = [w for m, w in readings if m == "english"]
            if specialist:
                words = specialist[0][1]
                for _m, w in specialist[1:]:
                    words = merge_word_lists(words, w)
                if general:
                    words = merge_word_lists(words, general[0])
            else:
                words = general[0] if general else []
        self._rapid_finish()
        return self._finish(words, arr, scale, 0.0)

    # -- easyocr ----------------------------------------------------------- #
    def _run_easy(self, img, info: dict) -> list:
        img, scale = self._prep(img)
        arr = np.asarray(img.convert("RGB"))
        want = info["usable"] or ["en"]
        try:
            langs = [c for c in want if c in ("en", "hi")] or ["en"]
            if self._easy is None or getattr(self._easy, "_ppe_langs", None) != langs:
                import easyocr                                # type: ignore
                with self._lock:
                    self._easy = easyocr.Reader(langs, gpu=False, verbose=False)
                    try:
                        self._easy._ppe_langs = langs
                    except Exception:
                        pass
            with self._lock:
                res = self._easy.readtext(arr)
        except Exception:
            return []
        out = []
        for box, txt, conf in res:
            txt = (txt or "").strip()
            if not txt:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            out.append({"text": txt, "conf": float(conf) * 100.0,
                        "bbox": [min(xs), min(ys), max(xs), max(ys)]})
        return self._finish(out, arr, scale, 0.0)

    # ------------------------------------------------------------- convenience
    def ocr_page_image(self, img, zoom: float, offset=(0.0, 0.0), langs=None,
                       backend=None, merge: bool = True) -> list:
        """OCR + convert pixel coordinates back to PDF points."""
        words = self.run_image(img, langs=langs, backend=backend, merge=merge)
        ox, oy = offset
        for w in words:
            w["bbox"] = [ox + w["bbox"][0] / zoom, oy + w["bbox"][1] / zoom,
                         ox + w["bbox"][2] / zoom, oy + w["bbox"][3] / zoom]
        return words

    # alias kept for older callers
    def ocr_image(self, img, langs=None, backend=None, merge: bool = True) -> list:
        return self.run_image(img, langs=langs, backend=backend, merge=merge)


def lines_of(words: list) -> list:
    """Public helper for the API / UI (OCR text grouped by visual line)."""
    return group_lines(words)


# singleton
ENGINE = OcrEngine()
