# ⚡ PDF Power Editor 2.0

Edit **any** PDF in its original layout — digital *and* scanned — then export the same
document as an **exact-layout DOCX**, all from one Flask app with multi-user accounts.

```
python3 -m pip install -r requirements.txt
python3 app.py                      →  http://localhost:8000
```

Default admin: **kgopalsahani8@gmail.com** / **Raam@7565**
*(seeded on first run — change the password immediately: ⋯ → Admin → 🔑)*

Run `python3 tools/doctor.py` any time to check your environment.

---

## Table of contents
1. [What's new vs. the first version](#1-whats-new-vs-the-first-version)
2. [Install](#2-install)
3. [Fixes you asked for: replace, move, adjust, edit, fit, DOCX, iopaint](#3-the-requested-fixes)
   * **[3.5 Hindi / multi-language (हिन्दी mechanism)](#35-hindi--multi-language-hindi-)** ⬅ Hindi + OCR together
4. [Feature tour](#4-feature-tour)
5. [Keyboard & touch](#5-keyboard--touch)
6. [Admin panel](#6-admin-panel)
7. [HTTP API](#7-http-api)
8. [Deployment (Windows / Linux / Android)](#8-deployment)
9. [Troubleshooting](#9-troubleshooting)
10. [Project layout](#10-project-layout)

---

## 1. What's new vs. the first version

| Area | v1 | v2 |
|---|---|---|
| **Search** | `page.search_for()` — failed on spaces runs, curly quotes, ligatures, hyphenated line breaks, multi‑run hits | custom **character‑stream matcher** (`core/matcher.py`) — handles all of those, plus regex / whole‑word / case / “a - b” ≈ “a b”, and the same engine drives the OCR layer |
| **Replace** | padded redaction boxes swallowed the glyphs **next to** the match; long replacements ran past the margin or were shrunk to 5 pt | glyph‑precise redaction + **line re‑flow**: the line tail shifts right, the font is only reduced as much as necessary, and a fast pre‑filter skips pages that cannot contain the match |
| **Fonts** | everything became Helvetica; non‑Latin text became `?` | `FontPool` re‑uses the PDF's **own embedded font**, else the matching **base‑14** font for Latin text, else a script‑aware system font (Nirmala/Mangal/Noto/DejaVu, CJK, Arabic, Indic…) — `core/textutil.py` |
| **OCR** | Tesseract only (dark‑side dependency), pure‑Python pixel loops (unusable on 300 pages) | pluggable engine: **Tesseract → RapidOCR (onnxruntime) → EasyOCR**; style detection vectorised with numpy; per‑page progress jobs; **line re‑flow** so OCR replacements push the rest of the line instead of overlapping |
| **Editing** | retype one span | edit span, replace region, **add/move/resize/rotate/duplicate/delete** text, images, icons and stamps; shapes, arrows, freehand ink, annotations |
| **New tools** | – | **icon library** (30 vector icons), images, stamps, highlights, notes, free text, erase tools, **inpainting**, **scan enhancement**, page operations, undo/redo, autosave, DOCX export, responsive UI |
| **UX** | desktop only | responsive layout (desktop / tablet / **Android**), touch pan + pinch zoom, drag‑and‑drop, clipboard paste, keyboard shortcuts, progress bars for long jobs |
| **Languages** | Latin‑1 only — Hindi/Arabic/CJK text became `?`; OCR was English‑only | full **Hindi / Devanagari mechanism**: text shaping (correct conjuncts), searchable Hindi text layer, Hindi OCR that runs **together with English** (`hin+eng`, or two RapidOCR models merged line‑by‑line), Deva‑digit folding, complex‑script fonts in DOCX — see §3.5 |

## 2. Install

### Option A — pip only (works everywhere, incl. Windows & Android/Termux)
```bash
pip install flask pymupdf pillow numpy opencv-python-headless python-docx lxml rapidocr-onnxruntime
python3 app.py
```
RapidOCR ships its own ONNX models → **OCR works with no system packages**.

### Option B — with Tesseract (also supported, auto-detected)
```
G:\tesseract\tesseract.exe                  Windows (auto-detected)
C:\Program Files\Tesseract-OCR\tesseract.exe
~/tess-local/usr/bin/tesseract              the original bundled build
/usr/bin/tesseract, Termux, PATH …          Linux/Android
```
`pip install pytesseract` — the binary is found automatically; Tesseract is preferred
over RapidOCR when present.

### Hindi / Devanagari — already included
The repository ships everything Hindi needs, **no system packages required**:

| what | where | why |
|---|---|---|
| Tesseract 5.5.3 (static, rootless) | `.tessenv/bin/tesseract` | `hin` + `eng` language packs in `.tessenv/share/tessdata/` |
| Devanagari text-recognition model | `models/devanagari_rec.onnx` (+ `devanagari_dict.txt`) | PP-OCRv5 mobile rec, used by the RapidOCR backend (reads Devanagari **and** Latin/digits in one pass) |
| Devanagari fonts | `fonts/NotoSansDevanagari-*.ttf`, `NotoSerifDevanagari-Regular.ttf` | writing/editing Hindi — a real shaper is used, so conjuncts and matras are correct |
| Shaping engine | `core/textutil.py :: write_shaped_text()` | HarfBuzz via PyMuPDF HTML boxes + an invisible exact-Unicode text layer |

Drop **more** Indic fonts into `fonts/` (`NotoSansBengali-Regular.ttf`,
`NotoSansTamil-Regular.ttf`, …) and more `models/<script>_rec.onnx` models into
`models/` — the engine picks them up automatically (`tools/doctor.py` lists them).

### Optional: AI inpainting (`iopaint`)
```bash
pip install iopaint
iopaint run --model=lama --help      # first run downloads the LaMa model (~200 MB)
```
* With **iopaint** the app removes objects/signatures/stamps and rebuilds the
  background with LaMa quality.
* Without it, the app still works — it uses the built-in **OpenCV** inpainting
  (Navier‑Stokes + Telea + seam feathering), which is excellent on scans and
  documents.
* Note: iopaint currently pins an old Pillow that has no wheel for Python 3.13 —
  use Python 3.10–3.12 for iopaint, or skip it.

## 3. The requested fixes

### 3.1 “Fix replace issue” — what was wrong and what it does now
* **Neighbours are never touched.** Redaction rectangles are built per matched
  character and shrunk by up to 0.45 pt so a neighbouring glyph, even in the same
  text span, survives. Verified by test: `Falcon-2024 and FalconX` → replacing
  `Falcon` leaves `X` alone.
* **Long replacements fit.** The engine measures the replacement with the actual
  font, knows the space up to the next span on that line, and:
  * *surgical mode* – writes only inside the free space (when it fits), or
  * *re‑flow mode* – clears from the match to the end of the line and rewrites the
    whole tail at the **original font size**; only if the tail still exceeds the
    page margin is the size reduced (and you are warned how much).
  Choose `Auto / Surgical / Re-flow` in the Find dialog.
* **OCR text doubles no more.** If a page has a text layer *and* OCR, matches that
  appear in both are written once (text layer) and the pixel copy is simply erased.
* **Big documents.** Whole‑document replace runs as a **background job** with a live
  progress bar; 300 pages with ~4 800 replacements take ~50 s, a search takes ~2 s.
* Extras: whole‑word, match‑case, regex, keep‑ALL‑CAPS, keep‑“a - b ≈ a b”,
  de‑hyphenate line breaks, size multiplier, skip specific matches, undo.

### 3.2 Move & adjust (text, images, icons, stamps)
* **Move mode** → click any object, drag to move; blue **handles** resize it
  (Shift = free, default keeps the aspect for images/icons).
* Text spans are captured → erased glyph‑precisely → re‑typed at the new spot
  (you can also edit the words while moving).
* Editor‑created objects (icons, stamps, images, added text) are tracked in a
  sidecar JSON, so they stay selectable/movable across restarts.
* Rotate icons/stamps/images while moving (`rotate` field, ±15° steps in the UI).

### 3.3 Edit features
Retype any span (fonts/size/colour preserved), **block replace** by dragging a box,
add text (point or auto‑shrinking box), add icons/images/stamps, shapes
(rect/ellipse/line/arrow), freehand **ink**, annotations (highlight, underline,
strike‑out, squiggly, free text, sticky note), erase tools and inpainting —
plus **undo/redo** (25 steps) and autosave.

### 3.4 “Automatically fit desktop and Android”
* Responsive CSS with three breakpoints (≤900 px collapses the side panel into a
  drawer, ≥560 px enlarges touch targets), `100dvh` layout, safe‑area friendly.
* Touch: one‑finger pan, two‑finger pinch‑zoom, drag‑select, drag‑move, long tap =
  click; the page is rendered server‑side at the exact zoom you ask for.
* Buttons auto‑fit to the screen; the toolbar scrolls horizontally on phones.
* Upload directly from the Android file picker, camera‑scan PDFs included.

### 3.5 “Same exact format and style in DOCX”
`core/docx_export.py` writes **absolutely positioned** Word objects anchored to the
page (`<wp:anchor relativeFrom="page">`) inside a single zero‑height paragraph per
page, with the section set to the PDF's exact page size and zero margins:

| PDF element | DOCX result |
|---|---|
| text lines | one floating text box per visual line, **per‑span runs** with font family, size, bold, italic, underline, superscript and colour |
| images | floating pictures at the original rectangle |
| tables | floating `w:tbl` with real borders + column widths from the detected grid |
| rules / lines | thin filled boxes (or skip with “include rules/lines” off) |
| scanned pages | the page as a full‑page picture, or the OCR text as real text boxes |
| flow mode | normal editable paragraphs in reading order (one per line) |

Small documents download instantly; big ones run as a job. Choose pages, or export
everything.

### 3.5 Hindi / multi-language (हिन्दी mechanism)

**Typing, replacing and adding Hindi in a PDF.** A PDF has no notion of
"shaping": `insert_text("हिन्दी")` draws the raw code points, which is why the
first version (and most simple editors) produced `हिन ् दी`. This build writes
Indic text through a **real text shaper**:

* `core/textutil.py::write_shaped_text()` renders through PyMuPDF's HTML box
  (HarfBuzz) with the bundled Noto Devanagari font, and then lays an
  **invisible, exact-Unicode copy** underneath — the same trick a scanned PDF
  uses for its OCR layer. Result: correct conjuncts *and* a text layer that
  search / copy / DOCX export can read (the shaped glyph run alone round-trips
  as `हȠ õदी`).
* `needs_shaping()` decides per string, so Latin edits keep the old, fast path.
* Every write path is covered: **Replace**, **Edit span**, **Box replace**,
  **Add text** (point + auto-fit box), stamps, OCR-layer rewrites.
* Rendered size is measured with the shaper (`shaped_width`), so
  shrink-to-fit never leaves the replacement overlapping its neighbours.

**Reading Hindi out of scans — together with English.** Two independent ways,
both working on *mixed* pages in one pass:

| backend | how it handles a mixed page |
|---|---|
| **Tesseract** (default when `.tessenv`/a system binary is present) | one pass with `-l hin+eng` (Hindi first) — the engine decides per word; digits and Latin stay Latin |
| **RapidOCR** (pip-only, offline) | runs the English model **and** the bundled Devanagari model over the same page and merges them line by line (`merge_word_lists`) — each line keeps the reading of the script that dominates it, genuinely mixed lines are merged word by word |

Pick language + engine in the **🔤 OCR** dialog (or `lang`/`backend` in the API):

```
lang:    auto | hin+eng | hi | mr | sa | bn | gu | pa | ta | te | kn | ml | ur | ar
backend: auto | tesseract | rapidocr | easyocr
```

**OCR quality work that came with it**

* fold rule: **Devanagari digits ०-९ fold to ASCII** for search, so `110001`
  finds `११०००१` (and `।` behaves like `.`);
* combining marks (matras, virama, ZWJ/ZWNJ) now count as word characters, so
  whole-word search works in Hindi instead of matching per glyph;
* every character of a **grapheme cluster** shares one box → a surgical
  replacement can no longer leave a matra behind;
* low-resolution scans are up-scaled before recognition (boxes scaled back);
* NFC normalisation + junk filtering (a confidence floor that still keeps
  `1,250.00`, `110001`, `₹450` — numbers used to be filtered away and silently
  broke invoice search);
* second pass with `--psm 6` when a page reads empty;
* `GET /api/<id>/ocr/text/<page>` returns the OCR reading grouped into visual
  lines with the script of each line.

**DOCX + Hindi:** runs carrying Devanagari get `w:cs`/`w:eastAsia` = *Nirmala UI*
(plus `w:szCs`), so Word/LibreOffice render them instead of showing boxes.

**Everything is verified end-to-end** by `tools/test_hindi.py` (41 checks:
rendering, search, replace, digits, OCR with both backends, DOCX) and the
Hindi round-trip inside `tools/doctor.py`.

### 3.6 iopaint
See “Optional: AI inpainting”. Erase dialog → **Inpaint (rebuild background)**; the
engine used is reported in the dialog and in `/api/capabilities`. Enhancement
(`deskew`, `flatten`, `denoise`, `contrast`, `sharpen`, `binarize`, `despeckle`,
`white_balance`, `grayscale`, `upscale`, `invert`) is pure OpenCV/numpy and always
available.

## 4. Feature tour

**Find & Replace** — the fixed engine described above; results list with context and
click‑to‑jump (with a yellow pulse on the page).

**Edit** – click text → dialog (text, size, B/I/U, colour, family, scale). The
“font: keep” default reuses the original typeface.

**Box** – drag a rectangle → multi‑line block replace; the box may grow downward to
fit the new text.

**Move** – select + drag + resize handles; ✥.

**Select** – inspect everything under the cursor (used by Move/Crop).

**➕ Text / 😀 Icon / 🖼 Image / 🏵 Stamp / ◇ Shape / ✍ Ink / 🖍 Mark / 🧽 Erase / ✨ Enhance**

* Icons are drawn as **vectors** (crisp at any zoom), 30 of them: ticks, crosses,
  arrows, star, flag, pin, lock, bulb, hand, signature, move, warnings…
* Stamps: boxed text (APPROVED/PAID/DRAFT…), colour, border width, rotation.
* Erase modes: `white-out`, `inpaint`, `text only`, `image only`, `hard remove`,
  `black redaction`.
* Enhance: run on one page, a range or the whole document as a progress job; when a
  page is one big scan the **embedded image itself** is upgraded (text layer kept).

**🔤 OCR** — this page, a range (`6-23, 45, 3`), or every page that needs it. The
dialog picks the **language** (`Auto — Hindi + English`, Hindi, Marathi, Sanskrit,
Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi, Urdu, Arabic …) and
the **engine** (Auto / Tesseract / RapidOCR+Devanagari). Words carry detected
colour/background/bold, so replacements blend into the scan; the reading is grouped
into visual lines (`GET /api/<id>/ocr/text/<page>`).

**Go** — page jump, word jump, and a list of your documents (open/delete).

**📄 Page** — rotate, duplicate, insert blank, delete, move, crop / reset crop,
merge another PDF, extract pages to a new PDF, watermark, page numbers, flatten
(rasterise + JPEG) to shrink files, compress on download.

**📝 DOCX** — as described above.

**More (⋯)** — save, download PDF, revert to the uploaded original, close file
(frees a quota slot), system info.

## 5. Keyboard & touch

| Keys | Action |
|---|---|
| ← → / PgUp PgDn | previous / next page |
| `+` `-` `0` | zoom in / out / fit |
| Ctrl+F | find & replace |
| Ctrl+S | save |
| Ctrl+Z / Ctrl+Y | undo / redo |
| Esc | cancel the armed tool / close dialogs |
| Ctrl+Enter (in dialog) | apply |
| Touch | 1 finger = pan / select · 2 fingers = pinch zoom · drag = move/box |

## 6. Admin panel

`/admin` (admins only): user KPIs, approve / block / delete users, per‑user **PDF
quota** (`-1` = unlimited) and upload limit, password reset, usage reset (deletes
their PDFs and frees slots), invite codes (instant approval), documents table with
download/delete, audit log, and maintenance (close open documents, clear autosaves
and export cache).

New sign‑ups land in `pending` until approved — or use an invite code to become
active instantly. Every action is written to the audit log.

## 7. HTTP API

All endpoints require a session cookie (`/login`), except `/api/health` and
`/api/capabilities`.

**Multi-language parameters.** `lang` accepts `auto` (Hindi + English), a
Tesseract‑style list (`hin+eng`, `mar+eng`), a code (`hi`, `ta`, `ur`, `ar` …) or a
JSON array (`["hi","en"]`). `backend` accepts `auto | tesseract | rapidocr |
easyocr`. Both are remembered per document, so a background replace job keeps the
same settings.

```
GET    /api/me                            account, quota, documents
GET    /api/capabilities                  OCR / inpainting engines, fonts, icons,
                                          ocr_langs + ocr_backends (language pickers)
POST   /api/upload                        multipart "file"
GET    /api/<doc>/info                    pages, size, OCR status, undo/redo
POST   /api/<doc>/save | /revert
GET    /api/<doc>/download?format=pdf|docx[&token=…]
DELETE /api/<doc>
GET    /api/<doc>/page/<n>/render?zoom=   PNG/JPEG of the page
GET    /api/<doc>/page/<n>/layers         spans, OCR words, images, objects, flags
GET    /api/<doc>/search?q=&case=&whole=&regex=&ocr=&text=&from_page=&to_page=
POST   /api/<doc>/replace                 {find,replace,scope,page,pages,mode,case,…}
POST   /api/<doc>/ocr/start               {pages,force,lang:"hin+eng",backend:"tesseract"}
POST   /api/<doc>/ocr/page/<n>            {lang,backend} — one page now
GET    /api/<doc>/ocr/text/<n>            OCR reading grouped into lines + script
GET    /api/<doc>/ocr/status              progress, words, lang, backend, engines
POST   /api/<doc>/edit_span               {page,bbox,text,kind: text|ocr, size,…}
POST   /api/<doc>/replace_region          {page,rect,text,…}
POST   /api/<doc>/move                    {page,uid|bbox,rect|dx,dy,rotate}
POST   /api/<doc>/add_text | add_icon | add_image | add_stamp | shape | ink | annotate
POST   /api/<doc>/erase                   {page,rect,mode: white|inpaint|text|image|remove|black}
POST   /api/<doc>/enhance                 {ops:[…],params,scope,page,pages} → job
POST   /api/<doc>/inpaint                 {page,rect}
POST   /api/<doc>/page_op                 {op: rotate|delete|insert_blank|duplicate|move|
                                            crop|crop_reset|scale|merge|watermark|
                                            page_numbers|flatten, …}
POST   /api/<doc>/extract | /merge        extract pages / merge a PDF
POST   /api/<doc>/undo | /redo
POST   /api/<doc>/ocr/start|page/<n>      OCR a job / one page
GET    /api/<doc>/ocr/status
GET    /api/<doc>/text?page=&ocr=
POST   /api/<doc>/export/docx[/sync]      exact-layout DOCX
GET    /api/jobs/<id> | POST /api/jobs/<id>/cancel
GET    /api/admin/overview                users, documents, invites, audit, system
POST   /api/admin/user/<id>/status|quota|password|reset|note
DELETE /api/admin/user/<id> | /api/admin/document/<doc_id>
GET|POST|DELETE /api/admin/invites
POST   /api/admin/maintenance             {action: close_docs|clear_exports|cleanup_autosaves}
```

## 8. Deployment

```bash
# development / LAN
python3 app.py                       # 0.0.0.0:8000, PORT=8000 to change

# production (Windows)
pip install waitress
waitress-serve --listen=0.0.0.0:8000 app:app

# production (Linux/macOS)
pip install gunicorn
gunicorn -w 2 -k gthread --threads 8 -b 0.0.0.0:8000 app:app
```

Environment variables: `PORT`, `PPE_DATA` (data dir), `PPE_MAX_UPLOAD_MB`,
`PPE_OCR_DPI`, `PPE_DEFAULT_QUOTA`, `PPE_ADMIN_EMAIL`, `PPE_ADMIN_PASSWORD`,
`PPE_AUTOSAVE_SECONDS`, `PPE_MAX_RESULTS`, `TESSERACT_CMD`, `TESSDATA_PREFIX`.

Data lives next to the app: `pdf_editor.db` (SQLite), `user_files/` (PDFs +
`.original.pdf` + `.autosave.pdf` + `.ppe.json`), `exports/`, `.secret_key`.
Back up those four things and you have backed up everything.

Concurrency: open documents are kept in memory with a per‑document lock; heavy work
(OCR, DOCX, batch enhance/replace) runs in threads with progress jobs. For a shared
server keep `-w 1`–`2` workers with threads (each worker keeps its own document pool).

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| “No OCR engine available” | `pip install rapidocr-onnxruntime` (or install Tesseract + `pip install pytesseract`, then check `python3 tools/doctor.py`) |
| OCR is slow | lower OCR DPI in the dialog (150–200 is fine), OCR a page range instead of everything |
| Scanned text looks doubled after replace | switch the erase mode to **Inpaint** and re‑run; or untick “text layer” so only the OCR layer is edited |
| Replacement is too small | the line was full — use `Re-flow` mode, or tick `size ×` > 1 |
| Non‑Latin text shows `?` | no font covers it — the app ships Devanagari in `fonts/`; for other scripts drop a Noto TTF there (or install Nirmala/Mangal) and restart |
| Hindi comes out as `हिन ् दी` / boxes | PyMuPDF is older than 1.23.5 (no shaper) — `pip install -U pymupdf`; check with `python3 tools/doctor.py` |
| Hindi scan is not recognised | the language/engine pickers were left on a Latin‑only setting — choose **Auto — Hindi + English** (or `hin+eng`); `tools/doctor.py` shows which packs/models are available |
| Hindi OCR needed but `hin` is missing | drop `hin.traineddata` from `tessdata_fast` into `.tessenv/share/tessdata/`, **or** switch the engine to **RapidOCR** (uses the bundled `models/devanagari_rec.onnx`) |
| Hindi search finds nothing in a scan | run OCR on that page first (§3.5) — search covers the text layer *and* the OCR layer |
| Replacing Hindi text shrinks it | the line really is full: use **Re-flow** or a bigger box; the shaper now measures the true width, so this happens far less than with Latin-only heuristics |
| Other Indic scripts (Bengali/Tamil/…) | add `NotoSans<Script>-Regular.ttf` to `fonts/`; Tesseract packs (`ben`, `tam`, …) can be added to `.tessenv/share/tessdata/` the same way |
| A big upload fails | raise `PPE_MAX_UPLOAD_MB` (and the per‑user limit in the admin panel) |
| Undo doesn't go back far enough | it keeps the last 25 operations (page‑level; whole‑document for page ops) |
| iopaint won't install | Python 3.13 has no compatible Pillow wheel — use Python ≤3.12, or work with OpenCV inpainting |

## 10. Project layout

```
pdf_power_editor/
├── app.py                     Flask app + REST API + admin API
├── requirements.txt
├── core/
│   ├── matcher.py             character-stream find engine (text + OCR layers)
│   ├── editing.py             replace / edit / move / icons / shapes / erase / pages / undo
│   ├── textutil.py            fonts (embedded, base-14, Unicode), colours, FontPool
│   ├── ocr_engine.py          Tesseract / RapidOCR / EasyOCR + style detection
│   ├── enhance.py             enhancement + inpainting (iopaint, OpenCV)
│   ├── docx_export.py         exact-layout DOCX writer
│   ├── db.py                  SQLite users/sessions/documents/invites/audit
│   └── store.py               open documents, quota, autosave, background jobs
├── templates/                 index (editor), login, signup, pending, admin
├── fonts/                     bundled Noto fonts (Devanagari; drop more here)
├── models/                    devanagari_rec.onnx + devanagari_dict.txt (PP-OCRv5)
├── .tessenv/                  rootless Tesseract 5.5.3 + hin/eng packs (optional)
├── tools/
│   ├── doctor.py              environment self-check (incl. Hindi round-trip)
│   ├── selftest.py            31-check end-to-end API test (Latin)
│   └── test_hindi.py          41-check Hindi/multi-language end-to-end test
└── user_files/  exports/      data (created at runtime)
```

---

### Migration from v1
Nothing to migrate: v1's `pdf_editor.db` users are **not** reused (different schema),
so create accounts again or keep using the seeded admin. Your PDFs are untouched.
The default admin password is the one from your original script —
**change it right after the first login**.
