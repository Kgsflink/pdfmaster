#!/usr/bin/env python3
"""
Self-check / doctor — run this first if something does not work:

    python3 tools/doctor.py            # from the project root
    python3 tools/doctor.py --fix      # also prints the pip command to fix issues
"""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OK, WARN, BAD = "✅", "⚠️ ", "❌"
issues: list = []


def line(sym, title, detail=""):
    print(f"{sym} {title}" + (f"  — {detail}" if detail else ""))


def check_import(mod, pip_name=None, required=True):
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "")
        line(OK, f"{mod}", ver)
        return m
    except Exception as exc:
        sym = BAD if required else WARN
        issues.append((mod, pip_name or mod, required))
        line(sym, f"{mod} missing", str(exc)[:90])
        return None


def main():
    print("=" * 74)
    print(" PDF Power Editor — environment check")
    print("=" * 74)
    print(f"Python {sys.version.split()[0]}  ({sys.platform})")
    print("-" * 74)

    fitz = check_import("pymupdf")
    if fitz:
        line(OK, "PyMuPDF version", fitz.__version__)
    check_import("flask")
    check_import("PIL", "pillow")
    check_import("numpy")
    check_import("cv2", "opencv-python-headless", required=False) or line(
        WARN, "OpenCV not installed", "inpainting/deskew/enhancement will be limited")
    check_import("docx", "python-docx")
    check_import("lxml")

    print("-" * 74)
    # ---------------------------------------------------------------- language
    # (Hindi / Devanagari: bundled font + shaping engine)
    try:
        from core import textutil
        dev = [p for p in textutil.script_paths("devanagari") if os.path.exists(p)]
        line(OK if dev else WARN, "Devanagari font",
             os.path.basename(dev[0]) if dev else "no Devanagari font found (add fonts/*.ttf)")
        fonts = [os.path.basename(p) for p in textutil.local_font_files()]
        line(OK, "App fonts folder", f"{textutil.LOCAL_FONT_DIR} ({len(fonts)} file(s))")
        try:
            fname = next(iter(textutil.grapheme_clusters("हिन्दी")), "")
            html_ok = hasattr(fitz.Page, "insert_htmlbox") if fitz else False
            line(OK if html_ok else WARN, "Text shaping",
                 "HarfBuzz via insert_htmlbox" if html_ok else
                 "PyMuPDF too old — Hindi would not be shaped (need >= 1.23.5)")
        except Exception as exc:
            line(WARN, "Shaping check failed", str(exc)[:80])
        if dev:
            d = fitz.open()
            pg = d.new_page()
            res = textutil.write_shaped_text(pg, 40, 80, "नमस्ते कुल राशि 1,250", dev[0], 14)
            d.close()
            line(OK if res.get("text_layer") else WARN, "Searchable Hindi text layer",
                 "invisible overlay written" if res.get("text_layer") else "not available")
    except Exception as exc:
        line(BAD, "text utilities failed", str(exc)[:120])

    print("-" * 74)
    # ---------------------------------------------------------------- OCR
    tess = shutil.which("tesseract")
    for cand in (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              ".tessenv", "bin", "tesseract"),
                 os.path.expanduser("~/tess-local/usr/bin/tesseract"),
                 r"G:\tesseract\tesseract.exe", r"G:\tesseract\bin\tesseract.exe",
                 r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(cand):
            tess = tess or cand
            break
    line(OK if tess else WARN, "Tesseract binary", tess or "not found (optional)")
    try:
        from core.ocr_engine import ENGINE, MODEL_DIR
        if ENGINE.available:
            line(OK, "OCR engine", f"{ENGINE.name} — {ENGINE.detail}")
        else:
            issues.append(("rapidocr-onnxruntime", "rapidocr-onnxruntime", True))
            line(BAD, "No OCR engine", "pip install rapidocr-onnxruntime")
        langs = [l["code"] for l in ENGINE.lang_status() if l["ok"]]
        hindi_ok = "hi" in langs
        line(OK if hindi_ok else WARN, "OCR languages",
             f"{len(langs)} available: {', '.join(langs)}" +
             ("" if hindi_ok else "   (Hindi needs hin.traineddata or the Devanagari model)"))
        if ENGINE.tess_langs:
            line(OK, "Tesseract packs", ", ".join(ENGINE.tess_langs))
        if ENGINE.rapid_ok:
            line(OK, "RapidOCR models",
                 ", ".join(sorted(ENGINE.rapid_models)) + f"   ({MODEL_DIR})")
        mixed = ENGINE.supported("hi") and ENGINE.supported("en")
        line(OK if mixed else WARN, "Hindi + English together",
             "one pass (tesseract -l hin+eng)" if mixed else "install a Hindi pack")
    except Exception as exc:
        line(BAD, "OCR engine import failed", str(exc)[:120])

    # ------------------------------------------------------------ inpainting
    try:
        from core.enhance import INPAINTER, engine_report
        rep = engine_report()
        if rep["inpaint"] != "none":
            line(OK, "Inpainting engine", f"{rep['inpaint']} — {rep['inpaint_detail']}")
        else:
            line(WARN, "No inpainting engine", "pip install iopaint (better) or opencv")
        if rep["opencv"]:
            line(OK, "OpenCV", rep["cv2_version"])
    except Exception as exc:
        line(BAD, "enhance module failed", str(exc)[:120])

    # -------------------------------------------------------------- app boot
    print("-" * 74)
    try:
        import app                                              # noqa: F401
        line(OK, "app.py imports and boots")
        line(OK, "Database", app.DB_PATH)
        line(OK, "Upload folder", app.UPLOAD_DIR)
        line(OK, "Admin account", app.ADMIN_EMAIL)
    except Exception as exc:
        import traceback
        line(BAD, "app.py could not start", str(exc)[:200])
        traceback.print_exc()

    # --------------------------------------------------------- write a test PDF
    if fitz:
        try:
            doc = fitz.open()
            p = doc.new_page(width=595, height=842)
            p.insert_text((72, 100), "Round-trip test: Falcon-2024", fontname="helv", fontsize=12)
            tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_selftest.pdf")
            doc.save(tmp)
            doc.close()
            from core import matcher                                          # noqa
            d2 = fitz.open(tmp)
            chars = matcher.page_chars(d2[0])
            hits = matcher.find_matches(chars, "falcon")
            d2.close()
            os.remove(tmp)
            line(OK if hits else BAD, "Search engine self-test",
                 f"{len(hits)} hit(s) for 'falcon'")
            # Hindi round-trip: write -> text layer -> search
            try:
                from core import textutil as _tu
                dev = [p for p in _tu.script_paths("devanagari") if os.path.exists(p)]
                if dev:
                    d3 = fitz.open()
                    pg = d3.new_page(width=595, height=842)
                    _tu.write_shaped_text(pg, 60, 120, "श्री गोपाल साहनी — कुल राशि ११०००१",
                                          dev[0], 15)
                    d3.save(tmp)
                    d3.close()
                    d4 = fitz.open(tmp)
                    hits2 = matcher.find_matches(matcher.page_chars(d4[0]), "कुल राशि")
                    hits3 = matcher.find_matches(matcher.page_chars(d4[0]), "110001")
                    d4.close()
                    os.remove(tmp)
                    line(OK if (hits2 and hits3) else BAD, "Hindi round-trip self-test",
                         f"{len(hits2)} hit(s) for 'कुल राशि', {len(hits3)} for "
                         f"'110001' (Devanagari digits fold to ASCII)")
            except Exception as exc:
                line(WARN, "Hindi round-trip self-test skipped", str(exc)[:100])
        except Exception as exc:
            line(BAD, "Self-test failed", str(exc)[:120])

    print("-" * 74)
    if issues:
        print("Fix the missing pieces with:")
        pkgs = sorted({p for _m, p, _r in issues})
        print("   pip install " + " ".join(pkgs))
    else:
        print("Everything looks good — start the app with:  python3 app.py")
    print("=" * 74)
    return 0 if not [i for i in issues if i[2]] else 1


if __name__ == "__main__":
    sys.exit(main())
