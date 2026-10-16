"""
Document registry + background jobs.

* In-memory open documents (one ``pymupdf.Document`` per open file) with a
  per-document lock, so threaded Flask requests never corrupt a page.
* Lazy re-open after a restart (rows in SQLite, files on disk).
* **Autosave**: every mutating edit refreshes an autosave file; the editor can
  restore it after a crash/restart.  A ``.ppe.json`` sidecar keeps autosave and
  object metadata.
* Quota accounting = number of documents a user owns (admin can reset).
* Background jobs with progress (OCR of hundreds of pages, DOCX export,
  batch enhancement, merge/split) so the browser stays responsive.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid

import pymupdf as fitz

from . import editing
from .textutil import FontPool


class Job:
    """A background job with progress + result (polled by the UI)."""

    def __init__(self, kind: str, total: int = 0, label: str = ""):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.label = label
        self.total = max(0, total)
        self.done = 0
        self.state = "running"          # running | done | error | cancelled
        self.error = ""
        self.result = None
        self.message = ""
        self.started = time.time()
        self.finished = None
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @property
    def cancelled(self):
        return self._cancel

    def report(self, done=None, total=None, message=None):
        if done is not None:
            self.done = done
        if total is not None:
            self.total = total
        if message is not None:
            self.message = message

    def info(self) -> dict:
        pct = int(self.done * 100 / self.total) if self.total else (100 if self.state == "done" else 0)
        return {"id": self.id, "kind": self.kind, "label": self.label, "state": self.state,
                "done": self.done, "total": self.total, "percent": pct,
                "error": self.error, "message": self.message,
                "elapsed": round(time.time() - self.started, 1),
                "result": self.result if self.state in ("done", "error") else None}


class DocRecord:
    def __init__(self, doc_id, path, filename, owner, pages, size):
        self.id = doc_id
        self.path = path
        self.name = filename
        self.owner = owner
        self.pages = pages
        self.size = size
        self.doc = None
        self.lock = threading.RLock()
        self.ocr: dict = {}                 # page -> [words]
        self.ocr_status = {"running": False, "done": 0, "total": 0, "error": None}
        self.ocr_lang = "auto"              # "auto" | "hi" | "hi+en" | [codes] …
        self.ocr_backend = "auto"           # auto | tesseract | rapidocr | easyocr
        self.ocr_merge = True               # "Hindi + English together" 2-pass merge
        self.objects: dict = {}
        self.font_pool = FontPool(os.path.join(os.path.dirname(path) or ".", ".ppe_fonts"))
        self.history = editing.History()
        self.dirty = False
        self.last_save = 0.0
        self.opened_at = time.time()
        self.skipped: set = set()           # (page, find, replace) triples skipped by the user

    # ------------------------------------------------- dict-style access ----
    # core.editing / core.docx_export were written against a plain dict record
    # ({"doc":…, "ocr":…, "objects":…, "font_pool":…}).  Supporting both styles
    # keeps those modules (and any older caller) working unchanged.
    _ALIASES = {"doc": "doc", "ocr": "ocr", "objects": "objects", "path": "path",
                "id": "id", "name": "name", "size": "size", "owner": "owner",
                "lock": "lock", "font_pool": "font_pool", "pages": "pages",
                "history": "history", "ocr_status": "ocr_status", "dirty": "dirty",
                "ocr_lang": "ocr_lang", "ocr_backend": "ocr_backend",
                "ocr_merge": "ocr_merge"}

    def __getitem__(self, key):
        attr = self._ALIASES.get(key, key)
        return getattr(self, attr)

    def __setitem__(self, key, value):
        setattr(self, self._ALIASES.get(key, key), value)

    def __contains__(self, key):
        return key in self._ALIASES

    def get(self, key, default=None):
        try:
            return self[key]
        except (AttributeError, KeyError):
            return default

    def setdefault(self, key, default):
        try:
            return self[key]
        except (AttributeError, KeyError):
            self[key] = default
            return default

    def keys(self):
        return list(self._ALIASES)

    # ------------------------------------------------------------------ io
    def open(self):
        if self.doc is None:
            self.doc = fitz.open(self.path)
        return self.doc

    def close(self):
        try:
            if self.doc is not None:
                self.doc.close()
        except Exception:
            pass
        self.doc = None

    # ------------------------------------------------------------- autosave
    def autosave_path(self) -> str:
        return self.path + ".autosave.pdf"

    def sidecar_path(self) -> str:
        return self.path + ".ppe.json"

    def save(self, *, autosave=True, garbage=3):
        """Write the document back to disk.

        On Windows the OS keeps a lock on a file that PyMuPDF has open, so the
        document is closed first, the file replaced atomically, and then reopened
        (the editor keeps working on the new file).
        """
        with self.lock:
            doc = self.open()
            data = doc.tobytes(garbage=garbage, deflate=True)
            pages = doc.page_count
            tmp = self.path + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            swapped = False
            try:
                doc.close()
                self.doc = None
                os.replace(tmp, self.path)
                swapped = True
            except Exception:
                swapped = False
            if not swapped:                      # fall back: direct write
                with open(self.path, "wb") as fh:
                    fh.write(data)
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            self.open()                          # reopen the (new) file
            self.size = len(data)
            self.pages = pages
            self.dirty = False
            self.last_save = time.time()
            if autosave:
                try:
                    with open(self.autosave_path(), "wb") as fh:
                        fh.write(data)
                except Exception:
                    pass
        self.save_sidecar()
        return self.size

    def save_sidecar(self):
        try:
            with open(self.sidecar_path(), "w", encoding="utf-8") as fh:
                json.dump({"objects": {str(k): v for k, v in (self.objects or {}).items()},
                           "saved_at": self.last_save, "name": self.name,
                           "pages": self.pages}, fh)
        except Exception:
            pass

    def load_sidecar(self):
        try:
            with open(self.sidecar_path(), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.objects = {int(k): v for k, v in (data.get("objects") or {}).items()}
        except Exception:
            self.objects = {}
        try:
            if os.path.exists(self.autosave_path()) and \
                    os.path.getmtime(self.autosave_path()) > os.path.getmtime(self.path) + 1:
                self.restore_autosave = True
            else:
                self.restore_autosave = False
        except Exception:
            self.restore_autosave = False

    def restore_from_autosave(self):
        try:
            if os.path.exists(self.autosave_path()):
                self.doc.close()
                self.doc = fitz.open(self.autosave_path())
                self.pages = self.doc.page_count
                return True
        except Exception:
            pass
        return False

    def mark_dirty(self, page=None, label="edit", structural=False):
        self.dirty = True

    def snapshot(self, page=None, label="edit", structural=False):
        """Push an undo entry before a mutating operation."""
        try:
            doc = self.open()
            if structural:
                ok = self.history.push_doc(doc, label)
                if not ok:
                    return False
            elif page is not None:
                self.history.push_page(doc, page, label)
            return True
        except Exception:
            return False

    def info(self) -> dict:
        return {"id": self.id, "name": self.name, "pages": self.pages, "size": self.size,
                "owner": self.owner, "dirty": self.dirty,
                "ocr_pages": len(self.ocr), "ocr": self.ocr_status,
                "ocr_lang": self.ocr_lang, "ocr_backend": self.ocr_backend,
                "ocr_merge": self.ocr_merge,
                "ocr_words": sum(len(v) for v in self.ocr.values()),
                "can_undo": self.history.can_undo(), "can_redo": self.history.can_redo(),
                "skipped": len(self.skipped)}


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
class Registry:
    def __init__(self, store, upload_dir: str):
        self.store = store
        self.upload_dir = upload_dir
        self.docs: dict = {}
        self.jobs: dict = {}
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- open/close
    def register(self, doc_id, path, filename, owner, pages=None, size=None) -> DocRecord:
        rec = DocRecord(doc_id, path, filename, owner, pages or 0, size or 0)
        rec.open()
        if pages is None:
            rec.pages = rec.doc.page_count
        rec.load_sidecar()
        with self._lock:
            self.docs[doc_id] = rec
        return rec

    def get(self, doc_id, user=None, create=True) -> DocRecord:
        with self._lock:
            rec = self.docs.get(doc_id)
        if rec is None and create:
            row = self.store.get_document(doc_id)
            if not row or not os.path.exists(row["path"]):
                return None
            rec = self.register(doc_id, row["path"], row["filename"], row["user_id"],
                                row["pages"], row["size"])
        if rec is None:
            return None
        if user is not None and user["role"] != "admin" and rec.owner != user["id"]:
            return None
        return rec

    def close(self, doc_id):
        with self._lock:
            rec = self.docs.pop(doc_id, None)
        if not rec:
            return
        try:
            if rec.dirty:
                rec.save()
        except Exception:
            pass
        rec.close()

    def close_all(self):
        for did in list(self.docs):
            self.close(did)

    # ------------------------------------------------------------------- quota
    def usage(self, user) -> dict:
        used = self.store.count_documents(user["id"])
        quota = user["pdf_quota"]
        return {"used": used, "quota": quota,
                "remaining": None if quota < 0 else max(0, quota - used)}

    def quota_ok(self, user) -> bool:
        if user["role"] == "admin" or user["pdf_quota"] < 0:
            return True
        return self.store.count_documents(user["id"]) < user["pdf_quota"]

    # -------------------------------------------------------------------- jobs
    def new_job(self, kind, total=0, label="") -> Job:
        job = Job(kind, total, label)
        with self._lock:
            self.jobs[job.id] = job
        return job

    def job(self, job_id):
        with self._lock:
            return self.jobs.get(job_id)

    def gc_jobs(self, max_age=3600):
        now = time.time()
        with self._lock:
            for jid in [j.id for j in self.jobs.values()
                        if j.finished and now - j.finished > max_age]:
                self.jobs.pop(jid, None)


def page_spec(spec, page_count) -> tuple:
    """'6-23, 45, 3' (1-based) -> ([0-based pages], bad tokens)."""
    return editing._page_list(spec, page_count), []
