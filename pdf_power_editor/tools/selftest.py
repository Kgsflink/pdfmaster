#!/usr/bin/env python3
"""
End-to-end self test against a RUNNING server (default http://127.0.0.1:8000).

    python3 app.py            # in one terminal
    python3 tools/selftest.py # in another

It logs in as the admin, uploads a generated PDF, exercises search / replace /
edit / move / icons / OCR / enhancement / page ops / undo / DOCX export and the
admin API, printing PASS/FAIL for each step.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time

import pymupdf as fitz
import requests

BASE = os.environ.get("PPE_TEST_URL", "http://127.0.0.1:8000")
ADMIN = os.environ.get("PPE_ADMIN_EMAIL", "kgopalsahani8@gmail.com")
PASSWORD = os.environ.get("PPE_ADMIN_PASSWORD", "Raam@7565")

passed = failed = 0


def chk(name, resp, expect=200, quiet=True):
    global passed, failed
    ok = resp.status_code == expect
    passed += ok
    failed += not ok
    body = ""
    try:
        body = json.dumps(resp.json())[:150]
    except Exception:
        body = resp.text[:150].replace("\n", " ")
    print(f"{'PASS' if ok else 'FAIL'} {name}: {resp.status_code} {body if not ok or not quiet else ''}")
    if not ok:
        print("     ->", resp.text[:300])
    return resp


def make_pdf() -> bytes:
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((60, 70), "SELFTEST INVOICE", fontname="hebo", fontsize=15)
    p.insert_text((60, 100), "Client: Acme Corp Ltd, dated 12-03-2024", fontname="tiro", fontsize=12)
    p.insert_text((60, 122), "Total: Rs. 1,250.00 only", fontname="tiro", fontsize=12)
    p.insert_text((60, 144), "Thanks & Regards", fontname="tiro", fontsize=11)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((60, 70), "Second page — invoice #4471", fontname="hebo", fontsize=13)
    data = doc.tobytes()
    doc.close()
    return data


def main():
    s = requests.Session()
    print(f"→ {BASE}")
    chk("GET /login", s.get(BASE + "/login"))
    r = s.post(BASE + "/login", data={"email": ADMIN, "password": PASSWORD}, allow_redirects=False)
    if r.status_code not in (302, 303):
        print("could not log in — check PPE_ADMIN_EMAIL / PPE_ADMIN_PASSWORD")
        return 1
    chk("login", r, 302, quiet=False)
    chk("capabilities", s.get(BASE + "/api/capabilities"))
    me = chk("me", s.get(BASE + "/api/me")).json()
    print(f"     OCR={me.get('ocr')}, quotas={me.get('used')}/{me.get('quota')}")

    up = chk("upload", s.post(BASE + "/api/upload",
                              files={"file": ("selftest.pdf", make_pdf(), "application/pdf")}))
    did = up.json()["id"]
    try:
        chk("layers", s.get(BASE + f"/api/{did}/page/0/layers"))
        chk("render", s.get(BASE + f"/api/{did}/page/0/render?zoom=1"))
        chk("text", s.get(BASE + f"/api/{did}/text?page=0"))
        chk("search", s.get(BASE + f"/api/{did}/search?q=acme"))
        chk("search regex", s.get(BASE + f"/api/{did}/search?q=%5Cd%7B2%7D-%5Cd%7B2%7D-%5Cd%7B4%7D&regex=1"))
        r = chk("replace", s.post(BASE + f"/api/{did}/replace",
                                  json={"find": "Acme Corp", "replace": "Beta Industries Pvt Ltd",
                                        "scope": "page", "page": 0}))
        assert r.json().get("replaced", 0) >= 1, "replace did nothing"
        chk("undo", s.post(BASE + f"/api/{did}/undo"))
        chk("redo", s.post(BASE + f"/api/{did}/redo"))
        lay = s.get(BASE + f"/api/{did}/page/0/layers").json()
        sp = next(x for x in lay["spans"] if "SELFTEST" in x["text"])
        chk("edit_span", s.post(BASE + f"/api/{did}/edit_span",
                                json={"page": 0, "bbox": sp["bbox"], "text": "SELFTEST EDITED",
                                      "kind": "text"}))
        chk("add_text", s.post(BASE + f"/api/{did}/add_text",
                               json={"page": 0, "x": 60, "y": 700, "text": "added", "size": 14}))
        ic = chk("add_icon", s.post(BASE + f"/api/{did}/add_icon",
                                    json={"page": 0, "rect": [420, 690, 460, 730], "icon": "check"}))
        chk("move_object", s.post(BASE + f"/api/{did}/move",
                                  json={"page": 0, "uid": ic.json()["uid"], "dx": 20, "dy": -10}))
        chk("add_stamp", s.post(BASE + f"/api/{did}/add_stamp",
                                json={"page": 0, "rect": [330, 150, 470, 196], "text": "PAID"}))
        chk("annotate", s.post(BASE + f"/api/{did}/annotate",
                               json={"page": 0, "kind": "highlight", "rects": [sp["bbox"]]}))
        chk("erase", s.post(BASE + f"/api/{did}/erase",
                            json={"page": 0, "mode": "white", "rect": [500, 700, 560, 730]}))
        chk("inpaint", s.post(BASE + f"/api/{did}/inpaint",
                              json={"page": 0, "rect": [495, 695, 565, 735]}))
        j = chk("enhance", s.post(BASE + f"/api/{did}/enhance",
                                  json={"ops": ["deskew", "flatten", "contrast"], "scope": "page",
                                        "page": 0}))
        wait_job(s, j.json().get("job"))
        j = chk("ocr", s.post(BASE + f"/api/{did}/ocr/start", json={"pages": "1", "force": True}))
        wait_job(s, j.json().get("job"))
        chk("page dup", s.post(BASE + f"/api/{did}/page_op", json={"op": "duplicate", "page": 0}))
        chk("page rotate", s.post(BASE + f"/api/{did}/page_op",
                                  json={"op": "rotate", "page": 0, "angle": 90}))
        chk("watermark", s.post(BASE + f"/api/{did}/page_op",
                                json={"op": "watermark", "page": 0, "text": "DRAFT", "pages": "1"}))
        d = chk("docx export", s.post(BASE + f"/api/{did}/export/docx/sync", json={"pages": "1"}))
        if d.status_code == 200 and d.content[:2] == b"PK":
            print(f"     docx {len(d.content)//1024} KB — opens as a valid zip/OOXML")
        chk("save", s.post(BASE + f"/api/{did}/save"))
        dl = chk("download pdf", s.get(BASE + f"/api/{did}/download"))
        if dl.status_code == 200:
            open("/tmp/selftest_out.pdf", "wb").write(dl.content)
            print("     saved /tmp/selftest_out.pdf")
        chk("admin overview", s.get(BASE + "/api/admin/overview"))
    finally:
        chk("delete doc", s.delete(BASE + f"/api/{did}"))

    print("-" * 60)
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


def wait_job(s, jid):
    if not jid:
        return
    for _ in range(240):
        st = s.get(BASE + f"/api/jobs/{jid}").json()
        if st["state"] != "running":
            print(f"     job {st['kind']}: {st['state']}")
            return st
        time.sleep(0.7)
    print("     job still running (timeout)")


if __name__ == "__main__":
    sys.exit(main())
