"""
SQLite storage: users, sessions, documents, audit log, invites.
Pure stdlib (sqlite3) — no ORM, no extra dependency.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone

DB_LOCK = threading.RLock()
PBKDF2_ROUNDS = 240_000
SESSION_DAYS = 14


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# password hashing (PBKDF2-SHA256, stdlib only)
# --------------------------------------------------------------------------- #
def hash_password(password: str, rounds: int = PBKDF2_ROUNDS) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), rounds)
    return f"pbkdf2_sha256${rounds}${salt}${dk.hex()}"


def verify_password(stored: str, password: str) -> bool:
    try:
        algo, rounds, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"),
                                 int(rounds))
        return hmac.compare_digest(dk.hex(), digest)
    except Exception:
        return False


class Store:
    def __init__(self, path: str, upload_dir: str):
        self.path = path
        self.upload_dir = upload_dir
        os.makedirs(upload_dir, exist_ok=True)
        self.lock = DB_LOCK
        self.init_schema()

    # ------------------------------------------------------------------ basics
    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def init_schema(self):
        with self.lock, self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                status TEXT NOT NULL DEFAULT 'pending',
                pdf_quota INTEGER NOT NULL DEFAULT 5,
                max_upload_mb INTEGER NOT NULL DEFAULT 500,
                note TEXT DEFAULT '',
                invite_code TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                approved_at TEXT DEFAULT '',
                last_login TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS sessions(
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                ip TEXT DEFAULT '',
                agent TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS documents(
                doc_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                pages INTEGER NOT NULL,
                size INTEGER NOT NULL,
                modified INTEGER NOT NULL DEFAULT 0,
                dirty INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS invites(
                code TEXT PRIMARY KEY,
                email TEXT DEFAULT '',
                note TEXT DEFAULT '',
                quota INTEGER NOT NULL DEFAULT 5,
                created_by INTEGER,
                created_at TEXT NOT NULL,
                used_by INTEGER,
                used_at TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                at TEXT NOT NULL,
                user_id INTEGER,
                email TEXT DEFAULT '',
                action TEXT NOT NULL,
                detail TEXT DEFAULT '',
                ip TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS settings(
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """)
            con.commit()

    # ------------------------------------------------------------------- users
    def seed_admin(self, email: str, password: str):
        with self.lock, self.connect() as con:
            row = con.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1").fetchone()
            if not row:
                con.execute(
                    "INSERT INTO users(email,name,password_hash,role,status,pdf_quota,"
                    "max_upload_mb,note,created_at,approved_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (email.lower(), "Administrator", hash_password(password), "admin",
                     "active", -1, 2048, "seeded on first run", now_iso(), now_iso()))
                con.commit()

    def get_user(self, uid):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()

    def find_user(self, email):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM users WHERE email=?",
                               ((email or "").strip().lower(),)).fetchone()

    def create_user(self, email, name, password, *, status="pending", quota=5,
                    phone="", invite_code="", max_upload_mb=500):
        with self.lock, self.connect() as con:
            cur = con.execute(
                "INSERT INTO users(email,name,phone,password_hash,role,status,pdf_quota,"
                "max_upload_mb,invite_code,created_at,approved_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (email.strip().lower(), name.strip(), phone.strip(),
                 hash_password(password), "user",
                 "active" if status == "active" else status, quota, max_upload_mb,
                 invite_code, now_iso(), now_iso() if status == "active" else ""))
            con.commit()
            return cur.lastrowid

    def set_password(self, uid, password):
        with self.lock, self.connect() as con:
            con.execute("UPDATE users SET password_hash=? WHERE id=?",
                        (hash_password(password), uid))
            con.commit()

    def set_status(self, uid, status):
        with self.lock, self.connect() as con:
            approved = now_iso() if status == "active" else ""
            con.execute("UPDATE users SET status=?, approved_at=CASE WHEN ?<>'' THEN ? "
                        "ELSE approved_at END WHERE id=?", (status, approved, approved, uid))
            con.commit()

    def set_quota(self, uid, quota, max_upload_mb=None):
        with self.lock, self.connect() as con:
            if max_upload_mb is None:
                con.execute("UPDATE users SET pdf_quota=? WHERE id=?", (quota, uid))
            else:
                con.execute("UPDATE users SET pdf_quota=?, max_upload_mb=? WHERE id=?",
                            (quota, max_upload_mb, uid))
            con.commit()

    def delete_user(self, uid):
        with self.lock, self.connect() as con:
            con.execute("DELETE FROM users WHERE id=?", (uid,))
            con.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
            con.commit()

    def list_users(self):
        with self.lock, self.connect() as con:
            return con.execute("""
                SELECT u.*, (SELECT COUNT(*) FROM documents d WHERE d.user_id=u.id) AS used
                FROM users u ORDER BY u.id""").fetchall()

    def touch_login(self, uid):
        with self.lock, self.connect() as con:
            con.execute("UPDATE users SET last_login=? WHERE id=?", (now_iso(), uid))
            con.commit()

    # ---------------------------------------------------------------- sessions
    def new_session(self, uid, ip="", agent=""):
        token = secrets.token_urlsafe(32)
        with self.lock, self.connect() as con:
            con.execute("INSERT INTO sessions(token,user_id,created_at,last_seen,ip,agent)"
                        " VALUES(?,?,?,?,?,?)", (token, uid, now_iso(), now_iso(), ip, agent[:200]))
            con.commit()
        return token

    def session_user(self, token):
        if not token:
            return None
        with self.lock, self.connect() as con:
            row = con.execute("SELECT * FROM sessions WHERE token=?", (token,)).fetchone()
            if not row:
                return None
            age = (time.time() - datetime.fromisoformat(row["last_seen"]).timestamp())
            if age > SESSION_DAYS * 86400:
                con.execute("DELETE FROM sessions WHERE token=?", (token,))
                con.commit()
                return None
            con.execute("UPDATE sessions SET last_seen=? WHERE token=?", (now_iso(), token))
            con.commit()
            return self.get_user(row["user_id"]) if row else None

    def drop_session(self, token):
        with self.lock, self.connect() as con:
            con.execute("DELETE FROM sessions WHERE token=?", (token,))
            con.commit()

    # --------------------------------------------------------------- documents
    def add_document(self, doc_id, user_id, filename, path, pages, size):
        with self.lock, self.connect() as con:
            con.execute("INSERT OR REPLACE INTO documents(doc_id,user_id,filename,path,pages,"
                        "size,modified,dirty,created_at,updated_at) VALUES(?,?,?,?,?,?,0,0,?,?)",
                        (doc_id, user_id, filename, path, pages, size, now_iso(), now_iso()))
            con.commit()

    def update_document(self, doc_id, *, pages=None, size=None, dirty=None, modified=None):
        sets, args = [], []
        if pages is not None:
            sets.append("pages=?"); args.append(pages)
        if size is not None:
            sets.append("size=?"); args.append(size)
        if dirty is not None:
            sets.append("dirty=?"); args.append(1 if dirty else 0)
        if modified is not None:
            sets.append("modified=?"); args.append(int(modified))
        if not sets:
            return
        sets.append("updated_at=?"); args.append(now_iso())
        args.append(doc_id)
        with self.lock, self.connect() as con:
            con.execute(f"UPDATE documents SET {', '.join(sets)} WHERE doc_id=?", args)
            con.commit()

    def get_document(self, doc_id):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()

    def list_documents(self, user_id=None, limit=500):
        q = "SELECT d.*, u.email FROM documents d LEFT JOIN users u ON u.id=d.user_id"
        args = []
        if user_id is not None:
            q += " WHERE d.user_id=?"
            args.append(user_id)
        q += " ORDER BY d.updated_at DESC LIMIT ?"
        args.append(limit)
        with self.lock, self.connect() as con:
            return con.execute(q, args).fetchall()

    def count_documents(self, user_id):
        with self.lock, self.connect() as con:
            return con.execute("SELECT COUNT(*) c FROM documents WHERE user_id=?",
                               (user_id,)).fetchone()["c"]

    def delete_document(self, doc_id):
        with self.lock, self.connect() as con:
            con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            con.commit()

    def delete_documents_of(self, user_id):
        with self.lock, self.connect() as con:
            rows = con.execute("SELECT doc_id, path FROM documents WHERE user_id=?",
                               (user_id,)).fetchall()
            con.execute("DELETE FROM documents WHERE user_id=?", (user_id,))
            con.commit()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ invites
    def create_invite(self, email="", note="", quota=5, created_by=None):
        code = "PPE-" + secrets.token_hex(4).upper()
        with self.lock, self.connect() as con:
            con.execute("INSERT INTO invites(code,email,note,quota,created_by,created_at)"
                        " VALUES(?,?,?,?,?,?)", (code, email, note, quota, created_by, now_iso()))
            con.commit()
        return code

    def get_invite(self, code):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM invites WHERE code=?",
                               ((code or "").strip().upper(),)).fetchone()

    def use_invite(self, code, user_id):
        with self.lock, self.connect() as con:
            con.execute("UPDATE invites SET used_by=?, used_at=? WHERE code=?",
                        (user_id, now_iso(), code))
            con.commit()

    def list_invites(self, limit=200):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM invites ORDER BY created_at DESC LIMIT ?",
                               (limit,)).fetchall()

    def delete_invite(self, code):
        with self.lock, self.connect() as con:
            con.execute("DELETE FROM invites WHERE code=?", (code,))
            con.commit()

    # -------------------------------------------------------------------- audit
    def log(self, action, *, user_id=None, email="", detail="", ip=""):
        try:
            with self.lock, self.connect() as con:
                con.execute("INSERT INTO audit(at,user_id,email,action,detail,ip)"
                            " VALUES(?,?,?,?,?,?)",
                            (now_iso(), user_id, email, action, str(detail)[:2000], ip))
                con.commit()
        except Exception:
            pass

    def audit_tail(self, limit=200):
        with self.lock, self.connect() as con:
            return con.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # ----------------------------------------------------------------- settings
    def get_setting(self, key, default=None):
        with self.lock, self.connect() as con:
            row = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key, value):
        with self.lock, self.connect() as con:
            con.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (key, str(value)))
            con.commit()
