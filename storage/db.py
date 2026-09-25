"""天途投研 Agent - SQLite 数据库连接管理"""
import os
import sqlite3
import threading

_db_local = threading.local()
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "database", "stock_agent.db")


def get_db(db_path: str = None):
    conn = getattr(_db_local, "conn", None)
    if conn is None:
        path = db_path or os.environ.get("DB_PATH") or DEFAULT_DB_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        _db_local.conn = conn
    return conn


def close_db():
    conn = getattr(_db_local, "conn", None)
    if conn:
        conn.close()
        _db_local.conn = None
