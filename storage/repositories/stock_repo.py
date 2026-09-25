"""天途投研 Agent - 股票数据 CRUD"""
from storage.db import get_db


class StockRepo:
    def batch_insert_kline(self, rows: list):
        db = get_db()
        sql = """INSERT OR REPLACE INTO daily_kline
        (ts_code, trade_date, open, close, high, low, pre_close, change, pct_chg, vol, amount)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)"""
        db.executemany(sql, rows)
        db.commit()

    def get_kline(self, ts_code: str, start: str, end: str) -> list:
        db = get_db()
        cursor = db.execute(
            "SELECT * FROM daily_kline WHERE ts_code=? AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
            (ts_code, start, end),
        )
        return [dict(r) for r in cursor.fetchall()]

    def get_latest_trade_date(self) -> str:
        db = get_db()
        cursor = db.execute("SELECT MAX(trade_date) as d FROM daily_kline")
        row = cursor.fetchone()
        return row["d"] if row else None
