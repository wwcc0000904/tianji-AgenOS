"""天途投研 Agent - 数据库 Schema"""
from storage.db import get_db

SCHEMA_SQL = """
-- 日线数据
CREATE TABLE IF NOT EXISTS daily_kline (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL, close REAL, high REAL, low REAL,
    pre_close REAL, change REAL, pct_chg REAL,
    vol REAL, amount REAL,
    adj_factor REAL DEFAULT 1.0,
    PRIMARY KEY (ts_code, trade_date)
);

-- 财务报表
CREATE TABLE IF NOT EXISTS financial_statements (
    ts_code TEXT NOT NULL,
    end_date TEXT NOT NULL,
    ann_date TEXT,
    report_type TEXT,
    revenue REAL, operating_cost REAL,
    net_profit REAL, gross_profit REAL,
    net_profit_margin REAL,
    eps REAL, diluted_eps REAL,
    roe REAL, roa REAL,
    operating_cf REAL, investing_cf REAL, financing_cf REAL,
    total_assets REAL, total_liabilities REAL,
    equity REAL,
    PRIMARY KEY (ts_code, end_date, report_type)
);

-- 龙虎榜
CREATE TABLE IF NOT EXISTS dragon_tiger (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    reason TEXT,
    buy_amount REAL, sell_amount REAL,
    net_amount REAL,
    PRIMARY KEY (ts_code, trade_date)
);

-- 新闻舆情
CREATE TABLE IF NOT EXISTS news_sentiment (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_code TEXT,
    pub_date TEXT,
    title TEXT,
    source TEXT,
    sentiment_score REAL,
    content_summary TEXT
);

-- 论坛热门话题
CREATE TABLE IF NOT EXISTS forum_hot_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    title TEXT,
    url TEXT,
    heat_score INTEGER,
    reply_count INTEGER,
    view_count INTEGER,
    stock_codes TEXT,
    crawl_time TEXT
);

-- 股票热度排名
CREATE TABLE IF NOT EXISTS stock_heat_ranking (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    stock_name TEXT,
    heat_score INTEGER,
    rank INTEGER,
    sentiment_ratio REAL,
    mention_count INTEGER,
    PRIMARY KEY (ts_code, trade_date)
);

-- 舆论预警
CREATE TABLE IF NOT EXISTS opinion_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type TEXT,
    ts_code TEXT,
    stock_name TEXT,
    reason TEXT,
    severity TEXT,
    triggered_at TEXT
);

-- 因子数据
CREATE TABLE IF NOT EXISTS factors (
    ts_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    factor_name TEXT NOT NULL,
    factor_value REAL,
    zscore REAL DEFAULT 0,
    percentile REAL DEFAULT 0,
    PRIMARY KEY (ts_code, trade_date, factor_name)
);

-- 交易信号
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_code TEXT,
    stock_name TEXT,
    signal_date TEXT,
    signal_type TEXT,
    confidence REAL,
    price REAL,
    reason TEXT,
    strategy_name TEXT DEFAULT '多因子模型',
    risk_score REAL DEFAULT 0,
    status TEXT DEFAULT 'pending'
);

-- 回测结果
CREATE TABLE IF NOT EXISTS backtest_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_name TEXT,
    start_date TEXT, end_date TEXT,
    initial_capital REAL, final_capital REAL,
    total_return REAL, annual_return REAL,
    max_drawdown REAL, sharpe_ratio REAL,
    win_rate REAL, total_trades INTEGER
);

-- 持仓账户
CREATE TABLE IF NOT EXISTS holdings (
    ts_code TEXT NOT NULL,
    stock_name TEXT,
    quantity INTEGER NOT NULL DEFAULT 0,
    cost_price REAL NOT NULL DEFAULT 0,
    buy_date TEXT,
    strategy TEXT DEFAULT '多因子模型',
    note TEXT,
    PRIMARY KEY (ts_code)
);

-- 账户资金
CREATE TABLE IF NOT EXISTS account_balance (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    total_capital REAL NOT NULL DEFAULT 1000000,
    available_cash REAL NOT NULL DEFAULT 1000000,
    updated_at TEXT
);

-- 重点关注股票
CREATE TABLE IF NOT EXISTS watchlist (
    ts_code TEXT NOT NULL PRIMARY KEY,
    stock_name TEXT,
    added_at TEXT
);
"""


def init_db():
    db = get_db()
    cursor = db.cursor()
    for statement in SCHEMA_SQL.split(";"):
        s = statement.strip()
        if s:
            try:
                cursor.execute(s + ";")
            except Exception as e:
                print(f"[Schema] warning: {e}")
    db.commit()
    print("[Schema] 数据库初始化完成")
