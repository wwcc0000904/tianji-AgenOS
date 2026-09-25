"""天途投研 Agent — 技术指标计算（pandas 原生实现）

MACD / KDJ / RSI / BOLL，不依赖 TA-Lib。
输入: DataFrame (需含 close, high, low 列，按 trade_date 升序排列)
"""
import pandas as pd
import numpy as np


def compute_macd(df: pd.DataFrame, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """MACD 指标
    返回: DataFrame 新增列 macd, macd_signal, macd_hist
    """
    close = df["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    return df


def compute_kdj(df: pd.DataFrame, n=9, m1=3, m2=3) -> pd.DataFrame:
    """KDJ 指标
    返回: DataFrame 新增列 k, d, j
    """
    low_n = df["low"].rolling(window=n, min_periods=1).min()
    high_n = df["high"].rolling(window=n, min_periods=1).max()
    rsv = (df["close"] - low_n) / (high_n - low_n + 1e-10) * 100
    df["k"] = rsv.ewm(com=m1 - 1, adjust=False).mean()
    df["d"] = df["k"].ewm(com=m2 - 1, adjust=False).mean()
    df["j"] = 3 * df["k"] - 2 * df["d"]
    return df


def compute_rsi(df: pd.DataFrame, period=14) -> pd.DataFrame:
    """RSI 指标
    返回: DataFrame 新增列 rsi
    """
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=1).mean()
    avg_loss = loss.rolling(window=period, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df["rsi"] = 100 - 100 / (1 + rs)
    return df


def compute_boll(df: pd.DataFrame, period=20, std_dev=2) -> pd.DataFrame:
    """布林带
    返回: DataFrame 新增列 boll_upper, boll_mid, boll_lower
    """
    df["boll_mid"] = df["close"].rolling(window=period, min_periods=1).mean()
    std = df["close"].rolling(window=period, min_periods=1).std().fillna(0)
    df["boll_upper"] = df["boll_mid"] + std_dev * std
    df["boll_lower"] = df["boll_mid"] - std_dev * std
    return df


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """一次性计算全部指标"""
    df = df.copy().sort_values("trade_date").reset_index(drop=True)
    df = compute_macd(df)
    df = compute_kdj(df)
    df = compute_rsi(df)
    df = compute_boll(df)
    return df


def extract_signals(df: pd.DataFrame, code: str, name: str) -> list:
    """从最新指标值提取交易信号"""
    signals = []
    if len(df) < 2:
        return signals

    cur = df.iloc[-1]
    prev = df.iloc[-2]

    # ── MACD 金叉/死叉 ──
    if prev["macd_hist"] < 0 and cur["macd_hist"] > 0:
        signals.append({
            "ts_code": code, "name": name, "indicator": "MACD",
            "signal": "MACD金叉", "strength": "强" if cur["macd_hist"] > 0.5 else "中",
            "value": round(cur["macd_hist"], 3),
        })
    elif prev["macd_hist"] > 0 and cur["macd_hist"] < 0:
        signals.append({
            "ts_code": code, "name": name, "indicator": "MACD",
            "signal": "MACD死叉", "strength": "强" if cur["macd_hist"] < -0.5 else "中",
            "value": round(cur["macd_hist"], 3),
        })

    # ── RSI 超买/超卖 ──
    if cur["rsi"] > 80:
        signals.append({
            "ts_code": code, "name": name, "indicator": "RSI",
            "signal": "RSI超买", "strength": "强" if cur["rsi"] > 90 else "中",
            "value": round(cur["rsi"], 1),
        })
    elif cur["rsi"] < 20:
        signals.append({
            "ts_code": code, "name": name, "indicator": "RSI",
            "signal": "RSI超卖", "strength": "强" if cur["rsi"] < 10 else "中",
            "value": round(cur["rsi"], 1),
        })

    # ── KDJ 金叉/死叉 ──
    if prev["k"] < prev["d"] and cur["k"] > cur["d"]:
        kdj_type = "低位金叉" if cur["k"] < 30 else "高位金叉"
        signals.append({
            "ts_code": code, "name": name, "indicator": "KDJ",
            "signal": f"KDJ{kdj_type}", "strength": "强" if cur["k"] < 30 else "中",
            "value": round(cur["k"], 1),
        })
    elif prev["k"] > prev["d"] and cur["k"] < cur["d"]:
        signals.append({
            "ts_code": code, "name": name, "indicator": "KDJ",
            "signal": "KDJ死叉", "strength": "中",
            "value": round(cur["k"], 1),
        })

    # ── 布林带突破 ──
    if cur["close"] > cur["boll_upper"]:
        signals.append({
            "ts_code": code, "name": name, "indicator": "BOLL",
            "signal": "突破上轨", "strength": "中",
            "value": round((cur["close"] - cur["boll_upper"]) / cur["boll_mid"] * 100, 2),
        })
    elif cur["close"] < cur["boll_lower"]:
        signals.append({
            "ts_code": code, "name": name, "indicator": "BOLL",
            "signal": "跌破下轨", "strength": "中",
            "value": round((cur["boll_lower"] - cur["close"]) / cur["boll_mid"] * 100, 2),
        })

    return signals


def indicator_summary(df: pd.DataFrame) -> dict:
    """提取最新指标摘要（用于展示）"""
    if len(df) == 0:
        return {}
    cur = df.iloc[-1]
    return {
        "macd": round(cur.get("macd", 0), 3),
        "macd_signal": round(cur.get("macd_signal", 0), 3),
        "macd_hist": round(cur.get("macd_hist", 0), 3),
        "k": round(cur.get("k", 50), 1),
        "d": round(cur.get("d", 50), 1),
        "j": round(cur.get("j", 50), 1),
        "rsi": round(cur.get("rsi", 50), 1),
        "boll_upper": round(cur.get("boll_upper", 0), 2),
        "boll_mid": round(cur.get("boll_mid", 0), 2),
        "boll_lower": round(cur.get("boll_lower", 0), 2),
    }
