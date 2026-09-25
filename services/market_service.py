"""天途投研 Agent - 市场数据服务（市场全貌 + 重点关注股票分析）"""
import os
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from agents.analysis_agent.indicators import compute_all

# 内置股票名称映射（tushare stock_basic 限频时兜底）
BUILTIN_NAMES = {
    "600519.SH": "贵州茅台", "000858.SZ": "五粮液", "000568.SZ": "泸州老窖",
    "600809.SH": "山西汾酒", "002304.SZ": "洋河股份", "000596.SZ": "古井贡酒",
    "600036.SH": "招商银行", "601166.SH": "兴业银行", "600016.SH": "民生银行",
    "601398.SH": "工商银行", "601939.SH": "建设银行", "601288.SH": "农业银行",
    "601988.SH": "中国银行", "600000.SH": "浦发银行", "600015.SH": "华夏银行",
    "601328.SH": "交通银行", "601818.SH": "光大银行", "000001.SZ": "平安银行",
    "601318.SH": "中国平安", "601628.SH": "中国人寿", "601601.SH": "中国太保",
    "600030.SH": "中信证券", "601211.SH": "国泰君安", "600837.SH": "海通证券",
    "601688.SH": "华泰证券", "300059.SZ": "东方财富",
    "300750.SZ": "宁德时代", "002594.SZ": "比亚迪", "601127.SH": "赛力斯",
    "000625.SZ": "长安汽车", "600104.SH": "上汽集团",
    "002475.SZ": "立讯精密", "600745.SH": "闻泰科技", "002241.SZ": "歌尔股份",
    "600276.SH": "恒瑞医药", "300760.SZ": "迈瑞医疗", "000538.SZ": "云南白药",
    "601899.SH": "紫金矿业", "600585.SH": "海螺水泥",
    "600031.SH": "三一重工", "000651.SZ": "格力电器",
    "000333.SZ": "美的集团", "002415.SZ": "海康威视",
    "600887.SH": "伊利股份", "603288.SH": "海天味业",
    "601857.SH": "中国石油", "600028.SH": "中国石化", "600900.SH": "长江电力",
    "601985.SH": "中国核电", "601668.SH": "中国建筑",
    "600309.SH": "万华化学", "600703.SH": "三安光电",
    "002230.SZ": "科大讯飞", "300124.SZ": "汇川技术",
    "688981.SH": "中芯国际", "688012.SH": "中微公司",
    "601390.SH": "中国中铁", "601186.SH": "中国铁建", "601800.SH": "中国交建",
    "600048.SH": "保利发展", "001979.SZ": "招商蛇口",
    "002714.SZ": "牧原股份", "000002.SZ": "万科A",
    "300274.SZ": "阳光电源", "601012.SH": "隆基绿能",
    "600438.SH": "通威股份", "688599.SH": "天合光能",
    "600690.SH": "海尔智家", "000100.SZ": "TCL科技",
    "002352.SZ": "顺丰控股", "601111.SH": "中国国航",
    "601919.SH": "中远海控", "002129.SZ": "中环股份",
    "600660.SH": "福耀玻璃", "600741.SH": "华域汽车",
    "601225.SH": "陕西煤业", "601088.SH": "中国神华",
    "600019.SH": "宝钢股份", "002027.SZ": "分众传媒",
    "603259.SH": "药明康德", "300015.SZ": "爱尔眼科",
    "688256.SH": "寒武纪", "688111.SH": "金山办公",
    "002371.SZ": "北方华创", "600570.SH": "恒生电子",
    "600588.SH": "用友网络", "000063.SZ": "中兴通讯",
    "600941.SH": "中国移动", "600050.SH": "中国联通",
    "002142.SZ": "宁波银行", "600958.SH": "东方证券",
    "601878.SH": "浙商证券", "601236.SH": "红塔证券",
    "601377.SH": "兴业证券", "601555.SH": "东吴证券",
    "601990.SH": "南京证券", "601162.SH": "天风证券",
    "601108.SH": "财通证券", "002736.SZ": "国信证券",
    "300498.SZ": "温氏股份", "300014.SZ": "亿纬锂能",
    "300413.SZ": "芒果超媒", "300433.SZ": "蓝思科技",
    "300782.SZ": "卓胜微", "300661.SZ": "圣邦股份",
    "688008.SH": "澜起科技", "002916.SZ": "深南电路",
    "002938.SZ": "鹏鼎控股", "603501.SH": "韦尔股份",
    "600183.SH": "生益科技", "002463.SZ": "沪电股份",
    "601138.SH": "工业富联",
}


class MarketService:
    """独立于 DAG 管道的按需数据服务"""

    def __init__(self):
        self._overview_cache = {}
        self._overview_loading = False
        self._analysis_cache = {}  # ts_code -> {data, ts}

    # ──────────────────────────────────────
    # 市场全貌
    # ──────────────────────────────────────

    def get_market_overview_status(self) -> dict:
        if self._overview_cache and "dates" in self._overview_cache:
            return {"status": "done"}
        if self._overview_loading:
            return {"status": "loading"}
        return {"status": "pending"}

    def get_market_overview(self) -> dict:
        if self._overview_cache:
            return self._overview_cache
        return {}

    def load_market_overview(self):
        """后台线程入口：拉取 15 天全市场数据 + 3 个指数"""
        if self._overview_loading:
            return
        self._overview_loading = True
        try:
            result = self._fetch_market_overview()
            self._overview_cache = result
        except Exception as e:
            self._overview_cache = {"error": str(e)}
        finally:
            self._overview_loading = False

    def _fetch_market_overview(self) -> dict:
        import tushare as ts
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            return self._mock_market_overview()

        ts.set_token(token)
        pro = ts.pro_api()

        # 获取最近 15 个交易日
        trade_dates = self._get_trade_dates(pro, 15)
        if not trade_dates:
            return self._mock_market_overview()

        # 逐日拉取全市场数据
        dates = []
        limit_up = []
        limit_down = []
        up_count = []
        down_count = []
        total_volume = []

        for td in trade_dates:
            try:
                df = pro.daily(trade_date=td)
                if df is None or len(df) == 0:
                    continue
                dates.append(td)
                lu, ld, uc, dc, tv = self._calc_daily_stats(df)
                limit_up.append(lu)
                limit_down.append(ld)
                up_count.append(uc)
                down_count.append(dc)
                total_volume.append(round(tv / 1e8, 2))  # 亿元
                time.sleep(1.2)
            except Exception:
                continue

        # 拉取 3 个指数（带重试）
        indices = {}
        index_codes = [
            ("000001.SH", "上证指数"),
            ("399001.SZ", "深证成指"),
            ("399006.SZ", "创业板指"),
        ]
        if dates:
            start = dates[-1]
            end = dates[0]
            for code, name in index_codes:
                for attempt in range(3):
                    try:
                        idx_df = pro.index_daily(ts_code=code, start_date=start, end_date=end)
                        if idx_df is not None and len(idx_df) > 0:
                            idx_df = idx_df.sort_values("trade_date")
                            indices[code] = {
                                "name": name,
                                "data": [
                                    {"date": r["trade_date"], "close": round(r["close"], 2),
                                     "pct_chg": round(r.get("pct_chg", 0), 2)}
                                    for _, r in idx_df.iterrows()
                                ],
                            }
                        break
                    except Exception as e:
                        if "exceed" in str(e).lower() or "频" in str(e):
                            time.sleep(5 * (attempt + 1))
                        else:
                            print(f"[MarketService] index_daily {code} 失败: {e}")
                            break
                time.sleep(1.5)

        # 成交量 TOP 20（取最新一天，用 BUILTIN_NAMES 查名称避免限频）
        top_volume_stocks = []
        if dates:
            try:
                latest = pro.daily(trade_date=dates[0])
                if latest is not None and len(latest) > 0:
                    top20 = latest.nlargest(20, "vol")
                    for _, r in top20.iterrows():
                        code = r["ts_code"]
                        top_volume_stocks.append({
                            "ts_code": code,
                            "name": BUILTIN_NAMES.get(code, code),
                            "close": round(r.get("close", 0), 2),
                            "pct_chg": round(r.get("pct_chg", 0), 2),
                            "vol": round(r.get("vol", 0)),
                            "amount": round(r.get("amount", 0) / 1e4, 2),  # 万元→亿元
                        })
            except Exception as e:
                print(f"[MarketService] TOP20 失败: {e}")

        return {
            "dates": dates,
            "limit_up": limit_up,
            "limit_down": limit_down,
            "up_count": up_count,
            "down_count": down_count,
            "total_volume": total_volume,
            "indices": indices,
            "top_volume_stocks": top_volume_stocks,
            "trade_date": dates[0] if dates else "",
        }

    def _calc_daily_stats(self, df: pd.DataFrame) -> tuple:
        """计算单日涨跌停、涨跌家数、总成交量"""
        limit_up = 0
        limit_down = 0
        up = 0
        down = 0
        total_vol = 0

        for _, row in df.iterrows():
            code = row.get("ts_code", "")
            pct = row.get("pct_chg", 0)
            vol = row.get("amount", 0)
            total_vol += vol

            # 涨跌停判定：创业板/科创板 20%，主板 10%
            is_kcb = code.startswith("300") or code.startswith("688")
            up_limit = 19.9 if is_kcb else 9.9
            down_limit = -19.9 if is_kcb else -9.9

            if pct >= up_limit:
                limit_up += 1
            elif pct <= down_limit:
                limit_down += 1

            if pct > 0:
                up += 1
            elif pct < 0:
                down += 1

        return limit_up, limit_down, up, down, total_vol

    def _get_trade_dates(self, pro, count: int) -> list:
        """获取最近 N 个交易日（先试 trade_cal，失败则用 weekday 兜底）"""
        end = datetime.now()
        start = end - timedelta(days=count * 2)
        # 方案1: trade_cal
        try:
            cal = pro.trade_cal(exchange="SSE", start_date=start.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"))
            if cal is not None:
                open_dates = cal[cal["is_open"] == 1]["cal_date"].tolist()
                open_dates.sort(reverse=True)
                if open_dates:
                    return open_dates[:count]
        except Exception:
            pass
        # 方案2: 直接用工作日兜底（跳过 trade_cal）
        print("[MarketService] trade_cal 不可用，用工作日兜底...")
        dates_found = []
        d = end
        while len(dates_found) < count:
            if d.weekday() < 5:
                dates_found.append(d.strftime("%Y%m%d"))
            d -= timedelta(days=1)
        return dates_found[:count]

    def _mock_market_overview(self) -> dict:
        """无 tushare token 时的模拟数据"""
        np.random.seed(42)
        dates = []
        d = datetime.now()
        while len(dates) < 15:
            if d.weekday() < 5:
                dates.append(d.strftime("%Y%m%d"))
            d -= timedelta(days=1)

        base_up = 2500
        base_down = 2000
        result = {
            "dates": dates,
            "limit_up": [int(40 + np.random.randint(-15, 20)) for _ in dates],
            "limit_down": [int(8 + np.random.randint(-5, 10)) for _ in dates],
            "up_count": [int(base_up + np.random.randint(-300, 400)) for _ in dates],
            "down_count": [int(base_down + np.random.randint(-300, 300)) for _ in dates],
            "total_volume": [round(50000 + np.random.uniform(-10000, 15000), 2) for _ in dates],
            "indices": {
                "000001.SH": {
                    "name": "上证指数",
                    "data": [{"date": d, "close": round(3300 + np.random.uniform(-30, 40), 2),
                              "pct_chg": round(np.random.uniform(-1, 1.5), 2)} for d in dates],
                },
                "399001.SZ": {
                    "name": "深证成指",
                    "data": [{"date": d, "close": round(10200 + np.random.uniform(-80, 100), 2),
                              "pct_chg": round(np.random.uniform(-1.2, 1.8), 2)} for d in dates],
                },
                "399006.SZ": {
                    "name": "创业板指",
                    "data": [{"date": d, "close": round(2000 + np.random.uniform(-20, 30), 2),
                              "pct_chg": round(np.random.uniform(-1.5, 2), 2)} for d in dates],
                },
            },
            "top_volume_stocks": [
                {"ts_code": "600519.SH", "name": "贵州茅台", "close": 1850.0, "pct_chg": 0.52,
                 "vol": 980000, "amount": 181.3},
                {"ts_code": "300750.SZ", "name": "宁德时代", "close": 218.0, "pct_chg": 3.21,
                 "vol": 1560000, "amount": 34.0},
                {"ts_code": "002594.SZ", "name": "比亚迪", "close": 285.0, "pct_chg": 2.15,
                 "vol": 890000, "amount": 25.4},
                {"ts_code": "601318.SH", "name": "中国平安", "close": 52.3, "pct_chg": 1.85,
                 "vol": 750000, "amount": 3.9},
                {"ts_code": "600036.SH", "name": "招商银行", "close": 42.5, "pct_chg": 0.95,
                 "vol": 620000, "amount": 2.6},
            ],
            "trade_date": dates[0] if dates else "",
        }
        return result

    # ──────────────────────────────────────
    # 重点关注股票分析
    # ──────────────────────────────────────

    def analyze_stock(self, ts_code: str) -> dict:
        """分析单只股票，带 5 分钟缓存"""
        cached = self._analysis_cache.get(ts_code)
        if cached and time.time() - cached["ts"] < 300:
            return cached["data"]

        import tushare as ts
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            result = self._mock_stock_analysis(ts_code)
        else:
            ts.set_token(token)
            pro = ts.pro_api()
            result = self._fetch_stock_analysis(pro, ts_code)

        self._analysis_cache[ts_code] = {"data": result, "ts": time.time()}
        return result

    def _fetch_stock_analysis(self, pro, ts_code: str) -> dict:
        """拉取 120 天历史 + 计算指标 + 支撑阻力 + 可操作点位"""
        end = datetime.now().strftime("%Y%m%d")
        start = (datetime.now() - timedelta(days=200)).strftime("%Y%m%d")

        try:
            df = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
        except Exception as e:
            return {"error": str(e)}

        if df is None or len(df) < 20:
            return {"error": "历史数据不足"}

        df = df.sort_values("trade_date").reset_index(drop=True)

        # 获取股票名称
        name = BUILTIN_NAMES.get(ts_code, ts_code)
        try:
            basic = pro.stock_basic(ts_code=ts_code, fields="ts_code,name")
            if basic is not None and len(basic) > 0:
                name = basic.iloc[0]["name"]
        except Exception:
            pass

        return self._compute_stock_analysis(df, ts_code, name)

    def _compute_stock_analysis(self, df: pd.DataFrame, ts_code: str, name: str) -> dict:
        """计算技术指标 + 支撑阻力 + 可操作点位"""
        df = compute_all(df)
        cur = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else cur

        close = cur["close"]
        pct_chg = cur.get("pct_chg", 0)

        # 均线
        ma5 = round(df["close"].rolling(5).mean().iloc[-1], 2)
        ma10 = round(df["close"].rolling(10).mean().iloc[-1], 2)
        ma20 = round(df["close"].rolling(20).mean().iloc[-1], 2)
        ma60 = round(df["close"].rolling(60).mean().iloc[-1], 2) if len(df) >= 60 else None

        # 趋势判断
        if ma5 > ma10 > ma20:
            trend = "上升趋势"
            trend_desc = "均线多头排列，短中期趋势向好"
        elif ma5 < ma10 < ma20:
            trend = "下降趋势"
            trend_desc = "均线空头排列，短中期趋势偏弱"
        else:
            trend = "震荡整理"
            trend_desc = "均线交织，方向不明确"

        # 支撑阻力位
        support_levels = self._find_support(df)
        resistance_levels = self._find_resistance(df)

        # 可操作点位
        buy_points = []
        sell_points = []

        # 买入参考
        for s in support_levels[:3]:
            reasons = []
            if s <= ma20 * 1.02:
                reasons.append("MA20支撑")
            if ma60 and s <= ma60 * 1.02:
                reasons.append("MA60支撑")
            if cur.get("rsi", 50) < 35:
                reasons.append("RSI超卖区")
            if cur.get("k", 50) < 30:
                reasons.append("KDJ低位")
            strength = "强" if len(reasons) >= 2 else "中"
            buy_points.append({"price": round(s, 2), "reason": "、".join(reasons) if reasons else "技术支撑", "strength": strength})

        # 卖出参考
        for r in resistance_levels[:3]:
            reasons = []
            if cur.get("rsi", 50) > 70:
                reasons.append("RSI超买区")
            if cur.get("k", 50) > 80:
                reasons.append("KDJ高位")
            strength = "强" if len(reasons) >= 2 else "中"
            sell_points.append({"price": round(r, 2), "reason": "、".join(reasons) if reasons else "技术阻力", "strength": strength})

        # 止损位
        stop_loss = round(min(support_levels[0], close * 0.93) if support_levels else close * 0.93, 2)

        # 图表数据（最近 60 天）— 先算好滚动序列再截取
        ma5_series = df["close"].rolling(5).mean()
        ma20_series = df["close"].rolling(20).mean()
        boll_upper_series = df["boll_upper"]
        boll_lower_series = df["boll_lower"]
        chart_start = len(df) - 60
        chart_data = []
        for i in range(max(0, chart_start), len(df)):
            row = df.iloc[i]
            chart_data.append({
                "date": row.get("trade_date", ""),
                "close": round(row["close"], 2),
                "ma5": round(ma5_series.iloc[i], 2) if not np.isnan(ma5_series.iloc[i]) else None,
                "ma20": round(ma20_series.iloc[i], 2) if not np.isnan(ma20_series.iloc[i]) else None,
                "boll_upper": round(boll_upper_series.iloc[i], 2),
                "boll_lower": round(boll_lower_series.iloc[i], 2),
            })

        # MACD 描述
        macd_desc = ""
        if cur.get("macd_hist", 0) > 0 and prev.get("macd_hist", 0) <= 0:
            macd_desc = "MACD金叉，做多信号"
        elif cur.get("macd_hist", 0) < 0 and prev.get("macd_hist", 0) >= 0:
            macd_desc = "MACD死叉，做空信号"
        elif cur.get("macd_hist", 0) > 0:
            macd_desc = "MACD红柱，多头动能"
        else:
            macd_desc = "MACD绿柱，空头动能"

        current_desc = f"{trend}。{trend_desc}。{macd_desc}。"
        if cur.get("rsi", 50) > 70:
            current_desc += " RSI超买，注意回调风险。"
        elif cur.get("rsi", 50) < 30:
            current_desc += " RSI超卖，关注反弹机会。"

        position_desc = f"MA5: {ma5}  MA10: {ma10}  MA20: {ma20}"
        if ma60:
            position_desc += f"  MA60: {ma60}"
        position_desc += f"  RSI: {round(cur.get('rsi', 50), 1)}  MACD柱: {round(cur.get('macd_hist', 0), 3)}"

        return {
            "ts_code": ts_code,
            "name": name,
            "current": {
                "close": round(close, 2),
                "pct_chg": round(pct_chg, 2),
                "trend": trend,
                "description": current_desc,
            },
            "position": {
                "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
                "rsi": round(cur.get("rsi", 50), 1),
                "macd_hist": round(cur.get("macd_hist", 0), 3),
                "k": round(cur.get("k", 50), 1),
                "d": round(cur.get("d", 50), 1),
                "j": round(cur.get("j", 50), 1),
                "boll_upper": round(cur.get("boll_upper", 0), 2),
                "boll_mid": round(cur.get("boll_mid", 0), 2),
                "boll_lower": round(cur.get("boll_lower", 0), 2),
                "support_levels": [round(s, 2) for s in support_levels[:5]],
                "resistance_levels": [round(r, 2) for r in resistance_levels[:5]],
                "description": position_desc,
            },
            "actionable": {
                "buy_points": buy_points,
                "sell_points": sell_points,
                "stop_loss": stop_loss,
            },
            "chart_data": chart_data,
        }

    def _find_support(self, df: pd.DataFrame) -> list:
        """找支撑位：局部极小值 + 均线 + 布林下轨"""
        close = df["close"]
        current = close.iloc[-1]
        levels = []

        # 局部极小值（窗口=5）
        for i in range(5, len(close) - 1):
            window = close.iloc[i - 5:i + 6]
            if close.iloc[i] == window.min() and close.iloc[i] < current:
                levels.append(close.iloc[i])

        # 均线支撑
        for period in [5, 10, 20, 60]:
            if len(close) >= period:
                ma = close.rolling(period).mean().iloc[-1]
                if ma < current:
                    levels.append(ma)

        # 布林下轨
        if "boll_lower" in df.columns:
            bl = df["boll_lower"].iloc[-1]
            if bl < current:
                levels.append(bl)

        # 去重排序
        levels = sorted(set(round(l, 2) for l in levels), reverse=True)
        return levels

    def _find_resistance(self, df: pd.DataFrame) -> list:
        """找阻力位：局部极大值 + 均线 + 布林上轨"""
        close = df["close"]
        current = close.iloc[-1]
        levels = []

        # 局部极大值
        for i in range(5, len(close) - 1):
            window = close.iloc[i - 5:i + 6]
            if close.iloc[i] == window.max() and close.iloc[i] > current:
                levels.append(close.iloc[i])

        # 均线阻力
        for period in [5, 10, 20, 60]:
            if len(close) >= period:
                ma = close.rolling(period).mean().iloc[-1]
                if ma > current:
                    levels.append(ma)

        # 布林上轨
        if "boll_upper" in df.columns:
            bu = df["boll_upper"].iloc[-1]
            if bu > current:
                levels.append(bu)

        levels = sorted(set(round(l, 2) for l in levels))
        return levels

    def _mock_stock_analysis(self, ts_code: str) -> dict:
        """模拟股票分析数据"""
        np.random.seed(hash(ts_code) % 2**31)

        name = BUILTIN_NAMES.get(ts_code, ts_code)

        base_price = np.random.uniform(20, 200)
        close = round(base_price, 2)

        # 生成 60 天图表数据
        chart_data = []
        price = base_price * 0.9
        for i in range(60):
            d = (datetime.now() - timedelta(days=60 - i))
            if d.weekday() >= 5:
                continue
            ret = np.random.normal(0.001, 0.02)
            price *= (1 + ret)
            price = max(price, 1)
            chart_data.append({
                "date": d.strftime("%Y%m%d"),
                "close": round(price, 2),
                "ma5": round(price * (1 + np.random.uniform(-0.02, 0.02)), 2),
                "ma20": round(price * (1 + np.random.uniform(-0.04, 0.04)), 2),
                "boll_upper": round(price * 1.05, 2),
                "boll_lower": round(price * 0.95, 2),
            })

        # 更新 close 为最后一天价格
        if chart_data:
            close = chart_data[-1]["close"]

        ma5 = round(close * 1.01, 2)
        ma10 = round(close * 0.99, 2)
        ma20 = round(close * 0.97, 2)
        ma60 = round(close * 0.93, 2)

        return {
            "ts_code": ts_code,
            "name": name,
            "current": {
                "close": close,
                "pct_chg": round(np.random.uniform(-3, 5), 2),
                "trend": "上升趋势",
                "description": "上升趋势。均线多头排列，短中期趋势向好。MACD红柱，多头动能。",
            },
            "position": {
                "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
                "rsi": round(55 + np.random.uniform(-15, 15), 1),
                "macd_hist": round(np.random.uniform(-0.5, 1), 3),
                "k": round(55 + np.random.uniform(-20, 20), 1),
                "d": round(50 + np.random.uniform(-15, 15), 1),
                "j": round(60 + np.random.uniform(-25, 25), 1),
                "boll_upper": round(close * 1.06, 2),
                "boll_mid": round(close * 1.01, 2),
                "boll_lower": round(close * 0.96, 2),
                "support_levels": [round(close * 0.96, 2), round(close * 0.93, 2), round(close * 0.90, 2)],
                "resistance_levels": [round(close * 1.05, 2), round(close * 1.10, 2), round(close * 1.15, 2)],
                "description": f"MA5: {ma5}  MA10: {ma10}  MA20: {ma20}  MA60: {ma60}  RSI: 58.3  MACD柱: 0.45",
            },
            "actionable": {
                "buy_points": [
                    {"price": round(close * 0.96, 2), "reason": "MA20支撑", "strength": "中"},
                    {"price": round(close * 0.93, 2), "reason": "MA60支撑", "strength": "中"},
                    {"price": round(close * 0.90, 2), "reason": "布林下轨", "strength": "中"},
                ],
                "sell_points": [
                    {"price": round(close * 1.05, 2), "reason": "前高压力", "strength": "中"},
                    {"price": round(close * 1.10, 2), "reason": "布林上轨", "strength": "中"},
                    {"price": round(close * 1.15, 2), "reason": "心理关口", "strength": "中"},
                ],
                "stop_loss": round(close * 0.88, 2),
            },
            "chart_data": chart_data,
        }
