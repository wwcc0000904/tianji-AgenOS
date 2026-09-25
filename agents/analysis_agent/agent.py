"""天途投研 Agent - 分析 Agent（技术形态 + 量价分析 + 技术指标 + DeepSeek 研报摘要）"""
import numpy as np
import pandas as pd
from datetime import datetime
from agents.base_agent import BaseAgent
from core.types import AgentRole
from llm.deepseek_client import DeepSeekClient
from agents.analysis_agent.indicators import compute_all, extract_signals, indicator_summary


class AnalysisAgent(BaseAgent):
    name = "分析 Agent"
    role = AgentRole.ANALYSIS

    def _execute(self, ctx: dict) -> dict:
        daily = ctx.get("daily_data")
        if daily is None or len(daily) == 0:
            self.log("无日线数据，跳过", "warn")
            return ctx

        self.log("技术指标计算...", "step")
        patterns = self._find_patterns(daily)
        self.log(f"发现 {len(patterns)} 个技术形态信号", "info")
        ctx["patterns"] = patterns

        self.log("量价分析...", "step")
        vp_signals = self._volume_price_analysis(daily)
        self.log(f"量价信号: {len(vp_signals)} 个", "info")
        ctx["vp_signals"] = vp_signals

        # 技术指标计算（MACD / KDJ / RSI / BOLL）
        indicator_signals, indicator_data = self._compute_indicators(ctx)
        ctx["indicator_signals"] = indicator_signals
        if indicator_data:
            ctx["indicator_data"] = indicator_data
            self.log(f"技术指标完成: {len(indicator_data)} 只股票", "info")

        # DeepSeek 研报分析
        self.log("DeepSeek 研报/财报分析...", "step")
        reports = self._deepseek_reports(ctx)
        if reports:
            ctx["llm_reports"] = reports
            self.log(f"LLM 分析报告: {len(reports)} 份", "info")
        else:
            self.log("研报分析跳过（无数据或无 API key）", "info")

        # 热门板块分析
        self.log("热门板块分析...", "step")
        sectors = self._analyze_sectors(ctx)
        ctx["hot_sectors"] = sectors
        self.log(f"热门板块: {len(sectors)} 个行业", "info")

        ctx["analysis_done"] = True
        return ctx

    def _find_patterns(self, df: pd.DataFrame) -> list:
        """识别 K 线技术形态"""
        patterns = []
        if "pct_chg" not in df.columns:
            return patterns

        for _, row in df.iterrows():
            code = row.get("ts_code", "")
            chg = row.get("pct_chg", 0)
            vol = row.get("vol", 0)
            close = row.get("close", 0)
            high = row.get("high", 0)
            low = row.get("low", 0)
            open_p = row.get("open", 0)

            # 大阳线
            if chg > 5 and close > open_p:
                patterns.append({"ts_code": code, "pattern": "大阳线", "strength": "强", "pct_chg": chg})
            # 锤子线
            elif chg < -1 and (close - low) > 2 * abs(close - open_p) and open_p > low:
                patterns.append({"ts_code": code, "pattern": "锤子线（潜在反转）", "strength": "中", "pct_chg": chg})
            # 十字星
            elif abs(chg) < 0.5 and abs(close - open_p) < (high - low) * 0.1:
                patterns.append({"ts_code": code, "pattern": "十字星", "strength": "中", "pct_chg": chg})

        return patterns

    def _volume_price_analysis(self, df: pd.DataFrame) -> list:
        """量价共振分析"""
        signals = []
        if "vol" not in df.columns:
            return signals

        avg_vol = df["vol"].mean() if len(df) > 0 else 1

        for _, row in df.iterrows():
            code = row.get("ts_code", "")
            vol = row.get("vol", 0)
            chg = row.get("pct_chg", 0)

            # 放量上涨
            if vol > avg_vol * 1.5 and chg > 2:
                signals.append({"ts_code": code, "signal": "放量上涨", "vol_ratio": round(vol / avg_vol, 1)})
            # 缩量下跌
            elif vol < avg_vol * 0.5 and chg < -2:
                signals.append({"ts_code": code, "signal": "缩量下跌", "vol_ratio": round(vol / avg_vol, 1)})

        return signals

    def _compute_indicators(self, ctx: dict) -> tuple:
        """计算 MACD/KDJ/RSI/BOLL 技术指标并提取信号"""
        historical = ctx.get("historical_data", {})
        if not historical:
            return [], {}

        stock_names = ctx.get("stock_names", {})
        all_signals = []
        all_summaries = {}

        for code, df in historical.items():
            if len(df) < 20:
                continue
            name = stock_names.get(code, code)
            try:
                df_with_ind = compute_all(df)
                signals = extract_signals(df_with_ind, code, name)
                all_signals.extend(signals)
                all_summaries[code] = indicator_summary(df_with_ind)
            except Exception:
                pass

        return all_signals, all_summaries

    def _deepseek_reports(self, ctx: dict) -> list:
        """用 DeepSeek 分析 TOP 标的的研报/财报摘要"""
        import os
        if not os.environ.get("DEEPSEEK_API_KEY"):
            return []

        pool = ctx.get("target_pool", [])[:5]
        if not pool:
            daily = ctx.get("daily_data")
            if daily is not None and len(daily) > 0:
                pool = daily.nlargest(5, "pct_chg").to_dict("records")

        if not pool:
            return []

        client = DeepSeekClient()
        stock_names = ctx.get("stock_names", {})
        reports = []

        for item in pool:
            code = item.get("ts_code", "")
            name = item.get("name", stock_names.get(code, code))
            close = item.get("close", 0)
            pct = item.get("pct_chg", 0)

            content = (
                f"股票 {name}({code})，最新收盘价 {close}，涨幅 {pct}%。"
            )

            try:
                result = client.summarize_report(name, content)
                if result:
                    reports.append({
                        "ts_code": code,
                        "name": name,
                        "report_time": datetime.now().strftime("%Y%m%d"),
                        **result,
                    })
            except Exception as e:
                self.log(f"LLM 研报分析失败 [{name}]: {e}", "warn")

        return reports

    def _analyze_sectors(self, ctx: dict) -> list:
        """热门板块分析：按行业聚合，标记龙头/中军/先锋"""
        daily = ctx.get("daily_data")
        stock_industry = ctx.get("stock_industry", {})
        stock_names = ctx.get("stock_names", {})
        if daily is None or not stock_industry:
            return []

        # 按行业分组
        sectors = {}
        for _, row in daily.iterrows():
            code = row.get("ts_code", "")
            ind = stock_industry.get(code, "其他")
            if not ind:
                ind = "其他"
            if ind not in sectors:
                sectors[ind] = []
            sectors[ind].append({
                "ts_code": code,
                "name": stock_names.get(code, code),
                "close": row.get("close", 0),
                "pct_chg": row.get("pct_chg", 0),
                "vol": row.get("vol", 0),
                "amount": row.get("amount", 0),
            })

        results = []
        for ind, stocks in sectors.items():
            # 按涨幅降序、成交量降序排列
            stocks.sort(key=lambda x: (-x["pct_chg"], -x["vol"]))
            avg_pct = sum(s["pct_chg"] for s in stocks) / len(stocks)
            total_amount = sum(s["amount"] for s in stocks)
            up_count = sum(1 for s in stocks if s["pct_chg"] > 0)

            # 分类：龙头/中军/先锋
            for i, s in enumerate(stocks):
                if i == 0:
                    s["role"] = "龙头"
                elif s["pct_chg"] >= 5 and s["vol"] < stocks[0]["vol"]:
                    s["role"] = "先锋"
                elif i < len(stocks) * 0.3:
                    s["role"] = "中军"
                else:
                    s["role"] = ""

            results.append({
                "industry": ind,
                "stock_count": len(stocks),
                "avg_pct_chg": round(avg_pct, 2),
                "total_amount": round(total_amount / 1e8, 2),
                "up_count": up_count,
                "down_count": len(stocks) - up_count,
                "stocks": stocks[:20],
            })

        results.sort(key=lambda x: x["avg_pct_chg"], reverse=True)
        return results
