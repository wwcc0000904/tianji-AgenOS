"""天途投研 Agent - 策略 Agent（多因子评分 + 信号生成）"""
import numpy as np
from agents.base_agent import BaseAgent
from core.types import AgentRole


class StrategyAgent(BaseAgent):
    name = "策略 Agent"
    role = AgentRole.STRATEGY

    def _execute(self, ctx: dict) -> dict:
        daily = ctx.get("daily_data")
        if daily is None or len(daily) == 0:
            self.log("无数据，跳过", "warn")
            ctx["signals"] = []
            return ctx

        stock_names = ctx.get("stock_names", {})

        # 多轮评分：先用已有指标评分，再为目标池补充指标，重复直到指标覆盖完整
        self.log("计算多因子评分...", "step")
        for round_i in range(3):
            scores = self._compute_scores(daily, ctx, stock_names)
            scores.sort(key=lambda x: x["score"], reverse=True)
            target_pool = scores[:10]

            indicator_data = ctx.get("indicator_data", {})
            missing = [p for p in target_pool if p["ts_code"] not in indicator_data]
            if not missing:
                break

            self.log(f"第{round_i+1}轮: 目标池缺 {len(missing)} 只指标，补充中...", "step")
            self._enrich_target_pool(missing, ctx)

        ctx["target_pool"] = target_pool

        # 生成信号
        self.log("生成交易信号...", "step")
        signals = self._generate_signals(target_pool, stock_names)
        ctx["signals"] = signals
        self.log(f"生成信号: {len(signals)} 条（买入 {sum(1 for s in signals if s['action']=='买入')}, 卖出 {sum(1 for s in signals if s['action']=='卖出')}）", "info")

        return ctx

    def _enrich_target_pool(self, pool: list, ctx: dict):
        """为目标池股票拉取历史数据并计算指标"""
        import os
        token = os.environ.get("TUSHARE_TOKEN", "")
        self.log(f"目标池指标补充: TUSHARE_TOKEN={'有' if token else '无'}", "info")
        if not token:
            return

        indicator_data = ctx.setdefault("indicator_data", {})
        historical = ctx.get("historical_data", {})
        codes_to_fetch = [p["ts_code"] for p in pool if p["ts_code"] not in indicator_data]

        self.log(f"目标池 {len(pool)} 只, 已有指标 {len([p for p in pool if p['ts_code'] in indicator_data])} 只, 需补充 {len(codes_to_fetch)} 只", "info")

        if not codes_to_fetch:
            return

        import tushare as ts
        import time
        from datetime import datetime, timedelta
        from agents.analysis_agent.indicators import compute_all, indicator_summary

        ts.set_token(os.environ.get("TUSHARE_TOKEN"))
        pro = ts.pro_api()

        end_date = ctx.get("trade_date", datetime.now().strftime("%Y%m%d"))
        start_date = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=240)).strftime("%Y%m%d")

        for code in codes_to_fetch:
            try:
                h = pro.daily(ts_code=code, start_date=start_date, end_date=end_date)
                if h is not None and len(h) >= 20:
                    h = h.sort_values("trade_date").reset_index(drop=True)
                    historical[code] = h
                    df_ind = compute_all(h)
                    indicator_data[code] = indicator_summary(df_ind)
                    self.log(f"  {code}: {len(h)} rows -> 指标已计算", "info")
                else:
                    self.log(f"  {code}: 数据不足 ({len(h) if h is not None else 0} rows)", "warn")
                time.sleep(1.2)  # tushare限频50次/分钟
            except Exception as e:
                self.log(f"  {code} 失败: {e}", "warn")

        self.log(f"目标池指标补充: {len(codes_to_fetch)} 只查询, {len([c for c in codes_to_fetch if c in indicator_data])} 只成功", "info")

    def _compute_scores(self, df, ctx, stock_names) -> list:
        """多因子综合评分
        成长 30% + 质量 20% + 技术指标 25% + 情绪 25%
        """
        results = []
        heat_ranking = {r["code"]: r for r in ctx.get("heat_ranking", []) if r.get("code")}
        indicator_data = ctx.get("indicator_data", {})

        for _, row in df.iterrows():
            code = row.get("ts_code", "")
            name = stock_names.get(code, code)
            pct = row.get("pct_chg", 0)
            vol = row.get("vol", 0)
            close = row.get("close", 0)

            # 成长因子: 涨幅动量
            growth = min(max(pct * 5 + 50, 0), 100)

            # 质量因子: 成交活跃度
            quality = min(vol / 10000, 100) if vol > 0 else 50

            # 技术指标因子（替代随机估值）
            technical = self._technical_score(indicator_data.get(code), close)

            # 情绪因子: 来自舆论热度
            sentiment = 50
            if code in heat_ranking:
                sentiment = heat_ranking[code].get("heat", 50)
            elif heat_ranking:
                sentiment = np.mean([r.get("heat", 50) for r in heat_ranking.values()])

            score = (
                growth * 0.3 +
                quality * 0.2 +
                technical * 0.25 +
                sentiment * 0.25
            )

            results.append({
                "ts_code": code,
                "name": name,
                "score": round(score, 1),
                "factors": {
                    "growth": round(growth, 1),
                    "quality": round(quality, 1),
                    "technical": round(technical, 1),
                    "sentiment": round(sentiment, 1),
                },
                "close": close,
                "pct_chg": pct,
            })

        return results

    def _technical_score(self, ind: dict, close: float) -> float:
        """根据 MACD/KDJ/RSI/BOLL 计算技术指标得分 (0-100)"""
        if not ind:
            return 50  # 无数据默认中性

        # RSI: 超卖(偏低)→高分，超买(偏高)→低分
        rsi = ind.get("rsi", 50)
        if rsi < 30:
            rsi_score = 85
        elif rsi < 45:
            rsi_score = 65
        elif rsi < 55:
            rsi_score = 50
        elif rsi < 70:
            rsi_score = 35
        else:
            rsi_score = 15

        # MACD: 柱状图为正→趋势向上
        macd_hist = ind.get("macd_hist", 0)
        if macd_hist > 0.5:
            macd_score = 80
        elif macd_hist > 0:
            macd_score = 65
        elif macd_hist > -0.5:
            macd_score = 40
        else:
            macd_score = 20

        # KDJ: K > D 且不在超买区→高分
        k = ind.get("k", 50)
        d = ind.get("d", 50)
        if k > d and k < 80:
            kdj_score = 75
        elif k > d:
            kdj_score = 55
        elif k < 20:
            kdj_score = 70  # 超卖反弹机会
        else:
            kdj_score = 30

        # BOLL: 收盘价接近下轨→低吸机会
        boll_mid = ind.get("boll_mid", close)
        boll_upper = ind.get("boll_upper", close)
        boll_lower = ind.get("boll_lower", close)
        if boll_mid > 0:
            pos = (close - boll_lower) / (boll_upper - boll_lower + 1e-10)
            if pos < 0.2:
                boll_score = 80  # 接近下轨，低吸
            elif pos < 0.5:
                boll_score = 65
            elif pos < 0.8:
                boll_score = 45
            else:
                boll_score = 25  # 接近上轨，偏高
        else:
            boll_score = 50

        # 加权合成
        return rsi_score * 0.3 + macd_score * 0.3 + kdj_score * 0.2 + boll_score * 0.2

    def _generate_signals(self, pool: list, stock_names: dict) -> list:
        """根据因子评分生成交易信号"""
        signals = []
        for item in pool:
            code = item["ts_code"]
            name = item.get("name", stock_names.get(code, code))
            score = item["score"]
            close = item.get("close", 0)
            pct = item.get("pct_chg", 0)

            if score >= 65:
                signals.append({
                    "stock": name,
                    "code": code,
                    "action": "买入",
                    "confidence": min(score + 10, 99),
                    "price": close,
                    "reason": self._build_reason(item["factors"], "buy"),
                    "strategy": "多因子模型",
                    "risk_score": round(max(0.1, 1 - score / 100), 2),
                    "status": "pending",
                })
            elif score < 35 and pct < -3:
                signals.append({
                    "stock": name,
                    "code": code,
                    "action": "卖出",
                    "confidence": min(100 - score + 10, 99),
                    "price": close,
                    "reason": self._build_reason(item["factors"], "sell"),
                    "strategy": "多因子模型",
                    "risk_score": round(min(0.9, score / 100), 2),
                    "status": "pending",
                })
        return signals

    def _build_reason(self, factors: dict, direction: str) -> str:
        parts = []
        if direction == "buy":
            if factors.get("growth", 0) > 60: parts.append("涨幅动量强")
            if factors.get("technical", 0) > 60: parts.append("技术面共振")
            if factors.get("sentiment", 0) > 60: parts.append("舆论情绪积极")
            if factors.get("quality", 0) > 50: parts.append("成交活跃")
        else:
            if factors.get("growth", 0) < 30: parts.append("动量衰减")
            if factors.get("technical", 0) < 30: parts.append("技术面转弱")
            if factors.get("sentiment", 0) < 30: parts.append("舆论悲观")
        return "+".join(parts) if parts else "综合评分触发"
