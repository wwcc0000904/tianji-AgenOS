"""天途投研 Agent - 风控 Agent"""
import numpy as np
from agents.base_agent import BaseAgent
from core.types import AgentRole


class RiskAgent(BaseAgent):
    name = "风控 Agent"
    role = AgentRole.RISK

    def _execute(self, ctx: dict) -> dict:
        signals = ctx.get("signals", [])
        heat_ranking = ctx.get("heat_ranking", [])
        opinion_alerts = ctx.get("opinion_alerts", [])
        daily = ctx.get("daily_data")

        # 1. 市场风险等级评估
        self.log("评估市场整体风险...", "step")
        risk_level = self._assess_market_risk(daily)
        self.log(f"市场风险等级: {risk_level}", "info")

        # 2. 黑天鹅事件检测
        self.log("检测黑天鹅事件...", "step")
        black_swan = self._check_black_swan(daily)
        if black_swan:
            self.log("⚠ 黑天鹅事件检测触发！", "warn")
        else:
            self.log("黑天鹅检测通过", "info")

        # 3. 信号风险过滤
        self.log("对信号进行风控过滤...", "step")
        filtered = []
        alerts = list(opinion_alerts)  # 继承舆论预警
        for sig in signals:
            risk_score = sig.get("risk_score", 0.5)
            if black_swan:
                sig["status"] = "blocked"
                alerts.append(f"黑天鹅事件触发，{sig['stock']} 信号被拦截")
            elif risk_score > 0.8:
                sig["status"] = "blocked"
                alerts.append(f"{sig['stock']} 风险过高（{risk_score}），信号拦截")
            else:
                # 计算止损价（基于风险等级）
                stop_loss = self._calc_stop_loss(sig.get("price", 0), risk_score)
                sig["stop_loss"] = stop_loss
                sig["position_size"] = self._calc_position(risk_score, risk_level)
                filtered.append(sig)

        self.log(f"风控通过: {len(filtered)}/{len(signals)} 条信号", "info")

        ctx["signals"] = filtered
        ctx["risk_level"] = risk_level
        ctx["black_swan"] = black_swan
        ctx["all_alerts"] = alerts
        return ctx

    def _assess_market_risk(self, daily) -> str:
        """市场风险等级评估（基于涨跌比）"""
        if daily is None or len(daily) == 0:
            return "中等"
        up = sum(1 for _, r in daily.iterrows() if r.get("pct_chg", 0) > 0)
        down = sum(1 for _, r in daily.iterrows() if r.get("pct_chg", 0) < 0)
        total = up + down or 1
        ratio = up / total
        if ratio > 0.7:
            return "低"
        elif ratio > 0.4:
            return "中低" if ratio > 0.5 else "中等"
        elif ratio > 0.3:
            return "中高"
        return "高"

    def _check_black_swan(self, daily) -> bool:
        """黑天鹅检测（全市场跌停比例）"""
        if daily is None or len(daily) == 0:
            return False
        limit_down = sum(1 for _, r in daily.iterrows() if r.get("pct_chg", 0) <= -9.5)
        total = len(daily)
        return limit_down / (total or 1) > 0.05

    def _calc_stop_loss(self, price: float, risk_score: float) -> float:
        """动态止损价计算"""
        if price <= 0:
            return 0
        pct = 0.05 + risk_score * 0.05  # 5%~10%
        return round(price * (1 - pct), 2)

    def _calc_position(self, risk_score: float, risk_level: str) -> str:
        """仓位建议"""
        level_map = {"低": 0.15, "中低": 0.12, "中等": 0.10, "中高": 0.07, "高": 0.05}
        base = level_map.get(risk_level, 0.10)
        pct = max(base - risk_score * 0.05, 0.03)
        return f"{int(pct * 100)}%"
