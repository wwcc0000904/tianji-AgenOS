"""天途投研 Agent - 执行 Agent（信号确认 + 交易指令生成）"""
from datetime import datetime
from agents.base_agent import BaseAgent
from core.types import AgentRole


class ExecutionAgent(BaseAgent):
    name = "执行 Agent"
    role = AgentRole.EXECUTION

    def _execute(self, ctx: dict) -> dict:
        signals = ctx.get("signals", [])
        if not signals:
            self.log("无待执行信号", "warn")
            ctx["orders"] = []
            ctx["pending_confirm"] = 0
            return ctx

        self.log(f"处理 {len(signals)} 条信号...", "step")

        orders = []
        for sig in signals:
            action = "🟢" if sig["action"] == "买入" else "🔴"
            self.log(
                f"  {action} {sig['stock']} {sig['action']} "
                f"价:{sig['price']} 置信度:{sig['confidence']}% "
                f"止损:{sig.get('stop_loss', '-')} 仓位:{sig.get('position_size', '-')}",
                "step",
            )
            order = {
                "stock": sig["stock"],
                "code": sig["code"],
                "action": sig["action"],
                "price": sig["price"],
                "quantity": self._calc_quantity(sig.get("price", 0), sig.get("position_size", "10%")),
                "stop_loss": sig.get("stop_loss", 0),
                "confidence": sig["confidence"],
                "reason": sig["reason"],
                "status": "待确认",
                "created_at": datetime.now().isoformat(),
            }
            orders.append(order)

        self.log(f"已生成 {len(orders)} 个待确认交易指令", "info")
        self.log("⚠ 需要人工二次确认后方可执行", "warn")

        ctx["orders"] = orders
        ctx["pending_confirm"] = len(orders)
        return ctx

    def _calc_quantity(self, price: float, position: str) -> int:
        """根据价格和仓位比例计算数量（模拟 100 万总资金）"""
        total_capital = 1_000_000
        pct = float(position.replace("%", "")) / 100
        target_amount = total_capital * pct
        if price <= 0:
            return 0
        # A 股最低 100 股
        qty = int(target_amount / price / 100) * 100
        return max(qty, 100)
