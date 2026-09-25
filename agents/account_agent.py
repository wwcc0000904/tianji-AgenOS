"""天途投研 Agent - 账户 Agent（持仓管理、成本价、盈亏计算）"""
from datetime import datetime
from agents.base_agent import BaseAgent
from core.types import AgentRole


class AccountAgent(BaseAgent):
    name = "账户 Agent"
    role = None  # 不参与 DAG 编排，独立使用

    def _execute(self, ctx: dict) -> dict:
        """读取持仓 + 当前行情 → 计算盈亏"""
        holdings = self._load_holdings()
        if not holdings:
            self.log("无持仓数据，使用模拟持仓", "warn")
            holdings = self._mock_holdings()
            self._save_holdings(holdings)

        balance = self._load_balance()
        if not balance:
            balance = {"total_capital": 1000000, "available_cash": 500000}
            self._save_balance(balance)

        # 从 ctx 获取最新行情
        daily = ctx.get("daily_data")
        stock_names = ctx.get("stock_names", {})
        price_map = {}
        if daily is not None:
            for _, row in daily.iterrows():
                code = row.get("ts_code", "")
                price_map[code] = {
                    "close": row.get("close", 0),
                    "pct_chg": row.get("pct_chg", 0),
                }

        # 计算持仓盈亏
        total_market_value = 0
        total_cost = 0
        holding_list = []

        for h in holdings:
            code = h["ts_code"]
            name = h.get("stock_name") or stock_names.get(code, code)
            qty = h["quantity"]
            cost = h["cost_price"]
            current = price_map.get(code, {}).get("close", cost)
            pct_chg = price_map.get(code, {}).get("pct_chg", 0)

            market_value = current * qty
            cost_value = cost * qty
            pnl = market_value - cost_value
            pnl_pct = (pnl / cost_value * 100) if cost_value > 0 else 0

            total_market_value += market_value
            total_cost += cost_value

            holding_list.append({
                "ts_code": code,
                "name": name,
                "quantity": qty,
                "cost_price": round(cost, 2),
                "current_price": round(current, 2),
                "pct_chg": round(pct_chg, 2),
                "market_value": round(market_value, 2),
                "cost_value": round(cost_value, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
                "buy_date": h.get("buy_date", ""),
                "strategy": h.get("strategy", "多因子模型"),
            })

        # 按盈亏比例排序
        holding_list.sort(key=lambda x: x["pnl_pct"], reverse=True)

        total_pnl = total_market_value - total_cost
        total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0
        total_assets = total_market_value + balance["available_cash"]

        account = {
            "total_assets": round(total_assets, 2),
            "total_market_value": round(total_market_value, 2),
            "total_cost": round(total_cost, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "available_cash": round(balance["available_cash"], 2),
            "position_ratio": round((total_market_value / total_assets * 100) if total_assets > 0 else 0, 1),
            "holdings": holding_list,
            "holding_count": len(holding_list),
        }

        ctx["account"] = account
        self.log(f"持仓: {len(holding_list)} 只, 总资产: {total_assets:,.0f}, 盈亏: {total_pnl:+,.0f} ({total_pnl_pct:+.2f}%)", "info")
        return ctx

    def _load_holdings(self) -> list:
        """从数据库加载持仓"""
        try:
            from storage.db import get_db
            db = get_db()
            rows = db.execute("SELECT ts_code, stock_name, quantity, cost_price, buy_date, strategy, note FROM holdings").fetchall()
            if not rows:
                return []
            return [
                {"ts_code": r[0], "stock_name": r[1], "quantity": r[2],
                 "cost_price": r[3], "buy_date": r[4], "strategy": r[5], "note": r[6]}
                for r in rows
            ]
        except Exception:
            return []

    def _save_holdings(self, holdings: list):
        """保存持仓到数据库"""
        try:
            from storage.db import get_db
            db = get_db()
            for h in holdings:
                db.execute(
                    "INSERT OR REPLACE INTO holdings (ts_code, stock_name, quantity, cost_price, buy_date, strategy, note) VALUES (?,?,?,?,?,?,?)",
                    (h["ts_code"], h.get("stock_name"), h["quantity"], h["cost_price"],
                     h.get("buy_date", ""), h.get("strategy", ""), h.get("note", ""))
                )
            db.commit()
        except Exception as e:
            self.log(f"持仓保存失败: {e}", "warn")

    def _load_balance(self) -> dict:
        """从数据库加载账户资金"""
        try:
            from storage.db import get_db
            db = get_db()
            row = db.execute("SELECT total_capital, available_cash FROM account_balance WHERE id=1").fetchone()
            if row:
                return {"total_capital": row[0], "available_cash": row[1]}
            return {}
        except Exception:
            return {}

    def _save_balance(self, balance: dict):
        """保存账户资金"""
        try:
            from storage.db import get_db
            db = get_db()
            db.execute(
                "INSERT OR REPLACE INTO account_balance (id, total_capital, available_cash, updated_at) VALUES (1,?,?,?)",
                (balance["total_capital"], balance["available_cash"], datetime.now().isoformat())
            )
            db.commit()
        except Exception as e:
            self.log(f"资金保存失败: {e}", "warn")

    def _mock_holdings(self) -> list:
        """模拟持仓数据"""
        return [
            {"ts_code": "600519.SH", "stock_name": "贵州茅台", "quantity": 200, "cost_price": 1750.00, "buy_date": "2025-12-15", "strategy": "多因子模型"},
            {"ts_code": "000001.SZ", "stock_name": "平安银行", "quantity": 3000, "cost_price": 11.50, "buy_date": "2026-01-08", "strategy": "多因子模型"},
            {"ts_code": "300750.SZ", "stock_name": "宁德时代", "quantity": 500, "cost_price": 245.00, "buy_date": "2026-02-20", "strategy": "事件驱动"},
            {"ts_code": "002594.SZ", "stock_name": "比亚迪", "quantity": 400, "cost_price": 280.00, "buy_date": "2026-03-05", "strategy": "多因子模型"},
            {"ts_code": "600036.SH", "stock_name": "招商银行", "quantity": 2000, "cost_price": 38.50, "buy_date": "2026-01-22", "strategy": "多因子模型"},
            {"ts_code": "000858.SZ", "stock_name": "五粮液", "quantity": 800, "cost_price": 155.00, "buy_date": "2026-04-10", "strategy": "事件驱动"},
        ]

    def add_holding(self, ts_code, stock_name, quantity, cost_price, strategy="多因子模型"):
        """添加持仓（供外部调用）"""
        holdings = self._load_holdings()
        # 检查是否已存在
        existing = next((h for h in holdings if h["ts_code"] == ts_code), None)
        if existing:
            # 加仓：计算新均价
            old_qty = existing["quantity"]
            old_cost = existing["cost_price"]
            new_qty = old_qty + quantity
            new_cost = (old_qty * old_cost + quantity * cost_price) / new_qty
            existing["quantity"] = new_qty
            existing["cost_price"] = round(new_cost, 2)
        else:
            holdings.append({
                "ts_code": ts_code,
                "stock_name": stock_name,
                "quantity": quantity,
                "cost_price": cost_price,
                "buy_date": datetime.now().strftime("%Y-%m-%d"),
                "strategy": strategy,
            })
        self._save_holdings(holdings)

    def remove_holding(self, ts_code):
        """清仓"""
        try:
            from storage.db import get_db
            db = get_db()
            db.execute("DELETE FROM holdings WHERE ts_code=?", (ts_code,))
            db.commit()
        except Exception as e:
            self.log(f"清仓失败: {e}", "warn")
