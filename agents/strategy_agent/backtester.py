"""天途投研 Agent - 事件驱动回测引擎"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict


class BacktestResult:
    """回测结果容器"""

    def __init__(self):
        self.daily_nav = []          # [(date, nav), ...]
        self.trades = []             # 每笔交易明细
        self.signals = []            # 每日信号记录
        self.initial_capital = 1_000_000
        self.capital = self.initial_capital
        self.positions = {}          # {code: shares}
        self.fees = 0
        self.history = defaultdict(list)  # {code: [prices]}


class Backtester:
    """事件驱动回测引擎"""

    def __init__(self, initial_capital: float = 1_000_000):
        self.result = BacktestResult()
        self.result.initial_capital = initial_capital
        self.result.capital = initial_capital

    def run(self, price_data: dict, strategy_fn, start_date: str = "", end_date: str = ""):
        """
        执行回测

        参数:
            price_data: {date_str: {ts_code: {"close": x, "pct_chg": y, "vol": z}}}
            strategy_fn: 策略函数，接受 (date, price_data, context) 返回买卖信号列表
            start_date: 开始日期
            end_date: 结束日期
        """
        dates = sorted(price_data.keys())
        if start_date:
            dates = [d for d in dates if d >= start_date]
        if end_date:
            dates = [d for d in dates if d <= end_date]

        total = len(dates)
        context = {"lookback": defaultdict(list)}  # 回看数据

        for i, date in enumerate(dates):
            daily_prices = price_data[date]
            if not daily_prices:
                continue

            # 1. 更新持仓市值
            self._mark_to_market(date, daily_prices)

            # 2. 调用策略生成信号（传入当前持仓）
            context["positions"] = dict(self.result.positions)
            context["capital"] = self.result.capital
            signals = strategy_fn(date, daily_prices, context)

            # 3. 执行信号
            for sig in signals:
                self._execute_signal(date, sig, daily_prices)

            # 4. 记录净值
            nav = self._calc_nav(daily_prices)
            self.result.daily_nav.append((date, nav))

            # 5. 更新回看数据
            for code, info in daily_prices.items():
                context["lookback"][code].append(info.get("close", 0))

            # 进度
            if total > 50 and (i + 1) % max(1, total // 20) == 0:
                pct = int((i + 1) / total * 100)
                print(f"  回测进度: {pct}% ({i+1}/{total})")

        return self._calc_metrics()

    def _mark_to_market(self, date: str, daily_prices: dict):
        """更新持仓市值"""
        total_value = 0
        for code, shares in list(self.result.positions.items()):
            if code in daily_prices:
                price = daily_prices[code].get("close", 0)
                self.result.history[code].append(price)

    def _execute_signal(self, date: str, sig: dict, daily_prices: dict):
        """执行交易信号"""
        code = sig.get("code", "")
        action = sig.get("action", "")
        price = daily_prices.get(code, {}).get("close", 0)
        reason = sig.get("reason", "")
        confidence = sig.get("confidence", 50)

        if price <= 0:
            return

        if action == "买入":
            # 单票仓位 ≤ 20%，分 5 份建仓
            max_pos = self.result.capital * 0.2
            shares = int(max_pos / price / 5) * 5
            cost = shares * price
            fee = cost * 0.0003  # 万三佣金
            if cost + fee <= self.result.capital:
                self.result.positions[code] = self.result.positions.get(code, 0) + shares
                self.result.capital -= (cost + fee)
                self.result.fees += fee
                self.result.trades.append({
                    "date": date, "code": code, "action": "买入",
                    "price": round(price, 2), "shares": shares,
                    "amount": round(cost, 2), "fee": round(fee, 2),
                    "reason": reason, "confidence": confidence,
                })

        elif action == "卖出" and code in self.result.positions:
            shares = self.result.positions[code]
            revenue = shares * price
            fee = revenue * 0.0003
            tax = revenue * 0.001  # 印花税千一
            self.result.capital += (revenue - fee - tax)
            self.result.fees += (fee + tax)
            self.result.trades.append({
                "date": date, "code": code, "action": "卖出",
                "price": round(price, 2), "shares": shares,
                "amount": round(revenue, 2), "fee": round(fee + tax, 2),
                "reason": reason, "confidence": confidence,
            })
            del self.result.positions[code]

    def _calc_nav(self, daily_prices: dict) -> float:
        """计算当日净值"""
        position_value = 0
        for code, shares in self.result.positions.items():
            if code in daily_prices:
                position_value += shares * daily_prices[code].get("close", 0)
        return round(self.result.capital + position_value, 2)

    def _calc_metrics(self) -> dict:
        """计算回测绩效指标"""
        navs = self.result.daily_nav
        if len(navs) < 2:
            return {"error": "数据不足"}

        df = pd.DataFrame(navs, columns=["date", "nav"])
        df["return"] = df["nav"].pct_change()
        df["cum_return"] = df["nav"] / self.result.initial_capital - 1

        total_return = df["cum_return"].iloc[-1]
        days = len(df)
        years = days / 245
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

        # 夏普比率（年化）
        excess = df["return"].dropna() - 0.02 / 245  # 无风险利率 2%
        sharpe = np.sqrt(245) * excess.mean() / excess.std() if excess.std() > 0 else 0

        # 最大回撤
        df["peak"] = df["nav"].cummax()
        df["drawdown"] = (df["nav"] - df["peak"]) / df["peak"]
        max_drawdown = df["drawdown"].min()

        # 胜率
        trades = self.result.trades
        buy_trades = [t for t in trades if t["action"] == "买入"]
        sell_trades = [t for t in trades if t["action"] == "卖出"]
        profits = []
        for s in sell_trades:
            code = s["code"]
            buy = next((b for b in reversed(buy_trades) if b["code"] == code), None)
            if buy:
                profit = (s["price"] - buy["price"]) / buy["price"]
                profits.append(profit)
        win_rate = (sum(1 for p in profits if p > 0) / len(profits)) if profits else 0

        # 盈亏比
        avg_win = np.mean([p for p in profits if p > 0]) if any(p > 0 for p in profits) else 0
        avg_loss = abs(np.mean([p for p in profits if p < 0])) if any(p < 0 for p in profits) else 0
        profit_loss_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0

        return {
            "initial_capital": self.result.initial_capital,
            "final_value": round(df["nav"].iloc[-1], 2),
            "total_return": round(total_return * 100, 2),
            "cagr": round(cagr * 100, 2),
            "sharpe": round(sharpe, 2),
            "max_drawdown": round(max_drawdown * 100, 2),
            "win_rate": round(win_rate * 100, 2),
            "profit_loss_ratio": profit_loss_ratio,
            "total_trades": len(trades),
            "total_fees": round(self.result.fees, 2),
            "total_days": days,
            "daily_nav": [(d, n) for d, n in navs],
            "trades": trades[-50:],  # 最近 50 笔
        }


def generate_mock_data(days: int = 1250, stock_count: int = 50) -> dict:
    """
    生成模拟历史日线数据（默认 1250 天 ≈ 5 年, 50 只股票）
    返回: {date: {code: {close, pct_chg, vol}}}
    """
    np.random.seed(42)
    codes = [f"{i:06d}.{'SH' if i % 2 == 0 else 'SZ'}" for i in range(1, stock_count + 1)]
    base_prices = {c: np.random.uniform(5, 150) for c in codes}

    # 生成日期序列
    start = datetime(2020, 1, 2)
    dates = []
    d = start
    while len(dates) < days:
        if d.weekday() < 5:  # 工作日
            dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)

    price_data = {}
    for date in dates:
        daily = {}
        for code in codes:
            # 随机游走 + 趋势
            ret = np.random.normal(0.0005, 0.025)  # 日收益 ~0.05% 均值
            base_prices[code] *= (1 + ret)
            base_prices[code] = max(base_prices[code], 0.5)  # 防止归零
            daily[code] = {
                "close": round(base_prices[code], 2),
                "pct_chg": round(ret * 100, 2),
                "vol": round(np.random.uniform(1e5, 5e6)),
                "amount": round(np.random.uniform(1e6, 5e8)),
            }
        price_data[date] = daily

    return price_data
