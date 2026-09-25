"""天途 - 多因子回测策略"""
import random


def multi_factor_strategy(date: str, daily: dict, ctx: dict) -> list:
    """
    多因子策略函数：买入评分高的，卖出持仓中评分低的

    通过 ctx 维护持仓成本:
    ctx["holdings"] = {code: {"entry_price": x, "entry_date": y}}
    """
    lookback = ctx.get("lookback", {})
    positions = ctx.get("positions", {})  # {code: shares}
    holdings = ctx.setdefault("holdings", {})

    signals = []

    # ── 第一步：检查持仓是否需要卖出 ──
    for code in list(positions.keys()):
        if code not in daily:
            continue
        info = daily[code]
        close = info.get("close", 0)
        pct = info.get("pct_chg", 0)
        entry = holdings.get(code, {}).get("entry_price", close)
        hold_pct = (close - entry) / entry * 100 if entry > 0 else 0

        reasons = []
        # 止损：跌幅 > 8%
        if hold_pct < -8:
            reasons.append(f"止损{hold_pct:.1f}%")
        # 止盈：涨幅 > 25%
        elif hold_pct > 25:
            reasons.append(f"止盈{hold_pct:.1f}%")
        # 当日大跌 > 5%
        if pct < -5:
            reasons.append(f"大跌{pct:.1f}%")
        # 持仓超过 20 天自动卖出
        held_days = ctx.setdefault("held_days", {}).get(code, 0)
        if held_days > 20 and pct < 0:
            reasons.append(f"持有{held_days}日")

        if reasons:
            signals.append({
                "code": code, "action": "卖出",
                "confidence": 70,
                "reason": "+".join(reasons),
                "price": close,
            })
            # 清理持仓记录
            holdings.pop(code, None)
            ctx["held_days"].pop(code, None)

    # 更新持有天数
    for code in positions:
        ctx.setdefault("held_days", {})[code] = ctx["held_days"].get(code, 0) + 1

    # ── 第二步：评分选股买入（持仓不超过 5 只） ──
    if len(positions) >= 6:
        return signals

    max_new = 6 - len(positions)

    stocks = []
    for code, info in daily.items():
        if code in positions or info.get("close", 0) <= 0:
            continue
        pct = info.get("pct_chg", 0)
        vol = info.get("vol", 0)
        close = info.get("close", 0)

        growth = min(max(pct * 5 + 50, 0), 100)
        quality = min(vol / 100000, 100)
        valuation = random.uniform(40, 80)

        recent = lookback.get(code, [])[-5:]
        if len(recent) >= 2:
            trend = (close - recent[0]) / recent[0] * 100
            sentiment = min(max(trend * 3 + 50, 0), 100)
        else:
            sentiment = 50

        score = growth * 0.3 + quality * 0.2 + valuation * 0.25 + sentiment * 0.25
        stocks.append((code, score, pct, close, growth, quality, valuation, sentiment))

    stocks.sort(key=lambda x: x[1], reverse=True)

    for code, score, pct, close, *factors in stocks[:max_new * 2]:
        if score >= 65:
            # 建仓
            signals.append({
                "code": code, "action": "买入",
                "confidence": min(score + 5, 99),
                "reason": f"评分{score:.0f}",
                "price": close,
            })
            holdings[code] = {"entry_price": close, "entry_date": date}
            ctx.setdefault("held_days", {})[code] = 0

    return signals
