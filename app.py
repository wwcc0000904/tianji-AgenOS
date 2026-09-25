"""天途 A 股多因子投研 Agent - Flask API 服务（LangGraph DAG 编排）"""
import sys
import os
import threading
import json
from datetime import datetime
from typing import Optional
from flask import Flask, jsonify, make_response, request

# 确保项目根目录在 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from storage.schema import init_db
from core.context_bus import ContextBus
from core.agent_registry import AgentRegistry
from core.types import AgentRole
from pipelines.daily_pipeline import build_daily_graph, NODE_LABELS, NODE_COLORS
from services.market_service import MarketService, BUILTIN_NAMES


def _normalize_ts_code(code: str) -> str:
    """600519 → 600519.SH, 000001 → 000001.SZ"""
    code = code.strip().upper()
    if "." in code:
        return code
    if code.startswith("6"):
        return code + ".SH"
    return code + ".SZ"


def _lookup_stock_name(code: str) -> str:
    """从 BUILTIN_NAMES 查找股票名称，支持带/不带后缀"""
    name = BUILTIN_NAMES.get(code)
    if name:
        return name
    normalized = _normalize_ts_code(code)
    name = BUILTIN_NAMES.get(normalized)
    if name:
        return name
    # 从管道结果的 stock_names 查
    names = pipeline_status["results"].get("stock_names", {})
    name = names.get(code) or names.get(normalized)
    return name or code


# ── 初始化 ──
bus = ContextBus()
registry = AgentRegistry()

graph, agents = build_daily_graph(bus, registry)
compiled_graph = graph.compile()

# 初始化数据库
init_db()

# ── 管道状态 ──
pipeline_status = {
    "running": False,
    "current": "",
    "progress": 0,
    "logs": [],
    "results": {},
    "agents_status": {r.value: "idle" for r in AgentRole},
    "history": [],
}

market_service = MarketService()


def _log(agent, msg, color="36"):
    t = datetime.now().strftime("%H:%M:%S")
    print(f"\033[1;{color}m[{t}] [{agent}]\033[0m {msg}", flush=True)


def _make_node_status_key(node_name: str) -> str:
    """将 dag 节点名映射到 AgentRole 枚举值"""
    mapping = {
        "data": AgentRole.DATA.value,
        "opinion": AgentRole.OPINION.value,
        "analysis": AgentRole.ANALYSIS.value,
        "strategy": AgentRole.STRATEGY.value,
        "risk": AgentRole.RISK.value,
        "execution": AgentRole.EXECUTION.value,
    }
    return mapping.get(node_name, node_name)


def _on_node_start(node_name: str):
    label = NODE_LABELS.get(node_name, node_name)
    color = NODE_COLORS.get(node_name, "36")
    pipeline_status["current"] = label
    status_key = _make_node_status_key(node_name)
    pipeline_status["agents_status"][status_key] = "running"
    _log(label, "▶ 开始执行 ...", color)


def _on_node_done(node_name: str, error: Optional[str] = None):
    label = NODE_LABELS.get(node_name, node_name)
    color = NODE_COLORS.get(node_name, "36")
    status_key = _make_node_status_key(node_name)

    if error:
        pipeline_status["agents_status"][status_key] = "failed"
        pipeline_status["logs"].append(f"❌ {label} 失败: {error}")
        _log(label, f"✗ 失败 {error}", "31")
    else:
        pipeline_status["agents_status"][status_key] = "done"
        pipeline_status["logs"].append(f"✅ {label} 完成")
        _log(label, "✓ 完成", color)

    # 更新进度
    total = compiled_graph.total_nodes
    done_count = sum(
        1 for s in pipeline_status["agents_status"].values() if s in ("done", "failed")
    )
    pipeline_status["progress"] = int((done_count / total) * 100)


def run_pipeline():
    global pipeline_status
    pipeline_status["running"] = True
    pipeline_status["progress"] = 0
    pipeline_status["logs"] = []
    pipeline_status["results"] = {}

    _log("管道", "═══════════════════════════════════════", "35")
    _log("管道", f"天途投研 Agent 全流程开始 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]", "35")
    _log("管道", f"拓扑层级: {compiled_graph.levels}", "35")
    _log("管道", "═══════════════════════════════════════", "35")

    ctx = {}

    try:
        # 执行 DAG — Data + Opinion 并行，后续串行
        compiled_graph.invoke(
            ctx,
            on_node_start=_on_node_start,
            on_node_done=_on_node_done,
        )

        pipeline_status["results"] = _clean_ctx(ctx)

        signals_count = len(ctx.get("signals", []))
        stock_count = ctx.get("stock_count", 0)
        pipeline_status["history"].append({
            "time": datetime.now().isoformat(),
            "signals": signals_count,
            "stock_count": stock_count,
        })

        _log("管道", "═══════════════════════════════════════", "35")
        _log("管道", f"全流程完成 | 信号: {signals_count} 条", "32")
        _log("管道", "═══════════════════════════════════════", "35")

    except Exception as e:
        _log("管道", f"管道异常: {e}", "31")
        pipeline_status["logs"].append(f"🔥 管道异常: {e}")
    finally:
        pipeline_status["running"] = False
        pipeline_status["progress"] = 100
        pipeline_status["current"] = "全部完成"


def _clean_ctx(ctx: dict) -> dict:
    """清理上下文，转换为可序列化的数据"""
    out = {}
    for k, v in ctx.items():
        try:
            json.dumps(v, ensure_ascii=False)
            out[k] = v
        except (TypeError, ValueError):
            if hasattr(v, "to_dict"):
                out[k] = v.to_dict(orient="records")
            elif hasattr(v, "tolist"):
                out[k] = v.tolist()
            else:
                out[k] = str(v)
    return out


# ── Flask App ──
app = Flask(__name__)


@app.route("/")
def index():
    return make_response(open(os.path.join(os.path.dirname(__file__), "web", "index.html"), encoding="utf-8").read())


@app.route("/api/run", methods=["POST"])
def api_run():
    if pipeline_status["running"]:
        return jsonify({"error": "已有管道在运行中"}), 429
    t = threading.Thread(target=run_pipeline, daemon=True)
    t.start()
    return jsonify({"status": "started"})


@app.route("/api/status")
def api_status():
    return jsonify(pipeline_status)


@app.route("/api/agents")
def api_agents():
    return jsonify({
        "agents": [
            {
                "name": getattr(agents.get(role, ""), "name", role),
                "role": role,
                "status": pipeline_status["agents_status"].get(role, "idle"),
            }
            for role in AgentRole
        ]
    })


@app.route("/api/signals")
def api_signals():
    return jsonify({"signals": pipeline_status["results"].get("signals", [])})


@app.route("/api/opinion")
def api_opinion():
    return jsonify({
        "hot_topics": pipeline_status["results"].get("hot_topics", []),
        "heat_ranking": pipeline_status["results"].get("heat_ranking", []),
        "opinion_alerts": pipeline_status["results"].get("opinion_alerts", []),
    })


@app.route("/api/reports")
def api_reports():
    return jsonify({"reports": pipeline_status["results"].get("llm_reports", [])})


@app.route("/api/sectors")
def api_sectors():
    sectors = pipeline_status["results"].get("hot_sectors", [])
    # 用 BUILTIN_NAMES 替换代码名称
    for sec in sectors:
        for s in sec.get("stocks", []):
            name = s.get("name", "")
            if "." in name or name == s.get("ts_code", ""):
                s["name"] = _lookup_stock_name(s.get("ts_code", ""))
    return jsonify({"sectors": sectors})


@app.route("/api/account")
def api_account():
    """账户持仓数据"""
    from agents.account_agent import AccountAgent
    agent = AccountAgent(bus, registry)
    # 用最近一次管道结果作为行情数据
    ctx = dict(pipeline_status["results"])
    try:
        agent._execute(ctx)
        return jsonify(ctx.get("account", {}))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


_backtest_cache = {}


@app.route("/api/backtest")
def api_backtest():
    if _backtest_cache:
        return jsonify(_backtest_cache)

    import threading
    t = threading.Thread(target=_run_backtest, daemon=True)
    t.start()
    t.join(timeout=120)
    return jsonify(_backtest_cache if _backtest_cache else {"status": "running"})


@app.route("/api/backtest/status")
def api_backtest_status():
    return jsonify(_backtest_cache if _backtest_cache else {"status": "pending"})


def _run_backtest():
    global _backtest_cache
    from agents.strategy_agent.backtester import Backtester, generate_mock_data
    from agents.strategy_agent.backtest_strategy import multi_factor_strategy
    data = generate_mock_data(days=1250, stock_count=100)
    bt = Backtester(initial_capital=1_000_000)
    result = bt.run(data, multi_factor_strategy)
    if "daily_nav" in result:
        nav = result["daily_nav"]
        step = max(1, len(nav) // 500)
        result["daily_nav"] = [nav[i] for i in range(0, len(nav), step)]
    if "trades" in result:
        result["trades"] = result["trades"][-100:]
    result["status"] = "done"
    _backtest_cache = result


# ── 市场全貌 + 重点关注 ──

@app.route("/api/market-overview")
def api_market_overview():
    return jsonify(market_service.get_market_overview())


@app.route("/api/market-overview/status")
def api_market_overview_status():
    return jsonify(market_service.get_market_overview_status())


@app.route("/api/market-overview/load", methods=["POST"])
def api_market_overview_load():
    if market_service._overview_loading:
        return jsonify({"status": "already_loading"})
    t = threading.Thread(target=market_service.load_market_overview, daemon=True)
    t.start()
    return jsonify({"status": "started"})


@app.route("/api/watchlist")
def api_watchlist():
    try:
        from storage.db import get_db
        db = get_db()
        rows = db.execute("SELECT ts_code, stock_name, added_at FROM watchlist ORDER BY added_at DESC").fetchall()
        items = []
        for r in rows:
            name = r[1]
            # 修正名称：如果名称是代码或为空，重新查找
            if not name or name == r[0] or "." not in name and name.isdigit():
                name = _lookup_stock_name(r[0])
                # 同时更新数据库
                try:
                    db.execute("UPDATE watchlist SET stock_name=? WHERE ts_code=?", (name, r[0]))
                    db.commit()
                except Exception:
                    pass
            items.append({"ts_code": r[0], "stock_name": name, "added_at": r[2]})
        return jsonify({"watchlist": items})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/watchlist", methods=["POST"])
def api_watchlist_add():
    data = request.json or {}
    ts_code = data.get("ts_code", "").strip()
    stock_name = data.get("stock_name", "").strip()
    if not ts_code:
        return jsonify({"error": "ts_code 不能为空"}), 400
    # 规范化代码：600519 → 600519.SH
    ts_code = _normalize_ts_code(ts_code)
    if not stock_name or stock_name == ts_code or stock_name == data.get("ts_code", "").strip():
        stock_name = _lookup_stock_name(ts_code)
    try:
        from storage.db import get_db
        db = get_db()
        db.execute(
            "INSERT OR REPLACE INTO watchlist (ts_code, stock_name, added_at) VALUES (?,?,?)",
            (ts_code, stock_name, datetime.now().isoformat())
        )
        db.commit()
        return jsonify({"status": "ok", "ts_code": ts_code, "stock_name": stock_name})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/watchlist/<path:ts_code>", methods=["DELETE"])
def api_watchlist_remove(ts_code):
    try:
        from storage.db import get_db
        db = get_db()
        db.execute("DELETE FROM watchlist WHERE ts_code=?", (ts_code,))
        db.commit()
        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/watchlist/analyze/<path:ts_code>")
def api_watchlist_analyze(ts_code):
    try:
        ts_code = _normalize_ts_code(ts_code)
        result = market_service.analyze_stock(ts_code)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.WARNING)

    port = int(os.environ.get("FLASK_PORT", 8888))
    print("\033[1;35m" + "=" * 60)
    print(f"  天途 A 股多因子投研 Agent (LangGraph DAG)")
    print(f"  打开浏览器访问: http://localhost:{port}")
    print(f"  拓扑层级: {compiled_graph.levels}")
    print(f"  Level 0 并行: Data + Opinion")
    print("=" * 60 + "\033[0m")
    app.run(host="0.0.0.0", port=port, debug=False)
