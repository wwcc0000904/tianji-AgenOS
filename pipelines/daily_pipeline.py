"""天途投研 Agent — LangGraph 每日全流程管道

数据流:
  DataAgent ──┐
               ├──▶ AnalysisAgent ──▶ StrategyAgent ──▶ RiskAgent ──▶ ExecutionAgent
  OpinionAgent ┘
"""

from core.dag_pipeline import StateGraph
from core.context_bus import ContextBus
from core.agent_registry import AgentRegistry
from agents.data_agent import DataAgent
from agents.opinion_agent import OpinionAgent
from agents.analysis_agent import AnalysisAgent
from agents.strategy_agent import StrategyAgent
from agents.risk_agent import RiskAgent
from agents.execution_agent import ExecutionAgent


def build_daily_graph(bus: ContextBus, registry: AgentRegistry) -> StateGraph:
    """构造每日投研 DAG"""

    # ── 实例化 Agent ──
    agents = {
        "data": DataAgent(bus, registry),
        "opinion": OpinionAgent(bus, registry),
        "analysis": AnalysisAgent(bus, registry),
        "strategy": StrategyAgent(bus, registry),
        "risk": RiskAgent(bus, registry),
        "execution": ExecutionAgent(bus, registry),
    }

    for a in agents.values():
        if a.role:
            registry.register(a.role, a)

    # ── 构建图 ──
    graph = StateGraph()

    graph.add_node("data", agents["data"].run)
    graph.add_node("opinion", agents["opinion"].run)
    graph.add_node("analysis", agents["analysis"].run)
    graph.add_node("strategy", agents["strategy"].run)
    graph.add_node("risk", agents["risk"].run)
    graph.add_node("execution", agents["execution"].run)

    # 依赖关系
    graph.add_edge("data", "analysis")       # 分析依赖数据
    graph.add_edge("opinion", "analysis")    # 分析依赖舆论
    graph.add_edge("analysis", "strategy")   # 策略依赖分析
    graph.add_edge("strategy", "risk")       # 风控依赖策略
    graph.add_edge("risk", "execution")      # 执行依赖风控

    return graph, agents


# 节点显示名称映射
NODE_LABELS = {
    "data": "数据 Agent",
    "opinion": "舆论 Agent",
    "analysis": "分析 Agent",
    "strategy": "策略 Agent",
    "risk": "风控 Agent",
    "execution": "执行 Agent",
}

# 节点颜色映射（ANSI）
NODE_COLORS = {
    "data": "34",
    "opinion": "33",
    "analysis": "35",
    "strategy": "36",
    "risk": "31",
    "execution": "32",
}
