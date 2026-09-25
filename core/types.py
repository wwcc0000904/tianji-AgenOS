"""天途投研 Agent - 核心类型定义"""
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum, auto
from datetime import datetime


class AgentState(Enum):
    IDLE = auto()
    CLASSIFY = auto()
    PLAN = auto()
    EXECUTE = auto()
    VERIFY = auto()
    DONE = auto()
    PAUSED = auto()
    CANCELLED = auto()
    FAILED = auto()


class AgentRole(Enum):
    DATA = "数据 Agent"
    OPINION = "舆论 Agent"
    ANALYSIS = "分析 Agent"
    STRATEGY = "策略 Agent"
    RISK = "风控 Agent"
    EXECUTION = "执行 Agent"


@dataclass
class Task:
    id: str
    name: str
    agent: AgentRole
    status: str = "pending"  # pending/running/done/failed
    created_at: datetime = field(default_factory=datetime.now)
    finished_at: Optional[datetime] = None
    result: Any = None
    error: Optional[str] = None


@dataclass
class Message:
    sender: AgentRole
    receiver: Optional[AgentRole]  # None = broadcast
    topic: str
    payload: Any
    timestamp: datetime = field(default_factory=datetime.now)
    correlation_id: Optional[str] = None


@dataclass
class TradingSignal:
    stock: str
    code: str
    action: str  # 买入/卖出
    confidence: float
    price: float
    reason: str
    strategy: str = "多因子模型"
    risk_score: float = 0.0
    status: str = "pending"  # pending/confirmed/executed/cancelled


@dataclass
class StockData:
    ts_code: str
    trade_date: str
    open: float
    close: float
    high: float
    low: float
    vol: float
    amount: float
    pct_chg: float
