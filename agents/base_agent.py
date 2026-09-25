"""天途投研 Agent - 抽象基类"""
import time, sys, traceback
from datetime import datetime
from core.types import AgentState, AgentRole, Message
from core.state_machine import StateMachine
from core.context_bus import ContextBus


class BaseAgent:
    name = "BaseAgent"
    role = None  # AgentRole

    def __init__(self, bus: ContextBus, registry=None):
        self.bus = bus
        self.registry = registry
        self.sm = StateMachine()
        self._log_colors = {"init": "33", "info": "36", "ok": "32", "warn": "31", "step": "35"}

    def log(self, msg, level="info"):
        t = datetime.now().strftime("%H:%M:%S")
        c = self._log_colors.get(level, "36")
        print(f"\033[1;{c}m[{t}] [{self.name}]\033[0m {msg}", flush=True)

    def run(self, ctx: dict) -> dict:
        """完整执行周期: plan -> execute -> verify"""
        self.sm.reset()
        self.sm.transition(AgentState.CLASSIFY, "start")
        self.sm.transition(AgentState.PLAN, "plan")
        self.log("启动...", "init")
        try:
            self.sm.transition(AgentState.EXECUTE, "execute")
            result = self._execute(ctx)
            self.sm.transition(AgentState.VERIFY, "verify")
            self.log("完成 ✓", "ok")
            self.sm.transition(AgentState.DONE, "done")
            if self.registry and self.role:
                self.registry.set_status(self.role, "done")
            return result
        except Exception as e:
            self.log(f"失败 ✗ {e}", "warn")
            traceback.print_exc()
            self.sm.transition(AgentState.FAILED, str(e))
            if self.registry and self.role:
                self.registry.set_status(self.role, "failed")
            raise

    def _execute(self, ctx: dict) -> dict:
        raise NotImplementedError
