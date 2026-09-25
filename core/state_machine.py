"""天途投研 Agent - 状态机"""
from core.types import AgentState


class StateMachine:
    VALID_TRANSITIONS = {
        AgentState.IDLE: [AgentState.CLASSIFY, AgentState.DONE, AgentState.CANCELLED],
        AgentState.CLASSIFY: [AgentState.PLAN, AgentState.DONE, AgentState.PAUSED, AgentState.CANCELLED],
        AgentState.PLAN: [AgentState.EXECUTE, AgentState.DONE, AgentState.CANCELLED],
        AgentState.EXECUTE: [AgentState.VERIFY, AgentState.PAUSED, AgentState.FAILED],
        AgentState.VERIFY: [AgentState.DONE, AgentState.PLAN, AgentState.CANCELLED, AgentState.FAILED],
        AgentState.DONE: [],
        AgentState.PAUSED: [AgentState.IDLE, AgentState.PLAN, AgentState.CANCELLED],
        AgentState.CANCELLED: [],
        AgentState.FAILED: [AgentState.IDLE, AgentState.PLAN],
    }

    def __init__(self, initial: AgentState = AgentState.IDLE):
        self._state = initial
        self._history = [(initial, "init", None)]

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def history(self):
        return list(self._history)

    def transition(self, target: AgentState, reason: str = None) -> bool:
        if target in self.VALID_TRANSITIONS.get(self._state, []):
            self._history.append((target, reason, self._state))
            self._state = target
            return True
        return False

    def can_transition_to(self, target: AgentState) -> bool:
        return target in self.VALID_TRANSITIONS.get(self._state, [])

    def reset(self):
        self._state = AgentState.IDLE
        self._history = [(AgentState.IDLE, "reset", None)]
