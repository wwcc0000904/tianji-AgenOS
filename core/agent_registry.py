"""天途投研 Agent - 代理注册表"""
from typing import Dict, Optional, List
from datetime import datetime
from core.types import AgentRole


class AgentRegistry:
    def __init__(self):
        self._agents: Dict[AgentRole, dict] = {}

    def register(self, role: AgentRole, instance, metadata: dict = None):
        self._agents[role] = {
            "instance": instance,
            "role": role,
            "registered_at": datetime.now(),
            "status": "idle",
            "metadata": metadata or {},
        }

    def unregister(self, role: AgentRole):
        self._agents.pop(role, None)

    def get(self, role: AgentRole) -> Optional[dict]:
        return self._agents.get(role)

    def get_instance(self, role: AgentRole):
        agent = self._agents.get(role)
        return agent["instance"] if agent else None

    def list_agents(self) -> List[Dict]:
        return [
            {"role": v["role"].value, "status": v["status"], "registered_at": v["registered_at"]}
            for v in self._agents.values()
        ]

    def set_status(self, role: AgentRole, status: str):
        if role in self._agents:
            self._agents[role]["status"] = status

    @property
    def count(self) -> int:
        return len(self._agents)
