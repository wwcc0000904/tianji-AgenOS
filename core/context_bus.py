"""天途投研 Agent - 上下文总线"""
from typing import Dict, List, Callable, Optional
from collections import defaultdict
from datetime import datetime
from core.types import AgentRole, Message


class ContextBus:
    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._messages: List[Message] = []
        self._ctx: Dict = {}

    @property
    def context(self) -> Dict:
        return self._ctx

    def publish(self, msg: Message):
        self._messages.append(msg)
        topic = msg.topic
        for cb in self._subscribers.get(topic, []):
            try:
                cb(msg)
            except Exception as e:
                print(f"[ContextBus] subscriber error on '{topic}': {e}")
        # Also broadcast to wildcard subscribers
        for cb in self._subscribers.get("*", []):
            try:
                cb(msg)
            except Exception as e:
                print(f"[ContextBus] wildcard subscriber error: {e}")

    def subscribe(self, topic: str, callback: Callable):
        self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callable):
        if callback in self._subscribers.get(topic, []):
            self._subscribers[topic].remove(callback)

    def get_messages(self, topic: Optional[str] = None, limit: int = 50) -> List[Message]:
        if topic:
            return [m for m in self._messages if m.topic == topic][-limit:]
        return self._messages[-limit:]

    def update_context(self, key: str, value):
        self._ctx[key] = value

    def get_context(self, key: str, default=None):
        return self._ctx.get(key, default)

    def clear(self):
        self._messages.clear()
        self._ctx.clear()
