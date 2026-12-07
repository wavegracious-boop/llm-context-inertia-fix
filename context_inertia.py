from dataclasses import dataclass, field
from typing import List, Dict
import math

@dataclass
class Turn:
    role: str
    content: str
    topic_vector: List[float]

@dataclass
class ContextManager:
    """Mitigates LLM context inertia by detecting topic shifts and pruning stale attention anchors."""
    similarity_threshold: float = 0.65
    max_active_turns: int = 6
    history: List[Turn] = field(default_factory=list)
    pinned_system_rules: List[str] = field(default_factory=list)

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / norm if norm else 0.0

    def ingest_turn(self, turn: Turn) -> Dict[str, object]:
        reset_triggered = False
        if self.history:
            sim = self._cosine_similarity(self.history[-1].topic_vector, turn.topic_vector)
            if sim < self.similarity_threshold:
                self.history.clear()
                reset_triggered = True
        self.history.append(turn)
        if len(self.history) > self.max_active_turns:
            self.history = self.history[-self.max_active_turns:]
        return {"reset_triggered": reset_triggered, "active_context_turns": len(self.history), "pinned_rules": len(self.pinned_system_rules)}
