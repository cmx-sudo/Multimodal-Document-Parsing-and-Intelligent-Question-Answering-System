"""
成本与延迟跟踪器

提供单例 CostTracker，用于在 RAG 管道中累加 API 调用的 token 与成本估算。
对齐开题报告 §三（四）评测指标 - 效率与成本部分。
"""

from dataclasses import dataclass, field
from typing import Dict, List
import threading

from evaluation.metrics import estimate_cost_rmb


@dataclass
class CallRecord:
    """单次模型调用的记录"""

    model: str
    tokens: int
    latency_ms: float
    purpose: str = "generation"  # generation / tagging / embedding / rerank

    @property
    def cost_rmb(self) -> float:
        return estimate_cost_rmb(self.model, self.tokens)


class CostTracker:
    """线程安全的成本跟踪器"""

    def __init__(self):
        self._records: List[CallRecord] = []
        self._lock = threading.Lock()

    def add(
        self,
        model: str,
        tokens: int,
        latency_ms: float,
        purpose: str = "generation",
    ):
        with self._lock:
            self._records.append(
                CallRecord(
                    model=model,
                    tokens=tokens,
                    latency_ms=latency_ms,
                    purpose=purpose,
                )
            )

    def reset(self):
        with self._lock:
            self._records.clear()

    @property
    def total_tokens(self) -> int:
        return sum(r.tokens for r in self._records)

    @property
    def total_cost_rmb(self) -> float:
        return sum(r.cost_rmb for r in self._records)

    @property
    def total_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self._records)

    def breakdown(self) -> Dict[str, Dict[str, float]]:
        """按 purpose 聚合"""
        result: Dict[str, Dict[str, float]] = {}
        for r in self._records:
            bucket = result.setdefault(
                r.purpose,
                {"tokens": 0, "cost_rmb": 0.0, "latency_ms": 0.0, "calls": 0},
            )
            bucket["tokens"] += r.tokens
            bucket["cost_rmb"] += r.cost_rmb
            bucket["latency_ms"] += r.latency_ms
            bucket["calls"] += 1
        return result


_global_tracker = CostTracker()


def get_tracker() -> CostTracker:
    return _global_tracker
