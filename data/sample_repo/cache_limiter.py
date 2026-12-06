"""Session Cache & Rate Limiter Module."""

import random
from typing import Dict, Tuple


def build_cache_key(tenant_id: str, session_id: str, version: str = "v2") -> str:
    return f"{version}:{tenant_id}:session:{session_id}"


def compute_jittered_ttl(base_seconds: int = 300, max_jitter_seconds: int = 60) -> int:
    return base_seconds + random.randint(0, max_jitter_seconds)


class TokenBucket:
    def __init__(self, capacity: int = 60, refill_per_sec: float = 1.0) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self._buckets: Dict[str, Tuple[float, float]] = {}

    def allow(self, key: str, now_ts: float) -> bool:
        tokens, last = self._buckets.get(key, (float(self.capacity), now_ts))
        elapsed = max(0.0, now_ts - last)
        tokens = min(float(self.capacity), tokens + elapsed * self.refill_per_sec)
        if tokens < 1.0:
            self._buckets[key] = (tokens, now_ts)
            return False
        self._buckets[key] = (tokens - 1.0, now_ts)
        return True
