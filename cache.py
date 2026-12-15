"""같은 질문은 LLM을 다시 호출하지 않고 저장된 답을 돌려준다 (토큰 절약)."""
import re
import time

TTL_SECONDS = 60 * 60
MAX_ITEMS = 200
_store: dict[str, tuple[float, dict]] = {}


def make_key(message: str) -> str:
    return re.sub(r"\s+", "", message.lower())


def get(key: str):
    item = _store.get(key)
    if not item:
        return None
    saved_at, value = item
    if time.time() - saved_at > TTL_SECONDS:
        del _store[key]
        return None
    return value


def put(key: str, value: dict) -> None:
    if len(_store) >= MAX_ITEMS:
        oldest = min(_store, key=lambda k: _store[k][0])
        del _store[oldest]
    _store[key] = (time.time(), value)
