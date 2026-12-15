"""같은 질문은 LLM을 다시 호출하지 않고 저장된 답을 돌려준다 (토큰 절약)."""
import re
import threading
import time

TTL_SECONDS = 60 * 60
MAX_ITEMS = 200
_store: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()   # 서버가 여러 요청을 동시에 처리하므로 저장소 접근을 한 번에 하나씩만


def make_key(message: str) -> str:
    return re.sub(r"\s+", "", message.lower())


def get(key: str):
    with _lock:
        item = _store.get(key)
        if not item:
            return None
        saved_at, value = item
        if time.time() - saved_at > TTL_SECONDS:
            _store.pop(key, None)
            return None
        return value


def put(key: str, value: dict) -> None:
    with _lock:
        if len(_store) >= MAX_ITEMS:
            oldest = min(_store, key=lambda k: _store[k][0])
            del _store[oldest]
        _store[key] = (time.time(), value)
