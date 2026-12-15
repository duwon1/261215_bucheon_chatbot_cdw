"""웹 서버. 실행: python app.py → http://127.0.0.1:5000"""
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

import chatbot  # noqa: E402  (.env를 먼저 읽은 뒤 불러온다)
import collect  # noqa: E402
import gov  # noqa: E402

app = Flask(__name__)
total_tokens = 0
STALE_SECONDS = 24 * 3600   # 공공데이터는 하루가 지나면 조용히 새로 받는다

# 한 사용자가 토큰을 다 쓰지 못하게 1분당 요청 수를 제한한다
RATE_LIMIT = 20
RATE_WINDOW_SECONDS = 60
_recent: dict[str, deque] = defaultdict(deque)


def _rate_limited(ip: str) -> bool:
    now = time.time()
    q = _recent[ip]
    while q and now - q[0] > RATE_WINDOW_SECONDS:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/config")
def config():
    """서버(.env)에 AI 키가 설정돼 있는지만 알려 준다. 키 값은 절대 보내지 않는다."""
    gi = chatbot._gov
    return jsonify({"server": chatbot.llm.available(),
                    "gov_count": gi.n if gi else 0,
                    "gov_date": (gi.collected_at[:10] if gi else ""),
                    "data_key": bool(os.getenv("DATA_GO_KR_KEY")),
                    "collecting": _job["state"] == "running"})


# ---- 공공데이터 받기 (사이트 설정창에서 공공데이터포털 인증키를 넣으면 서버가 수집한다) ----
_job = {"state": "idle", "message": "", "percent": 0, "started": 0.0}     # idle | running | done | error
_job_lock = threading.Lock()


def _run_collect(key: str) -> None:
    def log(msg: str) -> None:
        pass                                           # 자세한 로그 대신 아래 progress로 화면에 알린다

    def progress(percent: float, msg: str) -> None:
        _job["percent"] = round(percent, 1)
        _job["message"] = msg
    try:
        ok = collect.run(key, log, progress)
        if ok:
            chatbot._gov = gov.load_index()          # 새 데이터로 바로 교체 (서버를 다시 켤 필요 없음)
            gi = chatbot._gov
            _job.update(state="done", percent=100, message=f"혜택 {gi.n:,}건을 불러왔어요." if gi else "완료")
        else:
            _job.update(state="error", message=_job["message"] or "수집에 실패했어요.")
    except Exception as e:                           # 키가 메시지에 섞이지 않도록 종류만 알린다
        _job.update(state="error", message=f"수집에 실패했어요. 인증키·활용신청 상태를 확인해 주세요. ({type(e).__name__})")
    finally:
        _job_lock.release()


@app.post("/api/collect")
def start_collect():
    if _rate_limited(request.remote_addr or "unknown"):
        return jsonify({"error": "요청이 너무 많아요. 잠시 후 다시 시도해 주세요."}), 429
    key = request.headers.get("X-Data-Key", "").strip()[:300] or os.getenv("DATA_GO_KR_KEY", "")
    if not key:
        return jsonify({"error": "공공데이터포털 인증키를 먼저 입력해 주세요."}), 400
    if not _data_is_stale():
        return jsonify({"ok": True, "skipped": "최신 데이터가 이미 있어요."})
    if not _start_collect_thread(key):
        return jsonify({"ok": True, "skipped": "이미 받는 중이에요."})
    return jsonify({"ok": True})


@app.get("/api/collect/status")
def collect_status():
    elapsed = time.time() - _job["started"] if _job["state"] == "running" else 0
    pct = _job["percent"]
    # 지금까지 걸린 시간으로 남은 시간을 어림한다 (진행률이 5%는 넘어야 의미가 있다)
    eta = round(elapsed * (100 - pct) / pct) if _job["state"] == "running" and pct >= 5 else None
    return jsonify({"state": _job["state"], "message": _job["message"], "percent": pct, "eta": eta})


def _start_collect_thread(key: str) -> bool:
    if not _job_lock.acquire(blocking=False):
        return False
    _job.update(state="running", message="시작하는 중…", percent=0, started=time.time())
    threading.Thread(target=_run_collect, args=(key,), daemon=True).start()
    return True


def _data_is_stale() -> bool:
    """공공데이터가 없거나 하루 넘게 지났으면 True (이때 서버가 조용히 새로 받아 온다)."""
    gi = chatbot._gov
    if not gi or not gi.collected_at:
        return True
    try:
        return (time.time() - datetime.fromisoformat(gi.collected_at).timestamp()) > STALE_SECONDS
    except ValueError:
        return True


@app.post("/api/chat")
def chat():
    global total_tokens
    if _rate_limited(request.remote_addr or "unknown"):
        return jsonify({"error": "요청이 너무 많아요. 잠시 후 다시 시도해 주세요."}), 429

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "잘못된 요청입니다."}), 400
    message = data.get("message", "")
    history = data.get("history", [])
    if not isinstance(message, str) or not isinstance(history, list):
        return jsonify({"error": "잘못된 요청입니다."}), 400

    # 사이트 설정창에서 입력한 키 (저장하거나 기록하지 않고 이 요청에만 쓴다)
    keys = {"groq": request.headers.get("X-Groq-Key", ""), "gemini": request.headers.get("X-Gemini-Key", "")}
    result = chatbot.answer(message, history, keys)
    total_tokens += result.get("tokens", 0)
    result["total_tokens"] = total_tokens
    return jsonify(result)


if __name__ == "__main__":
    # 서버 키(.env)가 있으면 시작할 때 필요한 만큼만 뒤에서 조용히 받아 온다 (화면에는 아무 버튼도 없다)
    _env_key = os.getenv("DATA_GO_KR_KEY", "").strip()
    if _env_key and _data_is_stale():
        _start_collect_thread(_env_key)
    app.run(host="127.0.0.1", port=5000, debug=False)
