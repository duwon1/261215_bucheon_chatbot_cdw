"""웹 서버. 실행: python app.py → http://127.0.0.1:5000"""
import os
import threading
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

import chatbot  # noqa: E402  (.env를 먼저 읽은 뒤 불러온다)
import collect  # noqa: E402
import gov  # noqa: E402

app = Flask(__name__)
total_tokens = 0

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
                    "data_key": bool(os.getenv("DATA_GO_KR_KEY"))})


# ---- 공공데이터 받기 (사이트 설정창에서 공공데이터포털 인증키를 넣으면 서버가 수집한다) ----
_job = {"state": "idle", "message": ""}     # idle | running | done | error
_job_lock = threading.Lock()


def _run_collect(key: str) -> None:
    def log(msg: str) -> None:
        _job["message"] = msg
    try:
        ok = collect.run(key, log)
        if ok:
            chatbot._gov = gov.load_index()          # 새 데이터로 바로 교체 (서버를 다시 켤 필요 없음)
            gi = chatbot._gov
            _job.update(state="done", message=f"완료: 혜택 {gi.n:,}건을 불러왔어요." if gi else "완료")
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
    if not _job_lock.acquire(blocking=False):
        return jsonify({"error": "이미 데이터를 받는 중이에요."}), 409
    _job.update(state="running", message="시작했어요…")
    threading.Thread(target=_run_collect, args=(key,), daemon=True).start()
    return jsonify({"ok": True})


@app.get("/api/collect/status")
def collect_status():
    return jsonify(_job)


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
    app.run(host="127.0.0.1", port=5000, debug=False)
