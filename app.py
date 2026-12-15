"""웹 서버. 실행: python app.py → http://127.0.0.1:5000"""
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

import chatbot  # noqa: E402  (.env를 먼저 읽은 뒤 불러온다)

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
    gov = chatbot._gov
    return jsonify({"server": chatbot.llm.available(),
                    "gov_count": gov.n if gov else 0,
                    "gov_date": (gov.collected_at[:10] if gov else "")})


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
