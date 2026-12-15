"""웹 서버. 실행: python app.py → http://127.0.0.1:5000

API 키(Groq/Gemini/공공데이터포털)는 모두 .env 에서만 읽는다. 사이트에는 키를 넣는 곳이 없다.
필수: 공공데이터포털 키(DATA_GO_KR_KEY) + AI 키(GROQ_API_KEY 또는 GEMINI_API_KEY 중 하나 이상). 없으면 오류를 보여 주고 시작하지 않는다.
공공데이터는 서버를 켤 때 한 번에 받아 오고(없거나 하루가 지났을 때만), 다 받은 뒤에 접속을 받는다.
"""
import os
import sys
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
_token_lock = threading.Lock()
STALE_SECONDS = 24 * 3600   # 받은 지 하루가 지나면 새로 받는다 (서버를 켤 때, 그리고 켜 둔 동안에도)
CHECK_INTERVAL = 3600       # 켜 둔 동안 1시간마다 날짜를 확인한다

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
    if len(_recent) > 1000:                     # 오래 켜 둬도 접속자 기록이 끝없이 쌓이지 않게 비운 것은 지운다
        for k in [k for k, v in _recent.items() if not v or now - v[-1] > RATE_WINDOW_SECONDS]:
            _recent.pop(k, None)
    return False


@app.get("/")
def index():
    return render_template("index.html")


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

    result = chatbot.answer(message, history)
    with _token_lock:
        total_tokens += result.get("tokens", 0)
        result["total_tokens"] = total_tokens
    return jsonify(result)


def _data_is_stale() -> bool:
    """공공데이터가 없거나 하루 넘게 지났으면 True."""
    gi = chatbot._gov
    if not gi or not gi.collected_at:
        return True
    try:
        return (time.time() - datetime.fromisoformat(gi.collected_at).timestamp()) > STALE_SECONDS
    except ValueError:
        return True


def check_env() -> list[str]:
    """필수 키가 빠졌으면 오류 문장 목록을 돌려준다. (키 값은 출력하지 않는다)"""
    errors = []
    if not os.getenv("DATA_GO_KR_KEY", "").strip():
        errors.append("공공데이터포털 인증키가 없습니다. .env 에 DATA_GO_KR_KEY=발급받은_키 를 넣어 주세요. (https://www.data.go.kr)")
    if not (os.getenv("GROQ_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()):
        errors.append("AI 키가 없습니다. .env 에 GROQ_API_KEY 또는 GEMINI_API_KEY 중 하나 이상을 넣어 주세요.")
    return errors


def download_public_data(show_bar: bool = True) -> None:
    """공공데이터가 없거나 하루가 지났으면 한 번에 받아 오고, 터미널에 진행률을 표시한다. 실패해도 서버는 계속 돈다."""
    key = os.getenv("DATA_GO_KR_KEY", "").strip()
    if not _data_is_stale():
        print(f"[공공데이터] 최신 데이터 {chatbot._gov.n:,}건 사용 (수집일 {chatbot._gov.collected_at[:10]})")
        return

    started = time.time()

    def progress(pct: float, msg: str) -> None:
        if not show_bar:                       # 켜 둔 동안 하는 갱신은 진행 막대를 찍지 않는다
            return
        done = int(pct / 5)
        elapsed = time.time() - started
        eta = f"약 {round(elapsed * (100 - pct) / pct)}초 남음" if pct >= 5 else "남은 시간 계산 중"
        sys.stdout.write(f"\r[공공데이터] [{'#' * done}{'-' * (20 - done)}] {pct:3.0f}%  {eta}  {msg}".ljust(100))
        sys.stdout.flush()

    print("[공공데이터] 정부24·복지로 혜택을 받아 오는 중입니다 (약 1분)…")
    try:
        ok = collect.run(key, lambda m: None, progress)
    except collect.AuthError as e:             # 고정 문구라 키가 섞이지 않는다
        print(f"\n[공공데이터] {e} .env 의 DATA_GO_KR_KEY 와 포털의 활용신청 상태를 확인하세요. 이전 데이터/샘플로 시작합니다.")
        return
    except Exception as e:                    # 키가 메시지에 섞이지 않도록 오류 종류만 알린다
        print(f"\n[공공데이터] 받지 못했어요 ({type(e).__name__}). 키와 활용신청 상태를 확인하세요. 이전 데이터/샘플로 시작합니다.")
        return
    if show_bar:
        print()
    if ok:
        chatbot._gov = gov.load_index()
        print(f"[공공데이터] 완료: {chatbot._gov.n:,}건 ({time.time() - started:.0f}초)")
    else:
        print("[공공데이터] 받지 못했어요. 이전 데이터/샘플로 시작합니다.")


def _daily_refresh_loop(stop: threading.Event | None = None) -> None:
    """서버를 켜 둔 동안에도 하루에 한 번 새로 받는다. 받는 중에도 질문은 계속 받을 수 있고, 끝나면 바로 교체된다.
    stop 이벤트를 켜면 멈춘다 (테스트용)."""
    stop = stop or threading.Event()
    while not stop.wait(CHECK_INTERVAL):
        try:
            download_public_data(show_bar=False)
        except Exception as e:
            print(f"[공공데이터] 자동 갱신 실패 ({type(e).__name__})")


if __name__ == "__main__":
    problems = check_env()
    if problems:
        print("\n[오류] 서버를 시작할 수 없습니다.")
        for p in problems:
            print(f"  - {p}")
        print("  (.env.example 을 복사해 .env 를 만들고 키를 채운 뒤 다시 실행하세요.)\n")
        sys.exit(1)
    download_public_data()                                           # 켤 때마다 날짜를 보고 필요하면 받는다
    threading.Thread(target=_daily_refresh_loop, daemon=True).start()  # 켜 둔 동안에는 하루에 한 번 자동 갱신
    app.run(host="127.0.0.1", port=5000, debug=False)
