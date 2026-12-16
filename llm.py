"""LLM 호출 (Groq, Google Gemini).

- 키는 서버의 .env 에서 읽는다. (사이트에는 키 입력창이 없다. keys 인자는 요청마다 키를 넘길 수 있게
  남겨 둔 것이며, 넘겨진 키가 있으면 .env 키보다 먼저 시도한다.)
- Groq → Gemini 순서로 시도하고, 모델이 실패(한도 초과 등)하면 대체 모델로 넘어간다.
- 쓸 수 있는 키가 하나도 없거나 모두 실패하면 LLMUnavailable → 챗봇은 'AI 없이 검색 결과만' 보여 준다.
"""
import json
import os
import urllib.error
import urllib.request

MAX_OUTPUT_TOKENS = 400
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMUnavailable(Exception):
    """모든 호출이 실패했거나 사용할 키가 없을 때 발생."""


def _clean(key) -> str:
    return key.strip() if isinstance(key, str) and len(key.strip()) <= 200 else ""


def _candidates(keys: dict | None, name: str, env: str) -> list[str]:
    """사용자가 넣은 키를 먼저, 서버 .env 키를 그다음에 시도한다 (사용자 키가 틀려도 서버 키로 계속 동작)."""
    user = _clean((keys or {}).get(name))
    server = _clean(os.getenv(env))
    return [k for k in dict.fromkeys([user, server]) if k]


def resolve_keys(keys: dict | None) -> dict:
    """우선 시도할 키를 돌려준다. 없으면 빈 문자열."""
    return {"groq": next(iter(_candidates(keys, "groq", "GROQ_API_KEY")), ""),
            "gemini": next(iter(_candidates(keys, "gemini", "GEMINI_API_KEY")), "")}


def _groq_models() -> list[str]:
    primary = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    fallback = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
    return list(dict.fromkeys([primary, fallback]))


def _gemini_models() -> list[str]:
    primary = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")
    return list(dict.fromkeys([primary, fallback]))


def _call_groq(api_key: str, model: str, messages: list[dict], max_tokens: int) -> tuple[str, int]:
    from groq import Groq  # 키가 없는 환경에서도 앱이 뜨도록 필요할 때 불러온다

    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}  # 추론 토큰 절약
    resp = Groq(api_key=api_key).chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=0.2, **extra)
    text = resp.choices[0].message.content
    if not text:
        raise RuntimeError("빈 응답")
    return text, (resp.usage.total_tokens if resp.usage else 0)


def _call_gemini(api_key: str, model: str, messages: list[dict], max_tokens: int) -> tuple[str, int]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages if m["role"] != "system"]
    config = {"maxOutputTokens": max_tokens, "temperature": 0.2}
    if "flash" in model:
        config["thinkingConfig"] = {"thinkingBudget": 0}   # 생각 토큰 절약
    body = {"contents": contents, "generationConfig": config}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    req = urllib.request.Request(
        GEMINI_URL.format(model=model), data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    parts = data["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts)
    if not text:
        raise RuntimeError("빈 응답")
    return text, int(data.get("usageMetadata", {}).get("totalTokenCount", 0))


def chat(messages: list[dict], max_tokens: int = MAX_OUTPUT_TOKENS,
         keys: dict | None = None) -> tuple[str, int, str]:
    """(답변, 사용 토큰, 사용 모델)을 반환한다."""
    attempts = []
    for key in _candidates(keys, "groq", "GROQ_API_KEY"):
        attempts += [(_call_groq, key, m, f"groq:{m}") for m in _groq_models()]
    for key in _candidates(keys, "gemini", "GEMINI_API_KEY"):
        attempts += [(_call_gemini, key, m, f"gemini:{m}") for m in _gemini_models()]
    if not attempts:
        raise LLMUnavailable("Groq 또는 Gemini API 키가 없습니다.")

    last_error = None
    for fn, key, model, label in attempts:
        try:
            text, tokens = fn(key, model, messages, max_tokens)
            return text, tokens, label
        except Exception as e:  # 한도 초과(429), 잘못된 키, 모델 오류 모두 다음 후보로
            last_error = e
    # 키 값이 오류 문구에 섞이지 않도록 종류만 전달한다
    raise LLMUnavailable(type(last_error).__name__)


def available(keys: dict | None = None) -> dict:
    """어떤 공급자의 키가 있는지 (값은 절대 돌려주지 않는다)."""
    k = resolve_keys(keys)
    return {"groq": bool(k["groq"]), "gemini": bool(k["gemini"])}
