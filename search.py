"""혜택 데이터 검색 (LLM 호출 전에 관련 항목만 추려 토큰을 절약한다)."""
import json
import re
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "benefits.json"
MIN_SCORE = 2.0


def load_benefits() -> list[dict]:
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def _squash(text: str) -> str:
    """공백을 없애고 소문자로 바꾼다 ('혼자 아이'와 '혼자아이'를 같게 본다)."""
    return re.sub(r"\s+", "", text.lower())


def _bigrams(text: str) -> set[str]:
    s = _squash(text)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def search(query: str, benefits: list[dict], top_k: int = 3) -> list[dict]:
    """키워드 일치(가중치 3, 긴 키워드일수록 가산)와 이름·대상 글자 겹침으로 점수를 매긴다."""
    q = _squash(query)
    q_bigrams = _bigrams(query)
    scored = []
    for b in benefits:
        score = 0.0
        for kw in b["keywords"] + [b["name"]]:
            k = _squash(kw)
            if k and k in q:
                score += 3 + min(len(k), 6) * 0.1   # 구체적인(긴) 키워드를 더 신뢰
        score += len(q_bigrams & _bigrams(b["name"] + " " + b["target"])) * 0.3
        if score >= MIN_SCORE:
            scored.append((score, b))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [b for _, b in scored[:top_k]]
