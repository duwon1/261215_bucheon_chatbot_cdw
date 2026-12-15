"""실행: python -m unittest discover -s tests -v   (AI는 가짜로 대체하므로 API 키가 필요 없다)"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cache  # noqa: E402
import chatbot  # noqa: E402
import llm  # noqa: E402
from search import load_benefits, search  # noqa: E402

BENEFITS = load_benefits()

# 질문 → 결과에 반드시 들어가야 하는 혜택 이름의 일부
SEARCH_CASES = {
    "대학생인데 등록금이 너무 부담돼요": "국가장학금",
    "취업 준비 중인데 받을 수 있는 지원 알려줘": "국민취업지원제도",
    "아기가 태어났어요": "첫만남이용권",
    "혼자 아이 키우는데 지원 있나요?": "한부모",
    "자영업하다 폐업했는데 도움받을 수 있어?": "희망리턴",
    "65세 넘은 우리 어머니 받을 수 있는 거 있어?": "기초연금",
    "퇴사했는데 실업급여 받을 수 있나요": "실업급여",
    "임신했어요 병원비 지원 있나요": "국민행복카드",
    "겨울에 난방비가 너무 많이 나와요": "에너지바우처",
    "전세사기 당한 것 같아요": "전세사기",
    "빚 때문에 힘들어요": "채무조정",
    "부모님이 치매가 의심돼요": "치매",
    "육아휴직 급여 알려줘": "육아휴직",
    "장애인연금 신청하려면": "장애인연금",
    "수술비가 너무 많이 나왔어요": "재난적의료비",
}
# 키워드 검색에서는 아무것도 나오면 안 되는 질문 (오탐 방지)
NO_HIT_CASES = [
    "오늘 날씨 어때",
    "비트코인 추천해줘",
    "21세 모집 공고 알려줘",              # '1세'가 '21세'에 걸리면 안 됨
    "창업 아이디어 추천해줘",              # '아이'가 '아이디어'에 걸리면 안 됨
]


class SearchTests(unittest.TestCase):
    def test_expected_benefit_is_found(self):
        for q, expected in SEARCH_CASES.items():
            with self.subTest(q=q):
                names = [b["name"] for b in search(q, BENEFITS)]
                self.assertTrue(any(expected in n for n in names), f"{q!r} → {names}")

    def test_no_false_positive(self):
        for q in NO_HIT_CASES:
            with self.subTest(q=q):
                names = [b["name"] for b in search(q, BENEFITS)]
                # 창업은 소상공인 정책자금 키워드라 허용, 그 외 엉뚱한 혜택이 나오면 안 된다
                bad = [n for n in names if "소상공인" not in n]
                self.assertEqual(bad, [], f"{q!r} → {names}")

    def test_data_fields(self):
        required = {"name", "category", "target", "region", "summary", "how_to_apply", "link", "keywords"}
        for b in BENEFITS:
            with self.subTest(name=b["name"]):
                self.assertTrue(required <= set(b), "필수 필드 누락")
                self.assertTrue(b["link"].startswith("https://"))
                self.assertTrue(b["keywords"])


class ChatbotFlowTests(unittest.TestCase):
    def setUp(self):
        cache._store.clear()

    def test_ai_answer_has_disclaimer_and_sources(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 100, "m")):
            r = chatbot.answer("대학생 등록금 지원", [])
        self.assertEqual(r["mode"], "ai")
        self.assertIn("참고용", r["answer"])
        self.assertTrue(r["sources"])
        self.assertEqual(r["tokens"], 100)

    def test_fallback_when_llm_unavailable(self):
        with mock.patch.object(chatbot.llm, "chat", side_effect=llm.LLMUnavailable("limit")):
            r = chatbot.answer("대학생 등록금 지원", [])
        self.assertEqual(r["mode"], "search-only")
        self.assertIn("국가장학금", r["answer"])
        self.assertEqual(r["tokens"], 0)

    def test_cache_avoids_second_llm_call(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 100, "m")) as m:
            chatbot.answer("대학생 등록금 지원", [])
            r2 = chatbot.answer("대학생  등록금 지원", [])   # 공백만 다른 같은 질문
        self.assertEqual(r2["mode"], "cache")
        self.assertEqual(r2["tokens"], 0)
        self.assertEqual(m.call_count, 1)

    def test_eligibility_note_added_by_code(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 100, "m")):
            r = chatbot.answer("월 소득 300만원이면 근로장려금 받을 수 있어?", [])
        self.assertIn("판단할 수 없어요", r["answer"])
        self.assertEqual(r["answer"].count("※"), 1)   # 면책 문구가 두 번 붙지 않는다

    def test_no_eligibility_note_for_plain_question(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 100, "m")):
            r = chatbot.answer("근로장려금이 뭐야", [])
        self.assertNotIn("판단할 수 없어요", r["answer"])

    def test_followup_uses_previous_question(self):
        history = [{"role": "user", "content": "아기가 태어났어요"},
                   {"role": "assistant", "content": "첫만남이용권..."}]
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 100, "m")):
            r = chatbot.answer("그건 어디서 신청해?", history)
        self.assertEqual(r["mode"], "ai")
        self.assertIn("첫만남이용권", [s["name"] for s in r["sources"]])

    def test_llm_pick_when_keywords_miss(self):
        idx = next(i for i, b in enumerate(BENEFITS) if b["name"] == "기초연금")
        replies = iter([(f"[{idx}]", 50, "m"), ("답변", 100, "m")])
        with mock.patch.object(chatbot.llm, "chat", side_effect=lambda *a, **k: next(replies)):
            r = chatbot.answer("매달 용돈처럼 나오는 돈 없을까요", [])   # 키워드에 없는 표현
        self.assertEqual(r["mode"], "ai")
        self.assertEqual([s["name"] for s in r["sources"]], ["기초연금"])
        self.assertEqual(r["tokens"], 150)

    def test_llm_pick_invalid_numbers_are_ignored(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("[999, -1]", 50, "m")):
            r = chatbot.answer("전혀 무관한 질문입니다 ㅋㅋ", [])
        self.assertEqual(r["mode"], "not-found")

    def test_not_found_is_cached_only_when_ai_judged(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("[]", 50, "m")) as m:
            chatbot.answer("완전 무관한 질문", [])
            r2 = chatbot.answer("완전 무관한 질문", [])
        self.assertEqual(r2["mode"], "cache")
        self.assertEqual(m.call_count, 1)

    def test_not_found_not_cached_when_llm_down(self):
        cache._store.clear()
        with mock.patch.object(chatbot.llm, "chat", side_effect=llm.LLMUnavailable("down")):
            r1 = chatbot.answer("완전 무관한 질문", [])
        self.assertEqual(r1["mode"], "not-found")
        self.assertEqual(len(cache._store), 0)

    def test_input_is_truncated(self):
        seen = {}

        def fake(messages, max_tokens=0, keys=None):
            seen["user"] = messages[-1]["content"]
            return "답변", 1, "m"

        with mock.patch.object(chatbot.llm, "chat", side_effect=fake):
            chatbot.answer("등록금 " + "가" * 1000, [])
        self.assertLessEqual(len(seen["user"]), chatbot.MAX_INPUT_CHARS)

    def test_history_is_trimmed(self):
        seen = {}

        def fake(messages, max_tokens=0, keys=None):
            seen["n"] = len(messages)
            return "답변", 1, "m"

        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 500} for i in range(30)]
        with mock.patch.object(chatbot.llm, "chat", side_effect=fake):
            chatbot.answer("등록금 지원", history)
        self.assertLessEqual(seen["n"], 1 + chatbot.MAX_HISTORY_MESSAGES + 1)  # system + 기록 + 질문

    def test_empty_message(self):
        self.assertEqual(chatbot.answer("   ", [])["mode"], "empty")


class AskMoreTests(unittest.TestCase):
    """상황 정보가 없는 질문은 AI 없이 되묻는다."""

    def setUp(self):
        cache._store.clear()

    def test_vague_questions_ask_back_without_ai(self):
        for q in ["받을 수 있는 혜택 알려줘", "혜택 있어?", "안녕하세요", "뭐가 있나요?", "지원 좀 알려줘"]:
            with mock.patch.object(chatbot.llm, "chat", side_effect=AssertionError("AI 호출 금지")):
                r = chatbot.answer(q, [])
            self.assertEqual(r["mode"], "ask", q)
            self.assertEqual(r["tokens"], 0)

    def test_age_or_region_alone_is_enough_info(self):
        for q in ["서울 사는 25살인데 받을 수 있는 혜택 있어?", "부천 혜택 알려줘", "30대인데 지원 있나요"]:
            with mock.patch.object(chatbot.llm, "chat", return_value=("[]", 5, "m")):
                r = chatbot.answer(q, [])
            self.assertNotEqual(r["mode"], "ask", q)

    def test_followup_with_history_does_not_ask_back(self):
        hist = [{"role": "user", "content": "아기가 태어났어요"}, {"role": "assistant", "content": "답"}]
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 5, "m")):
            r = chatbot.answer("혜택 더 알려줘", hist)
        self.assertNotEqual(r["mode"], "ask")


class LLMKeyTests(unittest.TestCase):
    """AI 키: Groq 또는 Gemini 중 하나만 있어도 동작하고, 없으면 검색 결과만 보여 준다."""

    def setUp(self):
        cache._store.clear()
        self.env = mock.patch.dict("os.environ", {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_no_keys_raises_unavailable(self):
        with self.assertRaises(llm.LLMUnavailable):
            llm.chat([{"role": "user", "content": "hi"}])

    def test_no_keys_chatbot_still_answers_with_search_only(self):
        r = chatbot.answer("대학생 등록금 지원", [])
        self.assertEqual(r["mode"], "search-only")
        self.assertTrue(r["sources"])

    def test_only_gemini_key_uses_gemini(self):
        with mock.patch.object(llm, "_call_gemini", return_value=("젬", 10)) as g, \
             mock.patch.object(llm, "_call_groq") as q:
            text, tokens, model = llm.chat([{"role": "user", "content": "hi"}], keys={"gemini": "k"})
        self.assertEqual((text, tokens), ("젬", 10))
        self.assertTrue(model.startswith("gemini:"))
        q.assert_not_called()

    def test_groq_failure_falls_back_to_gemini(self):
        with mock.patch.object(llm, "_call_groq", side_effect=RuntimeError("429")), \
             mock.patch.object(llm, "_call_gemini", return_value=("젬", 5)):
            _, _, model = llm.chat([{"role": "user", "content": "hi"}], keys={"groq": "a", "gemini": "b"})
        self.assertTrue(model.startswith("gemini:"))

    def test_user_key_beats_env_key(self):
        with mock.patch.dict("os.environ", {"GROQ_API_KEY": "env-key"}):
            self.assertEqual(llm.resolve_keys({"groq": "user-key"})["groq"], "user-key")
            self.assertEqual(llm.resolve_keys({})["groq"], "env-key")

    def test_wrong_user_key_falls_back_to_server_key(self):
        calls = []

        def fake(key, model, messages, max_tokens):
            calls.append(key)
            if key == "bad":
                raise RuntimeError("401")
            return "ok", 3

        with mock.patch.dict("os.environ", {"GROQ_API_KEY": "good"}), mock.patch.object(llm, "_call_groq", side_effect=fake):
            text, _, _ = llm.chat([{"role": "user", "content": "hi"}], keys={"groq": "bad"})
        self.assertEqual(text, "ok")
        self.assertEqual(calls[0], "bad")
        self.assertIn("good", calls)

    def test_weird_history_items_are_ignored(self):
        with mock.patch.object(chatbot.llm, "chat", return_value=("답변", 10, "m")):
            r = chatbot.answer("난임 시술비", [5, None, "x", {"role": "user", "content": {"a": 1}}, {"role": "user"}])
        self.assertIn(r["mode"], ("ai", "cache"))

    def test_error_message_never_contains_key(self):
        with mock.patch.object(llm, "_call_groq", side_effect=RuntimeError("bad SECRETKEY")):
            with self.assertRaises(llm.LLMUnavailable) as ctx:
                llm.chat([{"role": "user", "content": "hi"}], keys={"groq": "SECRETKEY"})
        self.assertNotIn("SECRETKEY", str(ctx.exception))

    def test_available_never_returns_key_values(self):
        self.assertEqual(llm.available({"groq": "abc"}), {"groq": True, "gemini": False})


if __name__ == "__main__":
    unittest.main()
