"""서버 시작·공공데이터 갱신 관련 테스트 (실제 API·AI는 쓰지 않는다)."""
import io
import os
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from unittest import mock

import app as server
import chatbot


class FakeIndex:
    def __init__(self, days_old: float):
        self.n = 15777
        self.collected_at = (datetime.now() - timedelta(days=days_old)).isoformat(timespec="seconds")


class CheckEnvTests(unittest.TestCase):
    def _errors(self, **env):
        base = {"DATA_GO_KR_KEY": "", "GROQ_API_KEY": "", "GEMINI_API_KEY": ""}
        with mock.patch.dict(os.environ, {**base, **env}):
            return server.check_env()

    def test_no_keys_reports_both(self):
        errors = self._errors()
        self.assertEqual(len(errors), 2)

    def test_missing_data_key_is_an_error(self):
        errors = self._errors(GROQ_API_KEY="g")
        self.assertEqual(len(errors), 1)
        self.assertIn("DATA_GO_KR_KEY", errors[0])

    def test_missing_ai_key_is_an_error(self):
        errors = self._errors(DATA_GO_KR_KEY="d")
        self.assertEqual(len(errors), 1)
        self.assertIn("GROQ_API_KEY", errors[0])

    def test_either_ai_key_is_enough(self):
        self.assertEqual(self._errors(DATA_GO_KR_KEY="d", GROQ_API_KEY="g"), [])
        self.assertEqual(self._errors(DATA_GO_KR_KEY="d", GEMINI_API_KEY="m"), [])

    def test_error_text_never_contains_key_values(self):
        errors = self._errors(GROQ_API_KEY="secret-groq-value")
        self.assertNotIn("secret-groq-value", " ".join(errors))


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self._orig_gov = chatbot._gov

    def tearDown(self):
        chatbot._gov = self._orig_gov

    def test_stale_detection(self):
        chatbot._gov = None
        self.assertTrue(server._data_is_stale())
        chatbot._gov = FakeIndex(2)
        self.assertTrue(server._data_is_stale())
        chatbot._gov = FakeIndex(0.1)
        self.assertFalse(server._data_is_stale())
        broken = FakeIndex(0); broken.collected_at = "not-a-date"
        chatbot._gov = broken
        self.assertTrue(server._data_is_stale())

    def test_fresh_data_is_not_downloaded_again(self):
        chatbot._gov = FakeIndex(0.1)
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "k"}), \
             mock.patch.object(server.collect, "run") as run, redirect_stdout(io.StringIO()):
            server.download_public_data()
        run.assert_not_called()

    def test_old_data_is_downloaded_and_swapped(self):
        chatbot._gov = FakeIndex(3)
        fresh = FakeIndex(0)
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "k"}), \
             mock.patch.object(server.collect, "run", return_value=True) as run, \
             mock.patch.object(server.gov, "load_index", return_value=fresh), redirect_stdout(io.StringIO()):
            server.download_public_data()
        run.assert_called_once()
        self.assertIs(chatbot._gov, fresh)

    def test_failed_download_keeps_old_data_and_does_not_crash(self):
        old = FakeIndex(3)
        chatbot._gov = old
        for failure in (RuntimeError("x"), OSError("y")):
            with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "k"}), \
                 mock.patch.object(server.collect, "run", side_effect=failure), redirect_stdout(io.StringIO()):
                server.download_public_data()
            self.assertIs(chatbot._gov, old)

    def test_download_error_never_prints_key(self):
        chatbot._gov = FakeIndex(3)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "very-secret-key"}), \
             mock.patch.object(server.collect, "run", side_effect=RuntimeError("url had very-secret-key")), redirect_stdout(out):
            server.download_public_data()
        self.assertNotIn("very-secret-key", out.getvalue())

    def test_background_loop_refreshes_once_when_stale(self):
        import threading
        chatbot._gov = FakeIndex(2)
        calls = []

        def fake_run(key, log, progress):
            calls.append(1)
            return True
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "k"}), \
             mock.patch.object(server.collect, "run", side_effect=fake_run), \
             mock.patch.object(server.gov, "load_index", side_effect=lambda: FakeIndex(0)), \
             mock.patch.object(server, "CHECK_INTERVAL", 0.05), redirect_stdout(io.StringIO()):
            stop = threading.Event()
            worker = threading.Thread(target=server._daily_refresh_loop, args=(stop,), daemon=True)
            worker.start()
            time.sleep(0.6)
            stop.set()
            worker.join(timeout=2)      # 테스트가 끝난 뒤에 스레드가 남아 실제 API를 부르지 않게 확실히 멈춘다
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(calls), 1)   # 한 번 받은 뒤에는 최신이라 다시 받지 않는다


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()

    def test_page_has_no_key_inputs_or_settings(self):
        html = self.client.get("/").get_data(as_text=True)
        for word in ("groqKey", "geminiKey", "dataKey", "settingsBtn", "localStorage"):
            self.assertNotIn(word, html)

    def test_removed_routes_are_gone(self):
        self.assertEqual(self.client.get("/api/config").status_code, 404)
        self.assertEqual(self.client.post("/api/collect").status_code, 404)

    def test_key_headers_are_ignored(self):
        with mock.patch.object(server.chatbot, "answer", return_value={"answer": "ok", "mode": "ai", "tokens": 0, "sources": []}) as ans:
            self.client.post("/api/chat", json={"message": "안녕"}, headers={"X-Groq-Key": "abc"})
        self.assertEqual(ans.call_args.args, ("안녕", []))   # 키는 넘기지 않는다


class AuthErrorTests(unittest.TestCase):
    def test_wrong_key_fails_fast_with_clear_message(self):
        import urllib.error
        err = urllib.error.HTTPError("http://x?serviceKey=secret", 401, "Unauthorized", {}, None)
        with mock.patch.object(server.collect.urllib.request, "urlopen", side_effect=err), \
             mock.patch.object(server.collect.time, "sleep") as sleep:
            with self.assertRaises(server.collect.AuthError) as ctx:
                server.collect.fetch_page("secret", 1)
        sleep.assert_not_called()                        # 다시 시도하지 않는다
        self.assertNotIn("secret", str(ctx.exception))

    def test_startup_shows_auth_message_and_keeps_running(self):
        old = FakeIndex(3)
        chatbot._gov = old
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"DATA_GO_KR_KEY": "k"}), \
             mock.patch.object(server.collect, "run", side_effect=server.collect.AuthError("인증키가 올바르지 않거나 활용신청이 승인되지 않았어요.")), \
             redirect_stdout(out):
            server.download_public_data()
        self.assertIn("활용신청", out.getvalue())
        self.assertIs(chatbot._gov, old)
        chatbot._gov = None


if __name__ == "__main__":
    unittest.main()
