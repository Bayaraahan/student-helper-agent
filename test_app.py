import json
import unittest
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch
from urllib.request import urlopen

from gradio_client import Client

from agent import CLARIFY, run_agent
from app import build_app
from test_agent import DEADLINE, NOTICE, QUERY, TODAY, VAGUE_QUESTION, call


class GradioTests(unittest.TestCase):
    def test_gradio_follow_up_with_test_notice_and_ollama_http_protocol(self):
        requests = []
        replies = iter([[], [call("search_notice", query=QUERY)], [call("days_until", deadline=DEADLINE)], []])

        class OllamaStub(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, json.loads(body)))
                response = json.dumps({"message": {"role": "assistant", "content": "", "tool_calls": next(replies)}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), OllamaStub) as ollama:
            thread = Thread(target=ollama.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict("os.environ", {
                    "OLLAMA_HOST": f"http://127.0.0.1:{ollama.server_port}",
                    "OLLAMA_MODEL": "test-model",
                    "NOTICE_EXAMPLE_MODE": "1",
                }):
                    demo = build_app(partial(run_agent, search=lambda query: NOTICE, today=TODAY))
                    try:
                        _, url, _ = demo.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
                        with urlopen(url, timeout=10) as page:
                            self.assertEqual(page.status, 200)
                        client = Client(url, verbose=False)
                        answer, evidence, calls, _ = client.predict(VAGUE_QUESTION, api_name="/ask")
                        self.assertEqual((answer, evidence, calls), (CLARIFY, "", []))
                        answer, evidence, calls, _ = client.predict("외국인 유학생 장학금", api_name="/ask")
                        self.assertIn("[예시 공지 기준]", answer)
                        self.assertIn("7일 남았습니다", answer)
                        self.assertIn("[테스트용 예시 공지]", evidence)
                        self.assertNotIn("http", evidence)
                        self.assertEqual([entry["tool"] for entry in calls], ["search_notice", "days_until"])
                        self.assertEqual(calls[1]["result"]["days"], 7)
                    finally:
                        demo.close()
            finally:
                ollama.shutdown()
                thread.join()

        self.assertEqual([path for path, _ in requests], ["/api/chat"] * 4)
        self.assertTrue(all(payload["model"] == "test-model" and not payload["stream"] for _, payload in requests))
        follow_up = requests[1][1]["messages"]
        self.assertEqual([message["content"] for message in follow_up[1:]], [VAGUE_QUESTION, CLARIFY, "외국인 유학생 장학금"])
        final = requests[-1][1]["messages"]
        self.assertEqual([message["tool_name"] for message in final if message["role"] == "tool"], ["search_notice", "days_until"])
