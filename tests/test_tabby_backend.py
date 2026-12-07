from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeTabby:
    """A minimal TabbyAPI: one model slot, SSE loads, 503 when no model is loaded."""

    def __init__(self):
        self.loaded = None
        self.chat_bodies = []
        self.unload_releases = True
        self.load_error = None
        self.chat_status = 200
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                return json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")

            def do_GET(self):
                if self.path == "/v1/model":
                    if fake.loaded is None:
                        self._json(503, {"detail": "No models are currently loaded."})
                    else:
                        self._json(200, {"id": fake.loaded})
                elif self.path == "/v1/models":
                    self._json(200, {"data": [{"id": "artemis-exl3"}]})
                else:
                    self._json(404, {})

            def do_POST(self):
                body = self._body()
                if self.path == "/v1/model/load":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if fake.load_error:
                        events = [{"error": {"message": fake.load_error}}]
                    else:
                        events = [
                            {"module": 1, "modules": 2, "status": "processing"},
                            {"module": 2, "modules": 2, "status": "finished"},
                        ]
                        fake.loaded = body["model_name"]
                    for event in events:
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                elif self.path == "/v1/model/unload":
                    if fake.unload_releases:
                        fake.loaded = None
                    self._json(200, {})
                elif self.path == "/v1/chat/completions":
                    fake.chat_bodies.append(body)
                    if fake.loaded is None or fake.chat_status != 200:
                        self._json(fake.chat_status if fake.loaded else 503, {"detail": "fail"})
                    else:
                        message = {"content": '{"pose": "sitting"}'}
                        self._json(
                            200,
                            {
                                "choices": [{"message": message}],
                                "usage": {"total_tokens": 9},
                            },
                        )
                else:
                    self._json(404, {})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def run_chat(url, unload_after_run=True, reasoning=False):
    from nodes.LlamaCpp import LlamaCppChat

    return LlamaCppChat().chat(
        server_url=url,
        model="artemis-exl3",
        system_prompt="sys",
        user_prompt="hello",
        reasoning=reasoning,
        seed=1,
        timeout_seconds=10,
        unload_after_run=unload_after_run,
        json_schema=json.dumps({"type": "object", "properties": {"pose": {"type": "string"}}}),
        backend="tabbyapi",
    )


class TabbyBackendTests(unittest.TestCase):
    def setUp(self):
        self.tabby = FakeTabby()

    def tearDown(self):
        self.tabby.close()

    def test_loads_model_answers_and_releases_it(self):
        content, usage = run_chat(self.tabby.url)

        self.assertEqual(json.loads(content), {"pose": "sitting"})
        self.assertEqual(json.loads(usage), {"total_tokens": 9})
        self.assertIsNone(self.tabby.loaded)

    def test_keeps_model_loaded_without_unload_after_run(self):
        run_chat(self.tabby.url, unload_after_run=False)

        self.assertEqual(self.tabby.loaded, "artemis-exl3")

    def test_request_keeps_thinking_off_without_llama_reasoning_field(self):
        run_chat(self.tabby.url)

        body = self.tabby.chat_bodies[0]
        self.assertNotIn("reasoning", body)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_fails_when_model_is_still_resident_after_unload(self):
        self.tabby.unload_releases = False

        with self.assertRaisesRegex(RuntimeError, "still has artemis-exl3 loaded"):
            run_chat(self.tabby.url)

    def test_chat_error_is_reported_and_model_released(self):
        self.tabby.chat_status = 500

        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            run_chat(self.tabby.url)
        self.assertIsNone(self.tabby.loaded)

    def test_load_error_is_reported(self):
        self.tabby.load_error = "CUDA out of memory"

        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            run_chat(self.tabby.url)
        self.assertEqual(self.tabby.chat_bodies, [])

    def test_lists_models_from_tabby_endpoint(self):
        from modules.llama_cpp_client import list_models

        self.assertEqual(
            list_models(self.tabby.url, "tabbyapi"), {"data": [{"id": "artemis-exl3"}]}
        )


class LlamaCppPayloadUnchangedTests(unittest.TestCase):
    def test_llama_cpp_payload_still_sends_reasoning(self):
        from nodes.LlamaCpp import _build_chat_payload

        self.assertEqual(_build_chat_payload("m", [], reasoning=False, seed=-1)["reasoning"], "off")


if __name__ == "__main__":
    unittest.main()
