"""流式推理指标测试：TTFT / TPOT / ITL / 吞吐量与 SSE 工具调用解析。"""

from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.inference_metrics import percentile, summarize_inference_metrics
from agent.llm import InfiniLMClient


class _StreamingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    mode = "content"
    last_payload: dict = {}

    def log_message(self, fmt, *args):
        return

    def _sse(self, payload: dict) -> None:
        data = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
        self.wfile.write(data.encode("utf-8"))
        self.wfile.flush()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).last_payload = payload
        if type(self).mode == "json_fallback":
            body = json.dumps({
                "id": "cmpl_json",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fallback"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        if type(self).mode == "tool":
            usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"pa'},
                }]}, "finish_reason": None}]})
            time.sleep(0.02)
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "function": {"arguments": 'th": "a.py"}'},
                }]}, "finish_reason": None}]})
            time.sleep(0.02)
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [], "usage": usage})
        else:
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]})
            time.sleep(0.02)
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {"content": "lo"}, "finish_reason": None}]})
            time.sleep(0.02)
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self._sse({"id": "cmpl_stream", "model": "m", "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class StreamingMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
        cls.host, cls.port = cls.server.server_address[:2]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _client(self, stream: bool = True) -> InfiniLMClient:
        return InfiniLMClient(
            base_url=f"http://{self.host}:{self.port}/v1",
            model="m",
            timeout_seconds=10,
            max_retries=0,
            stream=stream,
        )

    def test_stream_content_timings_and_usage(self):
        _StreamingHandler.mode = "content"
        response = self._client().generate([{"role": "user", "content": "hi"}], max_tokens=8)
        self.assertEqual(response.content, "Hello")
        self.assertEqual(response.usage, {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
        self.assertEqual(response.finish_reason, "stop")
        self.assertTrue(_StreamingHandler.last_payload.get("stream"))
        self.assertEqual(_StreamingHandler.last_payload.get("stream_options"), {"include_usage": True})
        timings = response.timings
        self.assertEqual(timings["measurement"], "stream")
        self.assertEqual(timings["stream_chunks"], 2)
        self.assertIsNotNone(timings["ttft_ms"])
        self.assertGreater(timings["e2e_latency_ms"], 0)
        self.assertIsNotNone(timings["tpot_ms"])
        self.assertIsNotNone(timings["itl_ms_mean"])
        self.assertGreaterEqual(timings["itl_ms_mean"], 0)
        self.assertIsNotNone(timings["decode_tokens_per_s"])
        self.assertIsNotNone(timings["output_tokens_per_s"])
        self.assertIsNotNone(timings["prefill_tokens_per_s"])
        self.assertAlmostEqual(response.latency_ms, timings["e2e_latency_ms"], places=2)

    def test_stream_tool_call_arguments_accumulated(self):
        _StreamingHandler.mode = "tool"
        response = self._client().generate(
            [{"role": "user", "content": "read"}],
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            max_tokens=32,
        )
        self.assertEqual(response.finish_reason, "tool_calls")
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0]["name"], "read_file")
        self.assertEqual(response.tool_calls[0]["arguments"], {"path": "a.py"})
        self.assertEqual(response.tool_calls[0]["id"], "call_1")
        self.assertEqual(response.timings["measurement"], "stream")
        self.assertIsNotNone(response.timings["ttft_ms"])

    def test_json_fallback_when_server_ignores_stream(self):
        _StreamingHandler.mode = "json_fallback"
        response = self._client(stream=True).generate([{"role": "user", "content": "hi"}], max_tokens=8)
        self.assertEqual(response.content, "fallback")
        self.assertEqual(response.timings["measurement"], "non_streaming")
        self.assertIsNone(response.timings["ttft_ms"])
        self.assertIsNotNone(response.timings["output_tokens_per_s"])
        self.assertEqual(response.usage["total_tokens"], 6)

    def test_non_streaming_client_does_not_send_stream(self):
        _StreamingHandler.mode = "json_fallback"
        response = self._client(stream=False).generate([{"role": "user", "content": "hi"}])
        self.assertEqual(response.content, "fallback")
        self.assertNotIn("stream", _StreamingHandler.last_payload)


class InferenceMetricsSummaryTest(unittest.TestCase):
    def test_percentile(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([10], 95), 10)
        self.assertEqual(percentile([10, 20], 50), 15)
        self.assertGreater(percentile([1, 2, 3, 4], 95), 3.5)

    def test_summarize_inference_metrics(self):
        timings = [
            {"measurement": "stream", "ttft_ms": 100, "tpot_ms": 10, "itl_ms_mean": 9,
             "decode_tokens_per_s": 80, "output_tokens_per_s": 50, "prefill_tokens_per_s": 200,
             "e2e_latency_ms": 300, "stream_chunks": 20},
            {"measurement": "stream", "ttft_ms": 200, "tpot_ms": 20, "itl_ms_mean": 19,
             "decode_tokens_per_s": 40, "output_tokens_per_s": 25, "prefill_tokens_per_s": 100,
             "e2e_latency_ms": 500, "stream_chunks": 10},
            {"measurement": "non_streaming", "ttft_ms": None, "output_tokens_per_s": 30,
             "e2e_latency_ms": 400, "stream_chunks": 0},
        ]
        summary = summarize_inference_metrics(timings, [300, 500, 400])
        self.assertEqual(summary["ttft_ms"]["count"], 2)
        self.assertEqual(summary["ttft_ms"]["mean"], 150.0)
        self.assertEqual(summary["tpot_ms"]["p50"], 15.0)
        self.assertEqual(summary["streamed_calls"], 2)
        self.assertEqual(summary["non_streaming_calls"], 1)
        self.assertEqual(summary["stream_chunks_total"], 30)
        self.assertEqual(summary["request_latency_ms"]["count"], 3)
        self.assertEqual(summary["request_latency_ms"]["mean"], 400.0)

    def test_empty_metrics_return_none(self):
        summary = summarize_inference_metrics([], [])
        self.assertIsNone(summary["ttft_ms"])
        self.assertIsNone(summary["request_latency_ms"])
        self.assertEqual(summary["streamed_calls"], 0)


if __name__ == "__main__":
    unittest.main()
