#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and localhost HTTP tests for the ERNIE 5.5 TPU PLAN_SCHEMA planner bridge."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TPU_DIR = os.path.join(_REPO_ROOT, "tpu")
if _TPU_DIR not in sys.path:
    sys.path.insert(0, _TPU_DIR)

import ernie55_tpu_planner_server as srv  # noqa: E402

SAMPLE_PLAN = {
    "goal": "Set worker limit to four.",
    "acceptance": ["workers equals 4", "Keep existing header comments."],
}


def _http_request(url: str, *, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None):
    req = Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        raw = err.read().decode("utf-8")
        err.close()
        return err.code, json.loads(raw)


class TestExtractAndValidatePlan(unittest.TestCase):
    def test_extract_plain_fenced_think_and_prose_json(self) -> None:
        raw = json.dumps(SAMPLE_PLAN)
        self.assertEqual(srv.extract_plan_json(raw), SAMPLE_PLAN)

        fenced = f"```json\n{raw}\n```"
        self.assertEqual(srv.extract_plan_json(fenced), SAMPLE_PLAN)

        plain_fence = f"```\n{raw}\n```"
        self.assertEqual(srv.extract_plan_json(plain_fence), SAMPLE_PLAN)

        with_think = (
            "<ernie:think>Ignore {\"draft\": true} inside thoughts.</ernie:think>\n"
            f"```JSON\n{raw}\n```"
        )
        self.assertEqual(srv.extract_plan_json(with_think), SAMPLE_PLAN)

        with_prose = (
            'Here is the plan for "{not json}":\n'
            + json.dumps({"goal": "Keep {braces} intact.", "acceptance": ["Check {a}."]})
            + "\nEnd of output."
        )
        self.assertEqual(
            srv.extract_plan_json(with_prose),
            {"goal": "Keep {braces} intact.", "acceptance": ["Check {a}."]},
        )

    def test_extract_rejects_empty_non_json_and_arrays(self) -> None:
        for bad in ("", "   ", "not json at all", "[1, 2, 3]", "<ernie:think>cut off</ernie:think>"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                srv.extract_plan_json(bad)

    def test_validate_plan_schema_accepts_and_rejects(self) -> None:
        self.assertEqual(srv.validate_plan_schema(SAMPLE_PLAN), SAMPLE_PLAN)

        invalid_cases = [
            "not a dict",
            ["goal", "acceptance"],
            {},
            {"goal": "Only goal"},
            {"acceptance": ["Only acceptance"]},
            {"goal": "   ", "acceptance": ["ok"]},
            {"goal": 123, "acceptance": ["ok"]},
            {"goal": "ok", "acceptance": []},
            {"goal": "ok", "acceptance": "not a list"},
            {"goal": "ok", "acceptance": [""]},
            {"goal": "ok", "acceptance": [False]},
            {"goal": "ok", "acceptance": ["valid"], "extra": 1},
        ]
        for bad in invalid_cases:
            with self.subTest(bad=repr(bad)), self.assertRaises(ValueError):
                srv.validate_plan_schema(bad)

    def test_build_planner_prompt_format(self) -> None:
        prompt = srv.build_planner_prompt("Set workers=4", "worker.ini", "workers=9\n")
        prefix, payload_line = prompt.split("\n", 1)
        self.assertIn("Return exactly a JSON object", prefix)
        self.assertEqual(
            json.loads(payload_line),
            {"request": "Set workers=4", "path": "worker.ini", "file": "workers=9\n"},
        )


class TestPlannerHTTPServer(unittest.TestCase):
    def _start_server(self, generate_fn):
        server = srv.make_server("127.0.0.1", 0, generate_fn=generate_fn, quiet=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def test_health_and_plan_roundtrip_over_localhost(self) -> None:
        seen_prompts: list[str] = []

        def fake_generate(prompt: str) -> str:
            seen_prompts.append(prompt)
            return f"<ernie:think>ok</ernie:think>\n```json\n{json.dumps(SAMPLE_PLAN)}\n```"

        server, thread = self._start_server(fake_generate)
        try:
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"

            status, health = _http_request(f"{base}/health")
            self.assertEqual(status, 200)
            self.assertEqual(health, {"status": "ok"})

            status_404, err_404 = _http_request(f"{base}/missing")
            self.assertEqual(status_404, 404)
            self.assertIn("error", err_404)

            status_405, _ = _http_request(f"{base}/plan", method="GET")
            self.assertEqual(status_405, 405)

            req_goal = json.dumps({"goal": "Set worker limit", "path": "worker.ini", "before": "workers=9\n"}).encode("utf-8")
            status, plan = _http_request(
                f"{base}/plan",
                method="POST",
                body=req_goal,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(plan, SAMPLE_PLAN)
            self.assertIn('"path": "worker.ini"', seen_prompts[-1])

            req_empty_before = json.dumps({"goal": "Init file", "path": "new.py", "before": ""}).encode("utf-8")
            status_empty, plan_empty = _http_request(
                f"{base}/plan",
                method="POST",
                body=req_empty_before,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status_empty, 200)
            self.assertEqual(plan_empty, SAMPLE_PLAN)

            req_prompt = json.dumps({"prompt": "Custom raw prompt"}).encode("utf-8")
            status_p, plan_p = _http_request(
                f"{base}/plan",
                method="POST",
                body=req_prompt,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status_p, 200)
            self.assertEqual(plan_p, SAMPLE_PLAN)
            self.assertEqual(seen_prompts[-1], "Custom raw prompt")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_plan_returns_400_on_bad_input_and_422_on_bad_output(self) -> None:
        responses = iter([
            "not valid json",
            json.dumps({"goal": "x", "acceptance": ["ok"], "extra": True}),
            json.dumps({"goal": "", "acceptance": ["ok"]}),
        ])

        server, thread = self._start_server(lambda _prompt: next(responses))
        try:
            port = server.server_address[1]
            url = f"http://127.0.0.1:{port}/plan"

            for bad_body in (
                b"{broken json",
                b"[]",
                json.dumps({"prompt": ""}).encode("utf-8"),
                json.dumps({"goal": "x", "path": "a.py"}).encode("utf-8"),
                json.dumps({"prompt": "x", "goal": "y"}).encode("utf-8"),
                json.dumps({"goal": "x", "path": "a.py", "before": 123}).encode("utf-8"),
            ):
                status, err = _http_request(
                    url,
                    method="POST",
                    body=bad_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 400)
                self.assertIn("error", err)

            valid_body = json.dumps({"prompt": "Plan edit"}).encode("utf-8")
            for _ in range(3):
                status, err = _http_request(
                    url,
                    method="POST",
                    body=valid_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 422)
                self.assertIn("error", err)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_once_writes_valid_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "worker.ini")
            out = os.path.join(tmp, "plan.json")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write("workers=9\n")

            buf = io.StringIO()
            old_stdout = sys.stdout
            sys.stdout = buf
            try:
                rc = srv.main(
                    ["--once", "--goal", "Set 4", "--path", "worker.ini", "--source", src, "--output", out],
                    generate_fn=lambda _p: json.dumps(SAMPLE_PLAN),
                )
            finally:
                sys.stdout = old_stdout

            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue()), SAMPLE_PLAN)
            with open(out, "r", encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), SAMPLE_PLAN)


if __name__ == "__main__":
    unittest.main()
