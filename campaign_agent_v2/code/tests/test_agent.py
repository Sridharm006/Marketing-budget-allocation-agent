"""Run: python3 -m unittest discover -s code/tests
Uses a local stand-in for the model API, so it needs no key and spends nothing."""
import csv
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent import compute, llm as llm_module, output  # noqa: E402
from agent.creative import Inspector  # noqa: E402
from agent.data import Store  # noqa: E402
from agent.planner import Planner  # noqa: E402
from agent.policy import empty_policy  # noqa: E402


class Fake(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        system = body["messages"][0]["content"]
        Fake.calls.append(system[:30])
        if system.startswith("You inspect"):
            reply = {"summary": "stub", "elements": []}
        elif system.startswith("You are the planner"):
            reply = {"need": [], "reading": "stub", "policy": {"block_booking": True,
                     "excluded": [{"ad_id": "not_a_real_ad", "scope_id": None}]}}
        else:
            reply = {"policy": None, "rationale": "stub rationale"}
        data = json.dumps({"choices": [{"message": {"content": "```json\n" + json.dumps(reply) + "\n```"}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class SampleTests(unittest.TestCase):
    def test_default_rule_matches_every_worked_sample(self):
        store = Store()
        with open(store.root / "sample_output.csv", newline="", encoding="utf-8") as f:
            expected = {r["case_id"]: r for r in csv.DictReader(f)}
        for request in store.requests("sample_marketing_requests.csv"):
            allocations, _ = compute.allocate(store.case_bundle(request), empty_policy())
            want = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                    for a in json.loads(expected[request["case_id"]]["allocations_json"])}
            self.assertEqual({(a, s): m for a, s, m in allocations}, want, request["case_id"])

    def test_shared_cap_spans_markets(self):
        store = Store()
        request = next(r for r in store.requests() if r["case_id"] == "case_165")
        policy = empty_policy()
        policy["shared_caps"] = [{"scope_id": None, "ad_ids": ["ad_135", "ad_136"], "max_usd": 100}]
        allocations, _ = compute.allocate(store.case_bundle(request), policy)
        self.assertEqual(sum(a[2] for a in allocations), 100)

    def test_boundary_counts_as_within_limit(self):
        self.assertTrue(compute.meets(47, 50, ">=", 94))
        self.assertTrue(compute.meets(1, 10, "<=", 10))
        self.assertIsNone(compute.meets(None, 10, "<=", 10))


class ModelPathTest(unittest.TestCase):
    def test_full_loop_with_block_quote(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cache = Path(tempfile.mkdtemp())
        old_env, old_cache = dict(os.environ), llm_module.CACHE
        try:
            llm_module.CACHE = cache
            os.environ.update(LLM_PROVIDER="openai", OPENAI_API_KEY="test", LLM_MODEL="stub",
                              LLM_BASE_URL=f"http://127.0.0.1:{server.server_port}", no_proxy="127.0.0.1")
            store = Store()
            client = llm_module.LLM()
            planner = Planner(store, client, Inspector(store, client))
            request = next(r for r in store.requests() if r["case_id"] == "case_54")
            bundle, decision, trace = planner.run(request)
            row = output.build_row(bundle, decision)
            allocations = json.loads(row["allocations_json"])
            self.assertLessEqual(len(allocations), 1)
            self.assertIn(allocations[0]["allocation_usd"], (71, 150))  # a whole signed quote
            self.assertEqual(row["rationale"], "stub rationale")
            self.assertTrue(trace["steps"][-1]["rejected_entries"])  # invented id was refused
        finally:
            os.environ.clear()
            os.environ.update(old_env)
            llm_module.CACHE = old_cache
            server.shutdown()
            server.server_close()
            shutil.rmtree(cache)


if __name__ == "__main__":
    unittest.main()
