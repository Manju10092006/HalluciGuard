"""Exercise exact user-facing handlers with synthetic graph state only.

Extract the real callback / final CLI display with AST to avoid initializing
Gradio, dotenv, graph, GPU, models, or provider clients.
"""
import ast
import asyncio
import contextlib
import io
import textwrap
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
DEMO_SOURCE = (ROOT / "demo_7_agents.py").read_text(encoding="utf-8")
RELEASE_SOURCE = (ROOT / "orchestration" / "release_boundary.py").read_text(encoding="utf-8")


def extract(source, names, namespace):
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert set(names) == {n.name for n in nodes}
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<actual consumer functions>", "exec"), namespace)
    return namespace


class DirectReleaseTests(unittest.TestCase):
    def setUp(self):
        self.result = {}
        shared = {}
        exec(compile(RELEASE_SOURCE, "release_boundary.py", "exec"), shared)

        async def fake_graph(**kwargs):
            self.assertEqual(kwargs["user_query"], "Synthetic query")
            return self.result

        self.app = extract(APP_SOURCE, ["verify_claim"], {
            "asyncio": asyncio, "run_verification": fake_graph, "release_view": shared["release_view"],
        })
        from typing import Any

        self.demo = extract(DEMO_SOURCE, [
            "_dict", "_enum", "_section", "_sub", "_field", "_quote",
            "_trace_statuses", "_outcome", "_display_final",
        ], {
            "Any": Any, "Counter": Counter, "textwrap": textwrap,
            "WIDTH": 78, "release_view": shared["release_view"],
        })

    def outputs(self, result):
        self.result = result
        app_out = self.app["verify_claim"]("Synthetic query")
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            self.demo["_display_final"]("Synthetic query", result, [])
        return app_out, captured.getvalue()

    def test_explicit_accepted_final_is_preserved_in_both_consumers(self):
        result = {
            "terminal_status": "accepted", "verification_status": "verified_and_accepted",
            "judge_result": {"decision": "ACCEPT"},
            "final_response": "Released synthetic answer", "draft_response": "DRAFT SENTINEL",
            "verifier": {"verdict": "verified", "confidence": 0.8},
        }
        for output in self.outputs(result):
            self.assertIn("Released synthetic answer", output)
            self.assertNotIn("DRAFT SENTINEL", output)
        self.assertIn("Verifier Verdict: verified", self.outputs(result)[0])

    def test_missing_final_never_falls_back_to_draft(self):
        base = {"terminal_status": "accepted", "verification_status": "verified_and_accepted",
                "judge_result": {"decision": "ACCEPT"}, "draft_response": "DRAFT SENTINEL"}
        for value in (None, "", "  ", 22, {"bad": True}):
            with self.subTest(value=value):
                for consumer, output in zip(("gradio", "cli"), self.outputs({**base, "final_response": value})):
                    with self.subTest(consumer=consumer):
                        self.assertNotIn("DRAFT SENTINEL", output)
                        self.assertIn("withheld", output.lower())
                        self.assertIn("human_review", output.lower())

    def test_held_rejected_or_conflicting_candidate_never_becomes_final(self):
        base = {"terminal_status": "accepted", "verification_status": "verified_and_accepted",
                "judge_result": {"decision": "ACCEPT"}, "final_response": "CANDIDATE SENTINEL"}
        for changes in (
            {"terminal_status": "human_review", "verification_status": "human_review_required"},
            {"terminal_status": "rejected", "verification_status": "rejected"},
            {"judge": {"decision": "REJECT"}},
            {"judge_result": {"bad": "ACCEPT"}},
            {"verification_status": {"bad": "ACCEPT"}},
            {"terminal_status": []},
            {"verification_status": "accepted"},
        ):
            with self.subTest(changes=changes):
                for consumer, output in zip(("gradio", "cli"), self.outputs({**base, **changes})):
                    with self.subTest(consumer=consumer):
                        self.assertNotIn("CANDIDATE SENTINEL", output)
                        self.assertIn("withheld", output.lower())
        held_app, held_cli = self.outputs({**base, "judge": {"decision": "REJECT"}})
        self.assertIn("acceptance_markers_inconsistent", held_app)
        self.assertIn("acceptance_markers_inconsistent", held_cli)

    def test_legacy_explicit_judge_accept_is_supported(self):
        for output in self.outputs({
            "terminal_status": "accepted", "verification_status": "verified_and_accepted",
            "judge": {"decision": "ACCEPT"}, "final_response": "Legacy released answer",
        }):
            self.assertIn("Legacy released answer", output)


if __name__ == "__main__":
    unittest.main()
