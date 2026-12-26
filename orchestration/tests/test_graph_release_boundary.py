"""Exercise the exact Supervisor nodes with synthetic stage outputs only.

AST extraction avoids importing LangGraph, real services/models, or startup.
Only Judge and Memory stage dependencies are stubbed; no network or storage.
"""
import ast
import asyncio
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
GRAPH_SOURCE = (ROOT / "orchestration" / "graph.py").read_text(encoding="utf-8")
RELEASE_SOURCE = (ROOT / "orchestration" / "release_boundary.py").read_text(encoding="utf-8")


def fixture_nodes(decision, calls):
    from typing import Any
    from enum import Enum
    from dataclasses import asdict, is_dataclass

    shared = {}
    exec(compile(RELEASE_SOURCE, "release_boundary.py", "exec"), shared)

    def append_trace(state, node, status, **data):
        return state.get("trace", []) + [{"node": node, "status": status, **data}]

    class Judge:
        def evaluate(self, **kwargs):
            calls.append(kwargs)
            return {"decision": decision, "severity": "LOW", "reason": "Synthetic stage decision"}

    class NeverPersist:
        def __init__(self):
            raise RuntimeError("Synthetic memory failure")

    class MemoryStatus(str, Enum):
        SKIPPED = "skipped"

    def module(name, **fields):
        result = types.ModuleType(name)
        result.__dict__.update(fields)
        return result

    deps = {
        "agents.judge_agent.judge_agent": module("agents.judge_agent.judge_agent", JudgeAgent=Judge),
        "agents.memory_agent.memory.memory_agent": module("agents.memory_agent.memory.memory_agent", MemoryAgent=NeverPersist),
        "agents.memory_agent.schemas.models": module("agents.memory_agent.schemas.models", StoreFactRequest=object),
        "orchestration.schemas": module("orchestration.schemas", MemoryResult=lambda **kw: kw, MemoryStatus=MemoryStatus),
    }
    namespace = {
        "Any": Any, "HalluciGuardState": dict, "Enum": Enum, "asdict": asdict,
        "is_dataclass": is_dataclass, "asyncio": asyncio, "start_timer": lambda: 0,
        "elapsed_ms": lambda start: 0, "utc_now": lambda: "synthetic",
        "add_bus_message": lambda *args, **kwargs: [],
        "add_error": lambda *args, **kwargs: [],
        "add_trace": append_trace, "release_view": shared["release_view"],
    }
    names = {"_dump", "_failure_update", "_judge_node", "_judge_route",
             "_build_agent_outcomes", "_has_supporting_evidence", "_memory_node"}
    nodes = [n for n in ast.parse(GRAPH_SOURCE).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "graph.py", "exec"), namespace)
    return namespace, deps


class GraphReleaseTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def state(**extra):
        return {
            "user_query": "Synthetic question",
            "llm_response": "INITIAL DRAFT",
            "draft_response": "INITIAL DRAFT",
            "correction_result": {"corrected_text": "CORRECTED CANDIDATE"},
            "reverification_result": {"passed": True, "remaining_contradictions": 0,
                                      "status": "completed"},
            "trace": [],
            **extra,
        }

    async def judge(self, state, decision):
        calls = []
        nodes, deps = fixture_nodes(decision, calls)
        with patch.dict(sys.modules, deps):
            out = await nodes["_judge_node"](state)
        return out, calls, nodes["_judge_route"]({**state, **out})

    async def test_retry_correction_uses_candidate_the_reverifier_examined(self):
        state = self.state(reverification_result={"passed": False, "status": "completed",
                                                   "remaining_contradictions": 1})
        out, calls, route = await self.judge(state, "CORRECT")
        self.assertEqual(calls[0]["original_response"], "CORRECTED CANDIDATE")
        self.assertEqual(route, "corrector")
        self.assertNotEqual(out.get("terminal_status"), "accepted")

    async def test_accepted_final_is_exact_reviewed_candidate_not_provisional_text(self):
        for state, expected in (
            (self.state(final_response="STALE PROVISIONAL"), "CORRECTED CANDIDATE"),
            (self.state(final_response="STALE PROVISIONAL", correction_result=None,
                        reverification_result=None), "INITIAL DRAFT"),
            (self.state(correction_result=None, reverification_result=None), "INITIAL DRAFT"),
        ):
            with self.subTest(expected=expected):
                out, calls, route = await self.judge(state, "ACCEPT")
                self.assertEqual(out["final_response"], expected)
                self.assertEqual(calls[0]["original_response"], expected)
                self.assertEqual(out["terminal_status"], "accepted")
                self.assertEqual(route, "memory")

    async def test_inconsistent_acceptance_is_held(self):
        for state in (
            self.state(correction_result=None),
            self.state(correction_result={"corrected_text": " "}),
            self.state(reverification_result={"passed": False, "remaining_contradictions": 0, "status": "completed"}),
            self.state(reverification_result={"passed": "true", "remaining_contradictions": 0, "status": "completed"}),
            self.state(reverification_result={"passed": True, "remaining_contradictions": False, "status": "completed"}),
            self.state(reverification_result={"passed": True, "remaining_contradictions": 1, "status": "completed"}),
            self.state(reverification_result={"passed": True, "remaining_contradictions": 0, "status": "failed"}),
        ):
            with self.subTest(state=state):
                out, _, route = await self.judge(state, "ACCEPT")
                self.assertNotEqual(out.get("terminal_status"), "accepted")
                self.assertEqual(route, "human_escalation")

    async def test_memory_never_manufactures_final_from_draft(self):
        nodes, deps = fixture_nodes("ACCEPT", [])
        base = self.state(correction_result=None, reverification_result=None,
                          judge_decision="ACCEPT", judge_result={"decision": "ACCEPT"},
                          terminal_status="accepted", verification_status="verified_and_accepted")
        with patch.dict(sys.modules, deps):
            skipped = await nodes["_memory_node"](base)
            self.assertIsNone(skipped.get("final_response"))
            self.assertEqual(skipped.get("terminal_status"), "human_review")
            support = {"claim_text": "Synthetic fact", "verdict": "verified",
                       "evidence": [{"snippet": "Synthetic passage", "entailment_label": "entailment"}]}
            failed = await nodes["_memory_node"]({**base, "verifier_result": {"claim_reports": [support]}})
            self.assertIsNone(failed.get("final_response"))
            self.assertNotEqual(failed.get("terminal_status"), "accepted")
            self.assertEqual(failed["memory_result"]["status"], "skipped")
            valid = await nodes["_memory_node"]({**base, "verifier_result": {"claim_reports": [support]},
                                                  "final_response": "EXPLICIT ACCEPTED"})
            self.assertEqual(valid.get("final_response"), "EXPLICIT ACCEPTED")
            self.assertEqual(valid.get("terminal_status"), "accepted")


if __name__ == "__main__":
    unittest.main()
