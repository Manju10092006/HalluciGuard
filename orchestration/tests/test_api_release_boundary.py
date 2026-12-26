"""Exercise the real FastAPI route contract without importing model/provider,
auth storage, graph, or n8n-related runtime. No network or credentials used."""
import copy
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import fastapi
import fastapi.middleware.cors
import httpx
import pydantic

API_SOURCE = (Path(__file__).resolve().parents[1] / "api.py").read_text(encoding="utf-8")
RELEASE_SOURCE = (Path(__file__).resolve().parents[1] / "release_boundary.py").read_text(encoding="utf-8")


def _fixture_api(cors_origins="http://127.0.0.1:8765", cors_regex=""):
    """Load the exact route module bound only to synthetic dependencies."""
    namespace = "_halluciguard_release_boundary_fixture"

    def forbidden(*args, **kwargs):
        raise AssertionError("Non-fixture runtime dependency was accessed")

    async def forbidden_run(**kwargs):
        raise AssertionError("Synthetic graph result was not configured")

    package = types.ModuleType(namespace)
    package.__path__ = []
    auth = types.ModuleType(namespace + ".auth")
    for name in (
        "authenticate_google_user", "authenticate_user", "clear_user_history",
        "get_user_by_token", "get_user_history", "register_user", "save_user_history",
    ):
        setattr(auth, name, forbidden)
    graph = types.ModuleType(namespace + ".graph")
    graph.run_verification = forbidden_run
    validation = types.ModuleType(namespace + ".runtime_validation")
    validation.validate_orchestration_startup = forbidden
    services = types.ModuleType("services")
    services.__path__ = []
    llm = types.ModuleType("services.base_llm_service")
    llm.BaseLLMService = forbidden
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda: False  # Never read a local environment file.
    release = types.ModuleType(namespace + ".release_boundary")
    exec(compile(RELEASE_SOURCE, "orchestration/release_boundary.py", "exec"), release.__dict__)
    api = types.ModuleType(namespace + ".api")
    api.__package__ = namespace
    modules = {
        namespace: package,
        namespace + ".auth": auth,
        namespace + ".graph": graph,
        namespace + ".runtime_validation": validation,
        namespace + ".api": api,
        namespace + ".release_boundary": release,
        "services": services,
        "services.base_llm_service": llm,
        "dotenv": dotenv,
    }
    originals = {key: sys.modules.get(key) for key in modules}
    with patch.dict(os.environ, {"CORS_ORIGINS": cors_origins, "CORS_ORIGIN_REGEX": cors_regex}, clear=True):
        try:
            sys.modules.update(modules)
            exec(compile(API_SOURCE, "orchestration/api.py", "exec"), api.__dict__)
        finally:
            for key, original in originals.items():
                if original is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = original
    return api


fixture = {
    "terminal_status": "accepted",
    "verification_status": "verified_and_accepted",
    "judge_result": {"decision": "ACCEPT", "reason": "Synthetic reported decision"},
    "draft_response": "DRAFT MUST NOT BECOME FINAL",
    "llm_response": "LEGACY DRAFT MUST NOT BECOME FINAL",
    "verifier": {
        "claim_evidence": [{"claim_text": "Synthetic claim", "verdict": "verified"}],
    },
    "agent_outcomes": {
        "judge": {"executed": True, "status": "completed"},
    },
    "trace": [],
}


class VerifyReleaseBoundaryTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = _fixture_api()

    async def _request(self, result, route="/verify"):
        calls = []

        async def fake_graph(**kwargs):
            calls.append(kwargs)
            return copy.deepcopy(result)

        self.api.run_verification = fake_graph
        # ASGITransport invokes the actual route and HTTP serialization in
        # process; it does not start lifespan, bind a port or access a network.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.api.app),
            base_url="http://127.0.0.1",
        ) as client:
            response = await client.post(route, json={"user_query": "Synthetic query"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["user_query"], "Synthetic query")
        return response.json()

    async def test_missing_or_invalid_final_cannot_inherit_a_draft_on_either_route(self):
        for route in ("/verify", "/api/v1/verify"):
            for value in (None, "", " \n\t ", 42, {"bad": "value"}):
                with self.subTest(route=route, value=value):
                    body = await self._request({**fixture, "final_response": value}, route)
                    self.assertIsNone(body["final_response"])
                    self.assertEqual(body["terminal_status"], "human_review")
                    self.assertEqual(body["verification_status"], "human_review_required")
                    self.assertEqual(body["release_blocked_reason"], "missing_final_response")
                    self.assertIsNone(body["diagnostic_response"])
                    self.assertEqual(body["judge_result"], fixture["judge_result"])
                    self.assertEqual(body["verifier"], fixture["verifier"])
                    self.assertEqual(body["agent_outcomes"], fixture["agent_outcomes"])
                    self.assertEqual(body["draft_response"], fixture["draft_response"])
        # Missing key, and legacy-only diagnostic draft, are distinct cases.
        body = await self._request(fixture)
        self.assertIsNone(body["final_response"])
        self.assertEqual(body["release_blocked_reason"], "missing_final_response")
        legacy = {key: value for key, value in fixture.items() if key != "draft_response"}
        body = await self._request(legacy)
        self.assertIsNone(body["final_response"])
        self.assertEqual(body["draft_response"], fixture["llm_response"])

    async def test_explicit_final_keeps_real_reported_acceptance_and_evidence(self):
        final = "  Explicit synthetic final answer.  "
        body = await self._request({**fixture, "final_response": final})
        self.assertEqual(body["final_response"], final)
        self.assertEqual(body["terminal_status"], "accepted")
        self.assertEqual(body["verification_status"], "verified_and_accepted")
        self.assertNotIn("release_blocked_reason", body)
        self.assertIsNone(body["diagnostic_response"])
        self.assertEqual(body["judge_result"], fixture["judge_result"])
        self.assertEqual(body["verifier"], fixture["verifier"])

    async def test_held_result_keeps_explicit_diagnostic_text_but_never_falls_back_to_draft(self):
        for terminal, verification in (
            ("rejected", "rejected"),
            ("human_review", "human_review_required"),
            ("fallback", "agent_failed"),
        ):
            held = {**fixture, "terminal_status": terminal, "verification_status": verification}
            with self.subTest(terminal=terminal):
                missing = await self._request(held)
                self.assertIsNone(missing["final_response"])
                self.assertEqual(missing["terminal_status"], terminal)
                self.assertEqual(missing["verification_status"], verification)
                self.assertNotIn("release_blocked_reason", missing)
                explicit = await self._request({**held, "final_response": "Reported diagnostic, not released."})
                self.assertIsNone(explicit["final_response"])
                self.assertEqual(explicit["diagnostic_response"], "Reported diagnostic, not released.")
                self.assertEqual(explicit["terminal_status"], terminal)
                self.assertEqual(explicit["verification_status"], verification)

    async def test_one_sided_acceptance_markers_cannot_supply_missing_answer(self):
        for terminal, verification in (
            ("accepted", "accepted"),
            ("human_review", "verified_and_accepted"),
        ):
            body = await self._request({**fixture, "terminal_status": terminal, "verification_status": verification})
            self.assertIsNone(body["final_response"])
            self.assertEqual(body["terminal_status"], "human_review")
            self.assertEqual(body["verification_status"], "human_review_required")
            self.assertEqual(body["release_blocked_reason"], "missing_final_response")



    async def test_joint_markers_must_be_explicit_and_consistent_on_both_routes(self):
        final = "Explicit candidate not necessarily released."
        for route in ("/verify", "/api/v1/verify"):
            for changes in (
                {"terminal_status": "human_review"},
                {"verification_status": "accepted"},
                {"verification_status": None},
                {"verification_status": {"bad": "status"}},
                {"terminal_status": {"bad": "status"}},
                {"judge_result": None},
                {"judge_result": {"decision": "ABSTAIN"}},
                {"judge_result": {"decision": "CORRECT"}, "judge": {"decision": "ACCEPT"}},
                {"judge_result": {"decision": "ACCEPT"}, "judge": {"decision": "REJECT"}},
                {"judge_result": {"unknown": "decision"}, "judge": {"decision": "ACCEPT"}},
                {"judge_result": "ACCEPT"},
                {"judge_result": {"decision": {"bad": "decision"}}},
            ):
                with self.subTest(route=route, changes=changes):
                    body = await self._request({**fixture, **changes, "final_response": final}, route)
                    self.assertIsNone(body["final_response"])
                    self.assertEqual(body["diagnostic_response"], final)
                    self.assertEqual(body["terminal_status"], "human_review")
                    self.assertEqual(body["verification_status"], "human_review_required")
                    self.assertEqual(body["release_blocked_reason"], "acceptance_markers_inconsistent")

    async def test_legacy_only_explicit_accept_is_compatible_when_other_markers_are_valid(self):
        body = await self._request({
            **fixture, "judge_result": None, "judge": {"decision": "ACCEPT"},
            "final_response": "Explicit legacy-compatible final.",
        }, "/api/v1/verify")
        self.assertEqual(body["final_response"], "Explicit legacy-compatible final.")
        self.assertIsNone(body["diagnostic_response"])
        self.assertEqual(body["terminal_status"], "accepted")
        self.assertEqual(body["verification_status"], "verified_and_accepted")
        self.assertNotIn("release_blocked_reason", body)



class VerifyOriginAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def _request(self, route, origin_headers, *, regex="", method="POST"):
        api = _fixture_api(cors_regex=regex)
        calls = []

        async def fake_graph(**kwargs):
            calls.append(kwargs)
            return {**fixture, "final_response": "Synthetic explicit final"}

        api.run_verification = fake_graph
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://127.0.0.1:8000",
        ) as client:
            response = await client.request(method, route, headers=origin_headers,
                json={"user_query": "Synthetic query"} if method == "POST" else None)
        return response, calls

    async def test_disallowed_supplied_origin_post_never_executes_graph(self):
        # CORS middleware alone can omit response headers while still executing
        # a directly sent POST; the server admission dependency must reject it.
        for route in ("/verify", "/api/v1/verify"):
            for origin in ("https://untrusted.example.test", "null", "", "https://untrusted.example.test/path",
                           "http://127.0.0.1:8765.evil.test", "http://127.0.0.1:8765, http://127.0.0.1:8000",
                           "http://127.0.0.1:8765?", "http://127.0.0.1:8765/"):
                with self.subTest(route=route, origin=origin):
                    response, calls = await self._request(route, [("Origin", origin)])
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json(), {"detail": "Verification origin is not allowed"})
                    self.assertEqual(calls, [])
            response, calls = await self._request(route, [
                ("Origin", "http://127.0.0.1:8765"), ("Origin", "https://untrusted.example.test")])
            self.assertEqual(response.status_code, 403)
            self.assertEqual(calls, [])
            response, calls = await self._request(route, [
                ("Host", "untrusted.example.test"), ("X-Forwarded-Host", "untrusted.example.test"),
                ("Origin", "http://untrusted.example.test")])
            self.assertEqual(response.status_code, 403)
            self.assertEqual(calls, [])

    async def test_allowed_origin_same_origin_and_originless_clients_preserved(self):
        regex = r"https://preview-[0-9]+\.example\.test"
        for route in ("/verify", "/api/v1/verify"):
            for headers, expected_acao in (
                ([], None),
                ([("Origin", "http://127.0.0.1:8000")], None),
                ([("Origin", "http://127.0.0.1:8765")], "http://127.0.0.1:8765"),
                ([("Origin", "https://preview-42.example.test")], "https://preview-42.example.test"),
            ):
                with self.subTest(route=route, headers=headers):
                    response, calls = await self._request(route, headers, regex=regex)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["final_response"], "Synthetic explicit final")
                    self.assertEqual(response.headers.get("access-control-allow-origin"), expected_acao)
                    self.assertEqual(len(calls), 1)
            response, calls = await self._request(route, [("Origin", "https://preview-42.example.test.attacker.test")], regex=regex)
            self.assertEqual(response.status_code, 403)
            self.assertEqual(calls, [])

    async def test_cors_preflight_keeps_existing_allow_and_deny_behavior(self):
        for route in ("/verify", "/api/v1/verify"):
            for origin, expected in (("http://127.0.0.1:8765", 200), ("https://untrusted.example.test", 400)):
                response, calls = await self._request(route, [
                    ("Origin", origin), ("Access-Control-Request-Method", "POST"),
                    ("Access-Control-Request-Headers", "content-type")], method="OPTIONS")
                self.assertEqual(response.status_code, expected)
                self.assertEqual(response.headers.get("access-control-allow-origin"), origin if expected == 200 else None)
                self.assertEqual(calls, [])

if __name__ == "__main__":
    unittest.main()
