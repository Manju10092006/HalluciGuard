"""Loopback-only synthetic /verify adapter for paired frontend/backend tests.

Never imports real orchestration graph, providers, auth storage, dotenv or models.
The pinned existing fixture loads exact API and release-boundary source files.
"""
import argparse
import copy
import hashlib
import importlib.util
import socket
from pathlib import Path

import uvicorn
from starlette.responses import JSONResponse

PINNED = {
    "orchestration/api.py": "9cff60a2036274102f6b223131b0d5f2c9e27dc8",
    "orchestration/release_boundary.py": "78fa6ef98aef802caba3d03de58f8e02b850a681",
    "orchestration/request_budget.py": "ef8a869a4602b005723b7434c388610872100c17",
    "orchestration/tests/test_api_release_boundary.py": "d58d2f86f5a3d2f1fea011f7f5a873c02d6bc512",
}

def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

def create_fixture(backend_root):
    for rel, expected in PINNED.items():
        actual = git_blob(backend_root / rel)
        if actual != expected:
            raise RuntimeError(f"Pinned backend file mismatch: {rel}")
    spec = importlib.util.spec_from_file_location("_pair_fixture_tests",
        backend_root / "orchestration/tests/test_api_release_boundary.py")
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    api = fixture_module._fixture_api()
    return fixture_app(api)

def fixture_app(api):
    base = {
        "terminal_status": "accepted",
        "verification_status": "verified_and_accepted",
        "judge_result": {"decision": "ACCEPT", "reason": "Synthetic stage decision"},
        "draft_response": "DRAFT SENTINEL - NOT RELEASED",
        "llm_response": "LEGACY DRAFT SENTINEL - NOT RELEASED",
        "verifier": {"claim_evidence": [{
            "claim_text": "Fixture east gate closes at six.",
            "verdict": "verified",
            "evidence": [{"title": "Fixture hours", "source": "Synthetic archive",
                          "snippet": "Fixture opening hours end at 6 p.m.",
                          "url": "https://example.test/hours",
                          "entailment_label": "entailment"}],
        }]},
        "agent_outcomes": {
            "judge": {"executed": True, "status": "completed"},
            "corrector": {"executed": False, "status": "not_required"},
        },
        "trace": [],
    }
    cases = {
        "Pair accepted": {"final_response": "Released fixture answer."},
        "Pair held": {"terminal_status": "human_review", "verification_status": "human_review_required",
                      "judge_result": {"decision": "ABSTAIN"}, "final_response": "HELD SENTINEL"},
        "Pair missing": {},
        "Pair conflict": {"judge": {"decision": "REJECT"}, "final_response": "CONFLICT SENTINEL"},
        "Pair display limit": {"final_response": "OVERLIMIT SENTINEL",
            "verifier": {"claim_evidence": [
                {"claim_text": f"Over-budget fixture claim {n}", "verdict": "verified"}
                for n in range(65)
            ]}},
        "Pair byte limit": {"final_response": "BYTE LIMIT SENTINEL",
            "draft_response": "X" * (9 * 1024 * 1024)},
    }
    seen = []
    async def fake_graph(**kwargs):
        query = kwargs.get("user_query")
        if kwargs.get("generation_mode") != "normal" or kwargs.get("llm_response"):
            raise RuntimeError("Unexpected synthetic request")
        if kwargs.get("conversation_history"):
            raise RuntimeError("Unexpected synthetic conversation history")
        if query == "Pair failure":
            seen.append(query)
            raise RuntimeError("Synthetic stage failure")
        if query not in cases:
            raise RuntimeError("Unknown synthetic request")
        seen.append(query)
        return copy.deepcopy({**base, **cases[query]})
    api.run_verification = fake_graph

    async def restricted(scope, receive, send):
        if scope["type"] != "http":
            raise RuntimeError("Fixture only supports HTTP; lifespan must be disabled")
        path, method = scope["path"], scope["method"]
        headers = dict(scope["headers"])
        if b"authorization" in headers or b"cookie" in headers:
            return await JSONResponse({"error": "Fixture refuses credentials"}, status_code=400)(scope, receive, send)
        # This sole test-only path reports a fixed sequence of synthetic query IDs.
        if path == "/__pair_fixture_seen" and method == "GET":
            return await JSONResponse({"seen": seen})(scope, receive, send)
        if path == "/health" and method == "GET" and not scope["query_string"]:
            return await api.app(scope, receive, send)
        if path in {"/verify", "/api/v1/verify"} and method in {"POST", "OPTIONS"} and not scope["query_string"]:
            # CORS itself comes from the actual API middleware, not this wrapper.
            return await api.app(scope, receive, send)
        return await JSONResponse({"error": "Fixture route disabled"}, status_code=404)(scope, receive, send)

    return restricted

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-root", type=Path, required=True)
    args = parser.parse_args()
    app = create_fixture(args.backend_root)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        # Exclusive loopback ownership: a port conflict fails before any request.
        listener.bind(("127.0.0.1", 8766))
        listener.listen(128)
        print("PAIR_FIXTURE_BOUND", flush=True)
        uvicorn.Server(uvicorn.Config(app, lifespan="off", access_log=False,
                                      log_level="warning")).run(sockets=[listener])

if __name__ == "__main__":
    main()
