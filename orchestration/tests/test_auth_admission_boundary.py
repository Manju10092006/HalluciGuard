"""Actual auth/token lookup and product route admission, with synthetic users.

No disk DB, Google, provider, graph startup, external network or real credentials.
The exact auth module is loaded without its import-time DB initialization; then
its real schema and functions run against a disposable SQLite memory connection.
"""
import ast
import datetime
import importlib.util
import os
import sqlite3
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import jwt

ROOT = Path(__file__).resolve().parents[2]
AUTH_SOURCE = (ROOT / "orchestration/auth.py").read_text(encoding="utf-8")
SECRET = "fixture-only-auth-admission-secret-not-for-deployment"


def load_api_fixture():
    spec = importlib.util.spec_from_file_location(
        "_auth_admission_api_fixture", ROOT / "orchestration/tests/test_api_release_boundary.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    return fixture


class MemoryConnection(sqlite3.Connection):
    def close(self):
        # Actual auth functions close the connection; retain only this fixture
        # connection so multiple operations share the same in-memory DB.
        pass


def fixture_auth():
    tree = ast.parse(AUTH_SOURCE)
    init_calls = [node for node in tree.body if isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Call)
                  and isinstance(node.value.func, ast.Name)
                  and node.value.func.id == "init_auth_db"]
    assert len(init_calls) == 1
    tree.body.remove(init_calls[0])

    def no_network(*args, **kwargs):
        raise AssertionError("Real network dependency accessed")

    requests = types.ModuleType("requests")
    requests.get = no_network
    module = types.ModuleType("_synthetic_auth_admission")
    module.__file__ = "orchestration/auth.py"
    with patch.dict(sys.modules, {"requests": requests}), patch.dict(os.environ, {}, clear=True):
        exec(compile(tree, "orchestration/auth.py", "exec"), module.__dict__)

    conn = sqlite3.connect(":memory:", factory=MemoryConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    module._get_db_connection = lambda: conn
    # A dedicated synthetic secret; never read or modify configured credentials.
    module._jwt_secret = lambda: SECRET
    module.init_auth_db()
    return module, conn


class AuthAdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.auth, self.conn = fixture_auth()
        self.addCleanup(sqlite3.Connection.close, self.conn)
        self.user, self.token = self.auth.register_user(
            "new-account@example.test", "synthetic-password", "Synthetic account")
        self.stale = self.auth.create_jwt_token(
            "missing-old-subject", "new-account@example.test", "Old account")
        self.orphan = self.auth.create_jwt_token(
            "missing-other-subject", "missing@example.test", "Missing account")
        now = datetime.datetime.now(datetime.timezone.utc)
        self.expired = jwt.encode({"sub": self.user["id"], "iat": now - datetime.timedelta(days=8),
                                   "exp": now - datetime.timedelta(days=1)}, SECRET, algorithm="HS256")

    def account_rows(self):
        return [tuple(row) for row in self.conn.execute(
            "SELECT id,email,name,password_salt,password_hash,auth_provider FROM users ORDER BY id")]

    def test_signed_stale_subject_never_replaces_newer_same_email_account(self):
        before = self.account_rows()
        rejected = False
        try:
            self.auth.get_user_by_token(self.stale)
        except ValueError:
            rejected = True
        # Compare before any second token lookup, which previously could also
        # replace the account. This directly detects the destructive SQL path.
        self.assertEqual(self.account_rows(), before)
        self.assertTrue(rejected)
        self.assertEqual(self.auth.get_user_by_token(self.token)["id"], self.user["id"])
        logged_in, _ = self.auth.authenticate_user("new-account@example.test", "synthetic-password")
        self.assertEqual(logged_in["id"], self.user["id"])

    def test_unknown_subject_is_not_recreated_and_expired_token_is_denied(self):
        before = self.account_rows()
        for token in (self.orphan, self.expired):
            with self.subTest(token_type="synthetic"):
                with self.assertRaises(ValueError):
                    self.auth.get_user_by_token(token)
        self.assertEqual(self.account_rows(), before)

    async def test_auth_me_and_history_reject_stale_subject_without_changing_rows(self):
        fixture = load_api_fixture()
        api = fixture._fixture_api()
        api.get_user_by_token = self.auth.get_user_by_token
        api.get_user_history = self.auth.get_user_history
        before = self.account_rows()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                     base_url="http://127.0.0.1:8000") as client:
            for route in ("/auth/me", "/api/history"):
                response = await client.get(route, headers={"Authorization": "Bearer " + self.stale})
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.headers.get("www-authenticate"), "Bearer")
            response = await client.get("/auth/me", headers={"Authorization": "Bearer " + self.token})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["user"]["id"], self.user["id"])
        self.assertEqual(self.account_rows(), before)

    async def test_verification_aliases_reject_supplied_invalid_or_ambiguous_auth_before_graph(self):
        fixture = load_api_fixture()
        api = fixture._fixture_api()
        api.get_user_by_token = self.auth.get_user_by_token
        api.save_user_history = self.auth.save_user_history
        calls = []
        async def fake_graph(**kwargs):
            calls.append(kwargs)
            return {**fixture.fixture, "final_response": "Synthetic released answer"}
        api.run_verification = fake_graph
        before = self.account_rows()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                     base_url="http://127.0.0.1:8000") as client:
            for route in ("/verify", "/api/v1/verify"):
                for headers in (
                    [("Authorization", "")],
                    [("Authorization", "Basic synthetic")],
                    [("Authorization", "Bearer ")],
                    [("Authorization", "Bearer invalid.token")],
                    [("Authorization", "Bearer " + self.stale)],
                    [("Authorization", "Bearer " + self.expired)],
                    [("Authorization", "Bearer " + self.token), ("Authorization", "Bearer invalid.token")],
                ):
                    with self.subTest(route=route, case=len(headers)):
                        response = await client.post(route, json={"user_query": "Synthetic query"}, headers=headers)
                        self.assertEqual(response.status_code, 401)
                        self.assertEqual(response.headers.get("www-authenticate"), "Bearer")
                        self.assertEqual(calls, [])
        self.assertEqual(self.account_rows(), before)
        self.assertEqual(self.auth.get_user_history(self.user["id"]), [])

    async def test_originless_guest_and_valid_bearer_keep_their_distinct_semantics(self):
        fixture = load_api_fixture()
        api = fixture._fixture_api()
        lookups, saves, calls = [], [], []
        def get_user(token):
            lookups.append("lookup")
            return self.auth.get_user_by_token(token)
        def save(user_id, query, result):
            saves.append(user_id)
            return self.auth.save_user_history(user_id, query, result)
        async def fake_graph(**kwargs):
            # Valid authentication is already resolved, before graph work.
            calls.append(len(lookups))
            return {**fixture.fixture, "final_response": "Synthetic released answer"}
        api.get_user_by_token = get_user
        api.save_user_history = save
        api.run_verification = fake_graph
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                     base_url="http://127.0.0.1:8000") as client:
            for route in ("/verify", "/api/v1/verify"):
                anonymous = await client.post(route, json={"user_query": "Synthetic guest"})
                self.assertEqual(anonymous.status_code, 200)
                signed = await client.post(route, json={"user_query": "Synthetic signed"},
                    headers={"Authorization": "Bearer " + self.token})
                self.assertEqual(signed.status_code, 200)
                self.assertEqual(signed.json()["final_response"], "Synthetic released answer")
        self.assertEqual(lookups, ["lookup", "lookup"])
        self.assertEqual(calls, [0, 1, 1, 2])
        self.assertEqual(saves, [self.user["id"], self.user["id"]])
        self.assertEqual(len(self.auth.get_user_history(self.user["id"])), 2)


if __name__ == "__main__":
    unittest.main()
