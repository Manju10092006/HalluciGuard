import assert from "node:assert/strict";
import { test } from "node:test";
import { PAGE_HISTORY_LIMITS as limits, attemptCount, sessionAdmission, replaceSession, removeSession, createRequestGate } from "../src/lib/page-history.mjs";

const session = (id, attempts, succeeds = true) => ({
  id,
  messages: Array.from({ length: attempts }, (_, index) => [
    { id: `${id}-u-${index}`, sender: "user", text: "synthetic query" },
    ...(succeeds ? [{ id: `${id}-r-${index}`, sender: "halluciguard", text: "synthetic answer", sources: ["synthetic evidence"] }] : []),
  ]).flat(),
});

test("per-conversation admission counts queries, including failed requests, not answer rows", () => {
  const success = session("a", limits.attemptsPerConversation - 1);
  assert.equal(attemptCount(success), 5);
  assert.equal(sessionAdmission([success], "a"), null);
  assert.equal(sessionAdmission([session("a", 6)], "a"), "conversation_limit");
  assert.equal(sessionAdmission([session("a", 6, false)], "a"), "conversation_limit");
  assert.equal(sessionAdmission([session("a", 6)], null), null);
});

test("six conversations are retained and a seventh is refused; existing conversations remain available", () => {
  const sessions = Array.from({ length: limits.conversations }, (_, i) => session(String(i), 1));
  assert.equal(sessionAdmission(sessions.slice(0, -1), null), null);
  assert.equal(sessionAdmission(sessions, null), "session_limit");
  assert.equal(sessionAdmission(sessions, "0"), null);
  assert.equal(sessions.length, 6);
  assert.ok(sessions.every(entry => entry.messages.length === 2));
});

test("page-wide total is bounded independently of session or per-chat counts", () => {
  const sessions = ["a", "b", "c", "d"].map(id => session(id, 4, false));
  sessions.push(session("e", 1));
  assert.equal(sessionAdmission(sessions, "e"), null);
  const full = replaceSession(sessions, session("e", 2, false));
  assert.equal(full.reduce((sum, entry) => sum + attemptCount(entry), 0), limits.attemptsTotal);
  assert.equal(sessionAdmission(full, "a"), "page_limit");
  assert.equal(sessionAdmission(full, null), "page_limit");
});

test("replacement is non-mutating and preserves all other chat evidence; explicit removal frees capacity", () => {
  const original = [session("first", 3), session("second", 2)];
  const next = session("second", 3);
  const replaced = replaceSession(original, next);
  assert.deepEqual(replaced.map(entry => entry.id), ["second", "first"]);
  assert.equal(replaced[1], original[0]);
  assert.equal(original[1].messages.length, 4);
  assert.equal(replaced[0], next);
  const full = Array.from({ length: 6 }, (_, i) => session(String(i), 1));
  const reduced = removeSession(full, "4");
  assert.equal(full.length, 6);
  assert.equal(reduced.length, 5);
  assert.equal(reduced.find(entry => entry.id === "0"), full[0]);
  assert.equal(sessionAdmission(reduced, null), null);
  assert.deepEqual(removeSession(reduced, "unknown"), reduced);
});

test("single-flight gate blocks duplicate admission and stale completion", () => {
  const gate = createRequestGate();
  const first = gate.start();
  assert.ok(first instanceof AbortController);
  assert.equal(gate.busy(), true);
  assert.equal(gate.start(), null);
  gate.finish(first);
  assert.equal(gate.busy(), false);
  const second = gate.start();
  assert.equal(gate.owns(first), false);
  gate.finish(first);
  assert.equal(gate.owns(second), true);
  assert.equal(gate.start(), null);
  gate.finish(second);
  assert.equal(gate.busy(), false);
});

test("disposal aborts the request and invalidates stale asynchronous completion", () => {
  const gate = createRequestGate();
  const old = gate.start();
  gate.dispose();
  assert.equal(old.signal.aborted, true);
  assert.equal(gate.owns(old), false);
  const newer = gate.start();
  gate.finish(old);
  assert.equal(gate.owns(newer), true);
  gate.dispose();
  assert.equal(newer.signal.aborted, true);
  assert.equal(gate.busy(), false);
});
