import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { mapChatVerification, verifyChatQuery } from "../src/lib/verify-chat.mjs";

const accepted = {
  terminal_status: "accepted",
  verification_status: "verified_and_accepted",
  judge_result: { decision: "ACCEPT" },
  final_response: "The east gate closes at six.",
  draft_response: "Never display this draft as the answer.",
  verifier: {
    claim_evidence: [{
      claim_id: "c1", claim_text: "The east gate closes at six.", verdict: "verified",
      evidence: [{
        evidence_id: "e1", title: "Park hours", source: "Fixture City",
        snippet: "East gate hours: 9 a.m. to 6 p.m.",
        entailment_label: "entailment", url: "https://example.test/hours",
      }, {
        evidence_id: "e2", snippet: "A map lists the east gate.",
        entailment_label: "neutral", url: "data:text/html,untrusted",
      }],
    }],
  },
  agent_outcomes: {
    verifier: { executed: true, status: "completed" },
    corrector: { executed: false, status: "not_required", reason: "No repair required" },
    reverifier: { executed: false, status: "not_required" },
  },
};

test("shows released text, authentic claim relationships, and reported stage outcomes", () => {
  const result = mapChatVerification(accepted);
  assert.equal(result.text, accepted.final_response);
  assert.equal(result.statusTitle, "Answer released");
  assert.equal(result.claims[0].text, accepted.verifier.claim_evidence[0].claim_text);
  assert.equal(result.sources[0].claimNumber, "01");
  assert.equal(result.sources[0].relationship, "Supports claim");
  assert.equal(result.sources[1].relationship, "Neutral passage");
  assert.equal(result.sources[1].url, "");
  assert.equal(result.evidenceSummary.supportingCount, 1);
  assert.deepEqual(result.stages.map(({ name, label }) => [name, label]), [
    ["Verifier", "completed"], ["Corrector", "Not required"], ["ReVerifier", "Not required"],
  ]);
});

test("never promotes a draft, unverified repair, or unconfirmed release to the answer surface", () => {
  for (const terminal_status of ["human_review", "rejected", "fallback", "unknown", undefined]) {
    const result = mapChatVerification({ ...accepted, terminal_status,
      correction_result: { corrected_text: "Unverified repair." } });
    assert.equal(result.text, "No answer was released.");
    assert.equal(result.claimTraceIsDiagnostic, true);
    assert.equal(result.correction, undefined);
  }
  for (const payload of [
    { verification_status: "detector_safe_fast_path" },
    { judge_result: { decision: "ABSTAIN" } },
    { final_response: null },
  ]) assert.equal(mapChatVerification({ ...accepted, ...payload }).text, "No answer was released.");
});

test("missing traces and absent source text produce no invented rows", () => {
  const result = mapChatVerification({
    terminal_status: "human_review", judge: { decision: "ABSTAIN" },
    verifier: { claim_evidence: [{ claim_text: "Fixture claim", evidence: [{}] }] },
  });
  assert.deepEqual(result.sources, []);
  assert.deepEqual(result.stages, []);
  assert.equal(result.statusTitle, "Human review required");
});

test("uses the real POST contract and does not synthesize a response when the service fails", async (t) => {
  const received = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    const data = JSON.parse(body);
    received.push({ method: req.method, path: req.url, data, auth: req.headers.authorization });
    res.setHeader("Content-Type", "application/json");
    if (data.user_query === "unavailable") res.statusCode = 503;
    res.end(JSON.stringify(accepted));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise((resolve, reject) => server.close((err) => err ? reject(err) : resolve())));
  const backendUrl = `http://127.0.0.1:${server.address().port}`;
  assert.equal((await verifyChatQuery("  What are park hours?  ", { backendUrl })).text, accepted.final_response);
  assert.deepEqual(received[0], {
    method: "POST", path: "/verify", auth: undefined,
    data: { user_query: "What are park hours?", generation_mode: "normal" },
  });
  await assert.rejects(verifyChatQuery("unavailable", { backendUrl }), /HTTP 503/);
  await assert.rejects(verifyChatQuery("query", { backendUrl: "" }), /not been configured/);
  assert.equal(received.length, 2);
});

test("accepts chunked JSON including a Unicode code point split between chunks", async () => {
  const body = new TextEncoder().encode(JSON.stringify({ ...accepted, final_response: "Gate opens 🌿" }));
  const split = body.indexOf(0xf0) + 1;
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(body.slice(0, split));
      controller.enqueue(body.slice(split));
      controller.close();
    },
  });
  const result = await verifyChatQuery("fixture", {
    backendUrl: "http://127.0.0.1",
    fetchImpl: async () => new Response(stream, {
      headers: { "Content-Type": "application/json; charset=utf-8" },
    }),
  });
  assert.equal(result.text, "Gate opens 🌿");
});

test("rejects non-JSON, invalid UTF-8, and malformed JSON before mapping", async () => {
  for (const [body, mediaType, message] of [
    ["<html>Gateway failure</html>", "text/html", /non-JSON/],
    [new Uint8Array([0xff, 0xff]), "application/json", /invalid JSON or unreadable/],
    ["{", "application/json", /invalid JSON or unreadable/],
  ]) {
    await assert.rejects(verifyChatQuery("fixture", {
      backendUrl: "http://127.0.0.1",
      fetchImpl: async () => new Response(body, { headers: { "Content-Type": mediaType } }),
    }), message);
  }
});

test("rejects oversized declared lengths and HTTP errors without consuming the body", async () => {
  for (const [status, headers, message] of [
    [200, { "Content-Type": "application/json", "Content-Length": String(8 * 1024 * 1024 + 1) }, /size limit/],
    [503, { "Content-Type": "application/json" }, /HTTP 503/],
  ]) {
    let cancelled = false;
    let pulls = 0;
    const stream = new ReadableStream({
      pull(controller) { pulls += 1; controller.enqueue(new Uint8Array([123])); },
      cancel() { cancelled = true; },
    }, { highWaterMark: 0 });
    await assert.rejects(verifyChatQuery("fixture", {
      backendUrl: "http://127.0.0.1",
      fetchImpl: async () => new Response(stream, { status, headers }),
    }), message);
    assert.equal(cancelled, true);
    assert.equal(pulls, 0);
  }
});

test("accepts the byte ceiling and cancels a stream crossing it even without Content-Length", async () => {
  const limit = 8 * 1024 * 1024;
  const json = new TextEncoder().encode(JSON.stringify(accepted));
  const padding = new Uint8Array(limit - json.length).fill(32);
  const exact = new ReadableStream({
    start(controller) {
      controller.enqueue(json);
      controller.enqueue(padding);
      controller.close();
    },
  });
  const opts = { backendUrl: "http://127.0.0.1" };
  const wrap = (stream) => new Response(stream, { headers: { "Content-Type": "application/json" } });
  assert.equal((await verifyChatQuery("fixture", { ...opts, fetchImpl: async () => wrap(exact) })).text, accepted.final_response);
  let cancelled = false;
  let next = 0;
  const oversized = new ReadableStream({
    pull(controller) {
      controller.enqueue([json, padding, new Uint8Array([32])][next++]);
    },
    cancel() { cancelled = true; },
  }, { highWaterMark: 0 });
  await assert.rejects(verifyChatQuery("fixture", { ...opts, fetchImpl: async () => wrap(oversized) }), /size limit/);
  assert.equal(cancelled, true);
  assert.equal(next, 3);
});

test("limits decompressed verifier output, not the encoded Content-Length", async (t) => {
  const { gzipSync } = await import("node:zlib");
  const encoded = gzipSync(JSON.stringify(accepted) + " ".repeat(8 * 1024 * 1024));
  assert.ok(encoded.length < 8 * 1024 * 1024);
  const server = createServer(async (req, res) => {
    for await (const chunk of req) { /* consume the synthetic query */ }
    res.writeHead(200, { "Content-Type": "application/json", "Content-Encoding": "gzip", "Content-Length": encoded.length });
    res.end(encoded);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise((resolve, reject) => server.close((err) => err ? reject(err) : resolve())));
  const backendUrl = `http://127.0.0.1:${server.address().port}`;
  await assert.rejects(verifyChatQuery("fixture", { backendUrl }), /size limit/);
});
