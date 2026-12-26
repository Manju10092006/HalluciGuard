import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { mapChatVerification, verifyChatQuery, VERIFY_DISPLAY_LIMITS, VerificationDisplayLimitError, evidenceCitation } from "../src/lib/verify-chat.mjs";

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

const limits = VERIFY_DISPLAY_LIMITS;
const passageFixture = (i = 1) => ({ snippet: `Synthetic passage ${i}`, entailment_label: "entailment", url: "https://example.test/passage" });
const claimFixture = (i = 1, count = 0) => ({ claim_text: `Synthetic claim ${i}`, verdict: "verified", evidence: Array.from({ length: count }, (_, j) => passageFixture(j)) });
const withClaims = (claims, extra = {}) => ({ ...accepted, ...extra, verifier: { claim_evidence: claims } });

test("accepts exact display count ceilings with complete claims and passage order", () => {
  const claims = Array.from({ length: limits.claims }, (_, i) => claimFixture(i + 1, i < limits.passagesTotal / limits.passagesPerClaim ? limits.passagesPerClaim : 0));
  const result = mapChatVerification(withClaims(claims));
  assert.equal(result.text, accepted.final_response);
  assert.equal(result.claims.length, limits.claims);
  assert.equal(result.sources.length, limits.passagesTotal);
  assert.equal(result.claims.at(-1).text, "Synthetic claim 64");
  assert.equal(result.sources.at(-1).id, "04-31");
  assert.equal(result.evidenceSummary.totalSources, limits.passagesTotal);
  assert.equal(result.evidenceSummary.supportingCount, limits.passagesTotal);
});

test("rejects the entire result for any count overflow, including empty records", () => {
  for (const claims of [
    Array(limits.claims + 1).fill(null),
    [{ claim_text: "", evidence: Array(limits.passagesPerClaim + 1).fill(null) }],
    [...Array.from({ length: 4 }, (_, i) => claimFixture(i, limits.passagesPerClaim)), claimFixture(5, 1)],
  ]) {
    assert.throws(() => mapChatVerification(withClaims(claims)), VerificationDisplayLimitError);
    assert.throws(() => mapChatVerification(withClaims(claims, { terminal_status: "human_review" })), VerificationDisplayLimitError);
  }
});

test("accepts exact individual text sizes and rejects over-budget strings before normalizing", () => {
  const largeAnswer = "a".repeat(limits.answer);
  const largeClaim = "c".repeat(limits.claim);
  const largeExcerpt = "e".repeat(limits.excerpt);
  const result = mapChatVerification(withClaims([{ claim_text: largeClaim, evidence: [{ snippet: largeExcerpt, title: "t".repeat(limits.title), source: "s".repeat(limits.source) }] }], { final_response: largeAnswer }));
  assert.equal(result.text, largeAnswer);
  assert.equal(result.claims[0].text, largeClaim);
  assert.equal(result.sources[0].excerpt, largeExcerpt);
  for (const oversized of [
    { ...accepted, final_response: largeAnswer + " " },
    withClaims([{ claim_text: largeClaim + " ", evidence: [] }]),
    withClaims([{ claim_text: "a", evidence: [{ snippet: largeExcerpt + " " }] }]),
    withClaims([{ claim_text: "a", evidence: [{ snippet: "b", title: "t".repeat(limits.title + 1) }] }]),
    withClaims([{ claim_text: "a", evidence: [{ snippet: "b", source: "s".repeat(limits.source + 1) }] }]),
    withClaims([{ claim_text: "a", evidence: [{ snippet: "b", url: "https://example.test/" + "x".repeat(limits.url) }] }]),
    { ...accepted, verification_status: ".".repeat(limits.label + 1) },
    { ...accepted, agent_outcomes: { verifier: { executed: true, reason: "r".repeat(limits.stageReason + 1) } } },
  ]) assert.throws(() => mapChatVerification(oversized), VerificationDisplayLimitError);
});

test("bounds combined strings even when every individual field is within its limit", () => {
  const evidence = Array.from({ length: 32 }, (_, i) => ({ snippet: "a".repeat(i === 31 ? limits.excerpt - 1 : limits.excerpt) }));
  const result = { verifier: { claim_evidence: [{ claim_text: "a", evidence }] } };
  assert.equal(mapChatVerification(result).sources.length, 32);
  evidence[31].snippet += "a";
  assert.throws(() => mapChatVerification(result), VerificationDisplayLimitError);
});

test("a small HTTP JSON body can still exceed the structural budget; no partial result escapes", async () => {
  const oversized = withClaims(Array.from({ length: limits.claims + 1 }, (_, i) => claimFixture(i)));
  const body = JSON.stringify(oversized);
  assert.ok(body.length < 100000);
  await assert.rejects(verifyChatQuery("fixture", {
    backendUrl: "http://127.0.0.1",
    fetchImpl: async () => new Response(body, { headers: { "Content-Type": "application/json" } }),
  }), VerificationDisplayLimitError);
});

test("citation navigation rejects unsafe and ambiguous URL syntax without altering backend configuration rules", () => {
  for (const value of [
    "javascript:alert(1)", "data:text/html,fixture", "file:///fixture",
    "blob:https://example.test/id", "//example.test/path", "https:example.test",
    "https:///example.test", "https://user:password@example.test/path",
    "https://example.test@other.test", "https://%65xample.test", "https://exa\tmple.test/path",
    "https://example.test\\@other.test", "https://example.test/white space", 42, {},
  ]) {
    const nav = evidenceCitation(value);
    assert.equal(nav.status, "unsupported", String(value));
    assert.equal(nav.parsed, null);
  }
  for (const value of [undefined, null, "", "   "]) {
    assert.deepEqual(evidenceCitation(value), { status: "not_reported", parsed: null });
  }
  const nav = evidenceCitation(" HTTPS://Example.TEST:443/a%20b?q=x#fragment ");
  assert.equal(nav.status, "reported_http_url");
  assert.equal(nav.parsed.hostname, "example.test");
  assert.equal(nav.parsed.href, "https://example.test/a%20b?q=x#fragment");
  assert.equal(evidenceCitation("http://example.test:8080/source").parsed.href, "http://example.test:8080/source");
});

test("citation metadata preserves reported evidence and relationship without inventing a host or link", () => {
  const result = mapChatVerification({
    ...accepted,
    verifier: { claim_evidence: [{
      claim_text: "Fixture claim",
      verdict: "verified",
      evidence: [
        { snippet: "<script>fixture text</script>", source: "Reported archive", title: "Reported article", url: "https:example.test", entailment_label: "entailment" },
        { snippet: "No cited URL", source: "example.test", entailment_label: "neutral" },
        { snippet: "Reported linked evidence", source: "Different reported publisher", url: "https://example.test/path", entailment_label: "contradiction" },
      ],
    }] },
  });
  assert.equal(result.text, accepted.final_response);
  const [malformed, missing, linked] = result.sources;
  assert.deepEqual(
    result.sources.map(({ citationStatus, domain, url, reportedSource }) => ({ citationStatus, domain, url, reportedSource })),
    [
      { citationStatus: "unsupported", domain: "", url: "", reportedSource: "Reported archive" },
      { citationStatus: "not_reported", domain: "", url: "", reportedSource: "example.test" },
      { citationStatus: "reported_http_url", domain: "example.test", url: "https://example.test/path", reportedSource: "Different reported publisher" },
    ],
  );
  assert.equal(malformed.excerpt, "<script>fixture text</script>");
  assert.equal(malformed.title, "Reported article");
  assert.equal(malformed.relationship, "Supports claim");
  assert.equal(missing.relationship, "Neutral passage");
  assert.equal(linked.relationship, "Contradicts claim");
  assert.deepEqual(result.evidenceSummary, { totalSources: 3, supportingCount: 1, contradictingCount: 1, contextCount: 1 });
});
