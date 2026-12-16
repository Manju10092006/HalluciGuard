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
