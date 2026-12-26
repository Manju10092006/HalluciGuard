import assert from "node:assert/strict";
import { test } from "node:test";
import { mapChatVerification } from "../src/lib/verify-chat.mjs";
import { makeVerificationReport, isReleasedResult, requestVerificationReportDownload, VERIFICATION_REPORT_FILENAME } from "../src/lib/verification-report.mjs";

const backend = {
  terminal_status: "accepted",
  verification_status: "verified_and_accepted",
  judge_result: { decision: "ACCEPT", hidden_metadata: "NEVER EXPORT INTERNAL JUDGE" },
  final_response: "The synthetic gate closes at six.",
  draft_response: "NEVER EXPORT HIDDEN DRAFT",
  correction_result: { corrected_text: "NEVER EXPORT UNCONFIRMED REPAIR" },
  api_key: "NEVER EXPORT BACKEND TOKEN",
  verifier: { claim_evidence: [{
    claim_text: "The synthetic gate closes at six.",
    verdict: "verified",
    evidence: [
      { title: "Hours", source: "Reported City", snippet: "Hours are 9–6.", entailment_label: "entailment", url: "https://example.test/private-path?token=NEVER-EXPORT-URL-TOKEN#fragment" },
      { title: "Secondary", source: "<img src=x onerror=alert(1)>", snippet: "<script>literal fixture text</script>", entailment_label: "neutral", url: "javascript:alert(1)" },
      { title: "Archive", snippet: "No URL was supplied.", entailment_label: "contradiction" },
    ],
  }] },
  agent_outcomes: {
    verifier: { executed: true, status: "completed" },
    corrector: { executed: false, status: "not_required", reason: "No repair required" },
  },
};

test("released single-case report uses explicit display fields and honest citation origin disclosure", () => {
  const displayed = { ...mapChatVerification(backend), sender: "halluciguard", id: "NEVER EXPORT SESSION ID",
    query: "NEVER EXPORT USER QUERY", authToken: "NEVER EXPORT AUTH TOKEN", history: ["NEVER EXPORT OTHER CHAT"],
    draft_response: backend.draft_response, rawBackend: backend };
  assert.equal(isReleasedResult(displayed), true);
  const report = makeVerificationReport(displayed);
  assert.equal(report.schema, "halluciguard-verification-report/v1");
  assert.equal(report.answer, backend.final_response);
  assert.match(report.release, /not independent verification/);
  assert.match(report.citationNotice, /paths, query strings and fragments are omitted/);
  assert.deepEqual(report.claims, [{ number: "01", text: backend.final_response, reportedVerdict: "verified", evidenceExcerpt: "Hours are 9–6." }]);
  assert.deepEqual(report.passages.map(row => [row.citationStatus, row.reportedOrigin, row.reportedRelationship]), [
    ["reported_http_url", "https://example.test", "Supports claim"],
    ["unsupported", null, "Neutral passage"],
    ["not_reported", null, "Contradicts claim"],
  ]);
  assert.equal(report.passages[1].reportedSource, "<img src=x onerror=alert(1)>");
  assert.equal(report.passages[1].excerpt, "<script>literal fixture text</script>");
  assert.deepEqual(report.stages, [
    { id: "verifier", name: "Verifier", reportedOutcome: "completed", reason: "" },
    { id: "corrector", name: "Corrector", reportedOutcome: "Not required", reason: "No repair required" },
  ]);
  const serialized = JSON.stringify(report);
  assert.ok(!serialized.includes("NEVER EXPORT"));
  assert.ok(!serialized.includes("NEVER-EXPORT-URL-TOKEN"));
  assert.ok(!serialized.includes("private-path"));
  assert.ok(!serialized.includes("javascript:"));
});

test("no report for held, unconfirmed, malformed or raw backend results", () => {
  assert.equal(makeVerificationReport(backend), null);
  for (const payload of [
    { terminal_status: "human_review" },
    { terminal_status: "rejected" },
    { terminal_status: "fallback" },
    { judge_result: { decision: "ABSTAIN" } },
    { verification_status: "unknown" },
    { final_response: "" },
  ]) {
    const message = mapChatVerification({ ...backend, ...payload });
    assert.equal(isReleasedResult(message), false);
    assert.equal(makeVerificationReport(message), null);
  }
  const displayed = mapChatVerification(backend);
  assert.equal(makeVerificationReport({ ...displayed, claims: null }), null);
  assert.equal(makeVerificationReport({ ...displayed, sources: [null] }), null);
  const noTrace = mapChatVerification({ ...backend, verifier: null, agent_outcomes: null });
  const report = makeVerificationReport(noTrace);
  assert.deepEqual(report.claims, []);
  assert.deepEqual(report.passages, []);
  assert.deepEqual(report.stages, []);
});

function browserFixture({ failClick = false } = {}) {
  const log = [], blobs = [];
  const anchor = {
    click() { log.push("click"); if (failClick) throw new Error("Synthetic click failure"); },
    remove() { log.push("remove"); },
  };
  return {
    log, blobs, anchor,
    platform: {
      Blob, URL: { createObjectURL(blob) { blobs.push(blob); return "blob:synthetic-only"; }, revokeObjectURL(url) { log.push("revoke " + url); } },
      document: { createElement(tag) { assert.equal(tag, "a"); return anchor; }, body: { appendChild(node) { assert.equal(node, anchor); log.push("append"); } } },
      setTimeout(fn, ms) { assert.equal(ms, 1000); log.push("scheduled cleanup"); fn(); },
    },
  };
}

test("explicit download uses only a local JSON Blob, fixed filename, and cleans up", async () => {
  const { platform, anchor, blobs, log } = browserFixture();
  const message = mapChatVerification(backend);
  assert.equal(blobs.length, 0);
  assert.equal(requestVerificationReportDownload(message, platform), true);
  assert.equal(anchor.href, "blob:synthetic-only");
  assert.equal(anchor.download, VERIFICATION_REPORT_FILENAME);
  assert.equal(anchor.hidden, true);
  assert.equal(blobs.length, 1);
  assert.match(blobs[0].type, /^application\/json/);
  assert.deepEqual(JSON.parse(await blobs[0].text()), makeVerificationReport(message));
  assert.deepEqual(log, ["append", "click", "remove", "scheduled cleanup", "revoke blob:synthetic-only"]);
});

test("held case never creates a Blob and browser click failure does not claim a download", () => {
  const { platform, blobs, log } = browserFixture({ failClick: true });
  const held = mapChatVerification({ ...backend, terminal_status: "human_review" });
  assert.equal(requestVerificationReportDownload(held, platform), false);
  assert.equal(blobs.length, 0);
  assert.deepEqual(log, []);
  assert.equal(requestVerificationReportDownload(mapChatVerification(backend), platform), false);
  assert.equal(blobs.length, 1);
  assert.deepEqual(log, ["append", "click", "remove", "revoke blob:synthetic-only"]);
});
