import assert from "node:assert/strict";
import test from "node:test";
import { mapVerifyResponse } from "./verifyResponse.js";

test("verified status with no evidence does not imply verification", () => {
  const result = mapVerifyResponse({
    verification_status: "verified_and_accepted",
    verifier: { claim_evidence: [{ claim_id: "c1", claim_text: "Claim.", verdict: "verified", evidence: [] }] },
  }, "Claim.", "standard");
  assert.equal(result.verdict, "insufficient");
  assert.match(result.explanation, /not verified/);
  assert.equal(result.counts.sources, 0);
});
