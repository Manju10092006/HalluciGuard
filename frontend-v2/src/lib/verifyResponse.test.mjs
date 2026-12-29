import assert from "node:assert/strict";
import test from "node:test";
import { mapVerifyResponse } from "./verifyResponse.js";

test("reused evidence keeps its relationship scoped to each claim", () => {
  const passage = {
    evidence_id: "shared-passage",
    source: "Wikipedia",
    title: "Java",
    url: "https://en.wikipedia.org/wiki/Java",
    snippet: "Java was released in 1995.",
  };
  const result = mapVerifyResponse({
    verification_status: "conflicted",
    verifier: {
      claim_evidence: [
        {
          claim_id: "c1",
          claim_text: "Java was released in 1995.",
          verdict: "verified",
          evidence: [{ ...passage, entailment_label: "entailment" }],
        },
        {
          claim_id: "c2",
          claim_text: "Java was released in 1990.",
          verdict: "contradicted",
          evidence: [{ ...passage, entailment_label: "contradiction" }],
        },
      ],
    },
  }, "Java release year", "standard");

  const linked = result.claims.map((claim) =>
    result.evidence
      .filter((item) => claim.evidence_ids.includes(item.id))
      .map((item) => item.relationship),
  );

  assert.deepEqual(linked, [["supports"], ["contradicts"]]);
  assert.equal(new Set(result.evidence.map((item) => item.id)).size, 2);
});
