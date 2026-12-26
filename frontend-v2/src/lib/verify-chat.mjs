const STAGES = [
  ["base_llm", "Base LLM"], ["claim_analyzer", "Claim Analyzer"], ["detector", "Detector"],
  ["verifier", "Verifier"], ["judge", "Judge"], ["corrector", "Corrector"],
  ["reverifier", "ReVerifier"], ["memory", "Memory"],
];

const text = (value) => typeof value === "string" ? value.trim() : "";
const array = (value) => Array.isArray(value) ? value : [];
const key = (value) => text(value).toLowerCase().split(".").at(-1);
const url = (value) => {
  try {
    const parsed = new URL(value);
    return ["http:", "https:"].includes(parsed.protocol) && !parsed.username && !parsed.password ? parsed : null;
  } catch {
    return null;
  }
};
const humanize = (value) => text(value).replaceAll("_", " ");
const JUDGE_PRESENTATIONS = {
  accepted: { status: "SUPPORTED", title: "Answer released", tone: "supported" },
  rejected: { status: "CONTRADICTED", title: "Answer withheld", tone: "contradicted" },
  human_review: { status: "INSUFFICIENT_EVIDENCE", title: "Human review required", tone: "insufficient" },
  fallback: { status: "UNCERTAIN", title: "Verification incomplete", tone: "insufficient" },
};

/** Map the backend contract, never a draft or correction candidate, to the answer surface. */
export function mapChatVerification(response) {
  if (!response || typeof response !== "object" || Array.isArray(response)) throw new Error("Invalid verification response");
  const terminal = key(response.terminal_status);
  const verification = key(response.verification_status);
  const decision = key(response.judge_result?.decision || response.judge?.decision);
  const permitsRelease = terminal === "accepted" && decision === "accept" && verification === "verified_and_accepted";
  const finalAnswer = text(response.final_response);
  const released = Boolean(permitsRelease && finalAnswer);
  const knownHold = ["rejected", "human_review", "fallback"].includes(terminal);
  const presentation = released || knownHold
    ? JUDGE_PRESENTATIONS[terminal]
    : { status: "UNCERTAIN", title: "Release not confirmed", tone: "insufficient" };
  const reports = array(response.verifier?.claim_evidence);
  const sources = [];
  const claims = reports.flatMap((report, index) => {
    const claimText = text(report?.claim_text);
    if (!claimText) return [];
    const claimNumber = String(index + 1).padStart(2, "0");
    const verdict = key(report.verdict) || "unverified";
    let evidenceExcerpt = "";
    for (const [passageIndex, passage] of array(report.evidence).entries()) {
      const excerpt = text(passage?.snippet);
      if (!excerpt) continue;
      const citation = url(passage.url);
      const label = key(passage.entailment_label);
      const relationshipTone = label === "entailment" ? "supported"
        : label === "contradiction" ? "contradicted" : "neutral";
      const relationship = relationshipTone === "supported" ? "Supports claim"
        : relationshipTone === "contradicted" ? "Contradicts claim"
        : label === "neutral" ? "Neutral passage" : "Relationship not reported";
      sources.push({
        id: `${claimNumber}-${passageIndex}`,
        title: text(passage.title) || "Evidence passage",
        domain: citation?.hostname || text(passage.source) || "Source not reported",
        url: citation?.href || "",
        excerpt, relationshipTone, relationship, claimNumber,
      });
      evidenceExcerpt ||= excerpt;
    }
    return [{
      number: claimNumber, text: claimText, status: humanize(verdict), evidenceExcerpt,
      tone: ["verified", "supported"].includes(verdict) ? "supported"
        : ["contradicted", "hallucinated"].includes(verdict) ? "contradicted" : "insufficient",
    }];
  });
  const stages = STAGES.flatMap(([id, name]) => {
    const outcome = response.agent_outcomes?.[id];
    if (!outcome || typeof outcome.executed !== "boolean") return [];
    const status = key(outcome.status);
    return [{
      id, name, reason: text(outcome.reason),
      label: outcome.executed === false
        ? (status === "not_required" ? "Not required" : "Did not run")
        : (humanize(status) || "Executed; outcome not reported"),
    }];
  });
  const statusDescription = released
    ? "The backend reported that the Judge accepted this answer. Inspect the claim reports and evidence below."
    : knownHold
      ? "The backend did not release this answer. Claim reports below are diagnostic, not verification of the whole answer."
      : "The backend did not provide a confirmed Judge release.";
  return {
    text: released ? finalAnswer : "No answer was released.",
    status: presentation.status, statusTitle: presentation.title,
    statusTone: presentation.tone, statusDescription,
    claimTraceIsDiagnostic: !released,
    claims, sources, stages,
    evidenceSummary: {
      totalSources: sources.length,
      supportingCount: sources.filter((item) => item.relationshipTone === "supported").length,
      contradictingCount: sources.filter((item) => item.relationshipTone === "contradicted").length,
      contextCount: sources.filter((item) => item.relationshipTone === "neutral").length,
    },
  };
}

// Decoded-byte ceiling (not Content-Length alone, which may describe compressed data).
// The verifier sends potentially numerous claim/evidence records; bound the browser's
// memory exposure without silently truncating a report or releasing partial output.
const MAX_VERIFY_RESPONSE_BYTES = 8 * 1024 * 1024;

async function discardBody(response) {
  // Never replace the intended error with cancellation or transport failure.
  try { await response.body?.cancel(); } catch {}
}

async function readVerificationJSON(response) {
  const mediaType = (response.headers.get("content-type") || "").split(";", 1)[0].trim().toLowerCase();
  if (mediaType !== "application/json" && !/^application\/[\w.+-]+\+json$/.test(mediaType)) {
    await discardBody(response);
    throw new Error("Verification service returned a non-JSON response");
  }
  const lengthHeader = response.headers.get("content-length");
  if (lengthHeader && /^\d+$/.test(lengthHeader) && Number(lengthHeader) > MAX_VERIFY_RESPONSE_BYTES) {
    await discardBody(response);
    throw new Error("Verification response exceeds the size limit");
  }
  if (!response.body) throw new Error("Verification service returned an empty response");

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let received = 0;
  let data = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (received > MAX_VERIFY_RESPONSE_BYTES) throw new Error("Verification response exceeds the size limit");
      data += decoder.decode(value, { stream: true });
    }
    data += decoder.decode();
    return JSON.parse(data);
  } catch (error) {
    if (error instanceof SyntaxError || error instanceof TypeError) {
      throw new Error("Verification service returned invalid JSON or unreadable data");
    }
    throw error;
  } finally {
    try { await reader.cancel(); } catch {}
    reader.releaseLock();
  }
}

export async function verifyChatQuery(query, { backendUrl, fetchImpl = fetch, signal } = {}) {
  if (!text(query) || text(query).length > 20000) throw new Error("Invalid query length");
  const base = url(text(backendUrl));
  if (!base || base.search || base.hash) throw new Error("Verification backend has not been configured");
  const response = await fetchImpl(`${base.href.replace(/\/+$/, "")}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_query: text(query), generation_mode: "normal" }),
    credentials: "omit",
    cache: "no-store",
    redirect: "error",
    signal,
  });
  if (!response.ok) {
    await discardBody(response);
    throw new Error(`Verification service HTTP ${response.status}`);
  }
  return mapChatVerification(await readVerificationJSON(response));
}
