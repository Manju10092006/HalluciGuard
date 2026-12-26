const STAGES = [
  ["base_llm", "Base LLM"], ["claim_analyzer", "Claim Analyzer"], ["detector", "Detector"],
  ["verifier", "Verifier"], ["judge", "Judge"], ["corrector", "Corrector"],
  ["reverifier", "ReVerifier"], ["memory", "Memory"],
];

const text = (value) => typeof value === "string" ? value.trim() : "";
const array = (value) => Array.isArray(value) ? value : [];
const key = (value) => text(value).toLowerCase().split(".").at(-1);
const url = (value) => {
  if (typeof value !== "string") return null;
  try {
    const parsed = new URL(value);
    return ["http:", "https:"].includes(parsed.protocol) && !parsed.username && !parsed.password ? parsed : null;
  } catch {
    return null;
  }
};

// Citation URLs come from an untrusted verifier response. Require an explicit
// absolute HTTP(S) authority and reject ambiguous syntax rather than relying
// on the URL parser's repair rules (e.g. https:host, embedded tabs, backslashes).
// This is syntactic eligibility for user navigation, not source validation.
export function evidenceCitation(value) {
  if (value == null || (typeof value === "string" && !value.trim())) {
    return { status: "not_reported", parsed: null };
  }
  if (typeof value !== "string") return { status: "unsupported", parsed: null };
  const candidate = value.trim();
  const authority = /^https?:\/\/([^/?#]+)/i.exec(candidate)?.[1];
  if (!authority || /[\s\u0000-\u001f\u007f\\]/u.test(candidate) || /[@%]/.test(authority)) {
    return { status: "unsupported", parsed: null };
  }
  const parsed = url(candidate);
  return parsed
    ? { status: "reported_http_url", parsed }
    : { status: "unsupported", parsed: null };
}

const humanize = (value) => text(value).replaceAll("_", " ");
const JUDGE_PRESENTATIONS = {
  accepted: { status: "SUPPORTED", title: "Answer released", tone: "supported" },
  rejected: { status: "CONTRADICTED", title: "Answer withheld", tone: "contradicted" },
  human_review: { status: "INSUFFICIENT_EVIDENCE", title: "Human review required", tone: "insufficient" },
  fallback: { status: "UNCERTAIN", title: "Verification incomplete", tone: "insufficient" },
};

// Per-result display cost limits, independent of decoded response byte size.
// Count raw report/passage entries (including empty ones) and bound strings
// before trimming, URL parsing, splitting labels, or constructing UI state.
// Never slice evidence or release only the leading portion of an answer.
export const VERIFY_DISPLAY_LIMITS = Object.freeze({
  claims: 64,
  passagesPerClaim: 32,
  passagesTotal: 128,
  answer: 32768,
  claim: 8192,
  excerpt: 8192,
  title: 1024,
  source: 512,
  url: 4096,
  label: 128,
  stageReason: 4096,
  totalText: 262144,
});

export class VerificationDisplayLimitError extends Error {
  constructor() {
    super("Verification response exceeds this workspace's display limits");
    this.name = "VerificationDisplayLimitError";
  }
}

function assertDisplayBudget(response) {
  const limits = VERIFY_DISPLAY_LIMITS;
  const fail = () => { throw new VerificationDisplayLimitError(); };
  let totalText = 0;
  let totalPassages = 0;
  const measure = (value, limit) => {
    if (typeof value !== "string") return;
    totalText += value.length;
    if (value.length > limit || totalText > limits.totalText) fail();
  };
  measure(response.terminal_status, limits.label);
  measure(response.verification_status, limits.label);
  measure(response.judge_result?.decision, limits.label);
  measure(response.judge?.decision, limits.label);
  measure(response.final_response, limits.answer);
  const reports = array(response.verifier?.claim_evidence);
  if (reports.length > limits.claims) fail();
  for (const report of reports) {
    const passages = array(report?.evidence);
    totalPassages += passages.length;
    if (passages.length > limits.passagesPerClaim || totalPassages > limits.passagesTotal) fail();
    measure(report?.claim_text, limits.claim);
    measure(report?.verdict, limits.label);
    for (const passage of passages) {
      measure(passage?.snippet, limits.excerpt);
      measure(passage?.title, limits.title);
      measure(passage?.source, limits.source);
      measure(passage?.url, limits.url);
      measure(passage?.entailment_label, limits.label);
    }
  }
  for (const [id] of STAGES) {
    const outcome = response.agent_outcomes?.[id];
    measure(outcome?.status, limits.label);
    measure(outcome?.reason, limits.stageReason);
  }
}

/** Map the backend contract, never a draft or correction candidate, to the answer surface. */
export function mapChatVerification(response) {
  if (!response || typeof response !== "object" || Array.isArray(response)) throw new Error("Invalid verification response");
  assertDisplayBudget(response);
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
      const citation = evidenceCitation(passage.url);
      const label = key(passage.entailment_label);
      const relationshipTone = label === "entailment" ? "supported"
        : label === "contradiction" ? "contradicted" : "neutral";
      const relationship = relationshipTone === "supported" ? "Supports claim"
        : relationshipTone === "contradicted" ? "Contradicts claim"
        : label === "neutral" ? "Neutral passage" : "Relationship not reported";
      sources.push({
        id: `${claimNumber}-${passageIndex}`,
        title: text(passage.title) || "Evidence passage",
        domain: citation.parsed?.hostname || "",
        url: citation.parsed?.href || "",
        citationStatus: citation.status,
        reportedSource: text(passage.source),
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
