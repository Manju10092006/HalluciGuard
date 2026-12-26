import { evidenceCitation } from "./verify-chat.mjs";

export const VERIFICATION_REPORT_FILENAME = "halluciguard-verification-report.json";
const REPORT_SCHEMA = "halluciguard-verification-report/v1";

export function isReleasedResult(message) {
  return !!message && message.claimTraceIsDiagnostic === false
    && message.status === "SUPPORTED" && message.statusTitle === "Answer released"
    && typeof message.text === "string" && !!message.text.trim();
}

const strings = (row, fields) => !!row && fields.every(field => typeof row[field] === "string");

// Export only the display-model fields of one released case, not the original
// backend object, user's query, browser/account data or conversation history.
export function makeVerificationReport(message) {
  if (!isReleasedResult(message) || !Array.isArray(message.claims)
    || !Array.isArray(message.sources) || !Array.isArray(message.stages)) return null;
  if (!message.claims.every(row => strings(row, ["number", "text", "status", "evidenceExcerpt"]))
    || !message.sources.every(row => strings(row, ["claimNumber", "title", "reportedSource", "url", "citationStatus", "excerpt", "relationship", "relationshipTone"]))
    || !message.stages.every(row => strings(row, ["id", "name", "label", "reason"]))) return null;

  return {
    schema: REPORT_SCHEMA,
    release: "Backend-reported Judge acceptance; not independent verification.",
    sharingNotice: "This local report contains the displayed case text. Review before sharing.",
    citationNotice: "Source names, passages and relationships are reported by the verifier. This workspace did not independently validate them. Only the reported URL origin is included; paths, query strings and fragments are omitted to avoid exporting potentially sensitive URL details.",
    answer: message.text,
    claims: message.claims.map(row => ({
      number: row.number,
      text: row.text,
      reportedVerdict: row.status,
      evidenceExcerpt: row.evidenceExcerpt,
    })),
    passages: message.sources.map(row => {
      const citation = row.citationStatus === "reported_http_url" ? evidenceCitation(row.url) : null;
      return {
        claimNumber: row.claimNumber,
        title: row.title,
        reportedSource: row.reportedSource,
        citationStatus: citation?.parsed ? "reported_http_url"
          : row.citationStatus === "not_reported" ? "not_reported" : "unsupported",
        reportedOrigin: citation?.parsed?.origin || null,
        excerpt: row.excerpt,
        reportedRelationship: row.relationship,
        relationshipTone: row.relationshipTone,
      };
    }),
    stages: message.stages.map(row => ({
      id: row.id,
      name: row.name,
      reportedOutcome: row.label,
      reason: row.reason,
    })),
  };
}

// Only call from a user's explicit click. Blob URL is local and short-lived;
// no fetch, storage, API key, authentication token or prior history is read.
export function requestVerificationReportDownload(message, platform = globalThis) {
  let report;
  try { report = makeVerificationReport(message); } catch { return false; }
  if (!report) return false;
  let anchor;
  let href;
  let requested = false;
  try {
    const payload = JSON.stringify(report, null, 2) + "\n";
    const blob = new platform.Blob([payload], { type: "application/json;charset=utf-8" });
    href = platform.URL.createObjectURL(blob);
    anchor = platform.document.createElement("a");
    anchor.href = href;
    anchor.download = VERIFICATION_REPORT_FILENAME;
    anchor.hidden = true;
    platform.document.body.appendChild(anchor);
    anchor.click();
    requested = true;
  } catch {
    // No simulated report or download success when the browser rejects it.
  } finally {
    try { anchor?.remove(); } catch {}
    if (href) {
      const revoke = () => {
        try { platform.URL.revokeObjectURL(href); } catch {}
      };
      if (requested) {
        try { platform.setTimeout(revoke, 1000); } catch { revoke(); }
      } else revoke();
    }
  }
  return requested;
}
