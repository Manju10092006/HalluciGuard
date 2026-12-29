// Map the REAL backend POST /verify response to the UI's `verification` shape.
// This is the production path; nothing here fabricates a verdict.
export function mapVerifyResponse(resp, content, mode) {
  const vs = String(resp?.verification_status || "unverified").toLowerCase();
  let verdict =
    vs.includes("contradict") || vs.includes("hallucinat") ? "contradicted" :
    vs.includes("conflict") ? "conflicted" :
    (vs.includes("verif") && !vs.includes("unverif")) || vs === "supported" ? "supported" :
    vs.includes("human_review") || vs.includes("agent_failed") || vs.includes("reject") ? "needs_review" :
    "unverified";
  const reports = resp?.verifier?.claim_evidence || [];
  const evidence = [];
  let evSeq = 0;
  const claims = reports.map((r, i) => {
    const evIds = (r.evidence || []).map((e) => {
      const id = e.evidence_id || `e${++evSeq}`;
      const rel = String(e.entailment_label || "").toLowerCase();
      let domain = e.source || "";
      try { domain = new URL(e.url).hostname; } catch {}
      evidence.push({
        id, source: e.source || "Source", domain,
        title: e.title || "Reference passage",
        relationship: rel.includes("entail") || rel.includes("support") ? "supports"
          : rel.includes("contra") ? "contradicts" : "neutral",
        excerpt: e.snippet || "", url: e.url || "",
      });
      return id;
    });
    return {
      id: r.claim_id || `c${i + 1}`,
      text: r.claim_text || content,
      status: String(r.verdict || "unverified").toLowerCase().replace(/^verdictlabel\./, ""),
      evidence_ids: evIds,
    };
  });
  if (evidence.length === 0 && (verdict === "supported" || verdict === "contradicted")) {
    verdict = "insufficient";
  }
  const corr = resp?.corrector || resp?.correction_result || {};
  const pipeline = Object.entries(resp?.agent_outcomes || {})
    .filter(([, o]) => o && o.executed)
    .map(([agent, o]) => ({ agent: agent.replace(/_/g, " "), detail: String(o.status || "completed") }));
  return {
    verdict,
    answer: resp?.final_response || resp?.draft_response || "",
    explanation: evidence.length === 0
      ? "No evidence was returned, so this claim was not verified."
      : resp?.judge?.reason || resp?.judge_result?.reason || resp?.detector_note || "",
    correction: corr.corrected_text || null,
    original_claim: verdict === "contradicted" ? content : null,
    claims,
    evidence,
    pipeline: pipeline.length ? pipeline : [{ agent: "verifier", detail: verdict }],
    mode,
    counts: {
      sources: evidence.length,
      supporting: claims.filter((c) => c.status.includes("verif") && !c.status.includes("unverif")).length,
      contradicting: claims.filter((c) => c.status.includes("contradict")).length,
    },
    verification_status: resp?.verification_status,
  };
}

