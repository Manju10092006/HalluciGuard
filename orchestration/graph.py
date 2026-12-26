from __future__ import annotations

import asyncio
import math
import os
import sys
import uuid
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from services.base_llm_service import BaseLLMService
from .release_boundary import release_view
from .state import (
    HalluciGuardState,
    add_bus_message,
    add_error,
    add_trace,
    elapsed_ms,
    start_timer,
    utc_now,
)


def _dump(value: Any) -> Any:
    """Recursively serialize Pydantic models and dataclasses to plain dictionaries."""
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "model_dump"):
        return _dump(value.model_dump())
    if is_dataclass(value):
        return _dump(asdict(value))
    if isinstance(value, dict):
        return {k: _dump(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(v) for v in value]
    return value


def _valid_detector_score(value: Any) -> float | None:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


_QUERY_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of",
    "in", "on", "at", "to", "for", "and", "or", "but", "who", "whom", "whose",
    "what", "which", "when", "where", "why", "how", "that", "this", "these",
    "those", "it", "its", "as", "by", "from", "with", "about", "into", "do",
    "does", "did", "can", "could", "will", "would", "should", "has", "have",
    "had", "there", "their", "his", "her", "you", "your", "i", "me", "my",
})


def _salient_tokens(text: str) -> list[str]:
    """Lowercased, stopword-filtered content tokens (len>=3), lightly stemmed."""
    import re
    raw = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) < 3 or tok in _QUERY_STOPWORDS:
            continue
        out.append(_stem_token(tok))
    return out


def _stem_token(tok: str) -> str:
    """Very light suffix stripping so 'founder'/'founded'/'founders' align."""
    for suffix in ("ers", "er", "ing", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            return tok[: -len(suffix)]
    return tok


def _tokens_match(a: str, b: str) -> bool:
    """Equal stems, or a shared prefix of >=4 chars (handles minor inflection)."""
    if a == b:
        return True
    n = min(len(a), len(b))
    return n >= 4 and a[:n] == b[:n]


def _answer_addresses_query(query: str, answer: str, threshold: float = 0.6) -> bool:
    """GENERIC topicality check (Phase-4 invariant, no per-domain rules).

    A correction can be factually true yet answer a DIFFERENT question than the
    user asked (e.g. query 'Who founded Microsoft?' -> corrected 'Snehith is a
    Product Manager at Microsoft.'). Such an off-topic repair carries no
    contradiction and would otherwise sail through the re-verifier gate. We
    require the corrected answer to still cover the salient topic of the
    original query. This is purely entity/term coverage — never a hardcoded
    subject/relation. Returns True (do not block) when the query has no salient
    tokens to score against, so it can only ever *withhold* an accept, never
    create one.
    """
    q_tokens = _salient_tokens(query)
    if not q_tokens:
        return True
    a_tokens = _salient_tokens(answer)
    if not a_tokens:
        return False
    covered = sum(1 for qt in q_tokens if any(_tokens_match(qt, at) for at in a_tokens))
    return (covered / len(q_tokens)) >= threshold


def _validate_verdict(raw: str) -> str:
    """Validate a verdict string against allowed values.

    Raises ContractViolation for unknown verdicts instead of silently
    mapping them to UNVERIFIED.
    """
    from orchestration.schemas import ContractViolation

    valid_verdicts = {"verified", "contradicted", "unverified", "conflicted"}
    clean = raw.strip().lower()
    if clean not in valid_verdicts:
        raise ContractViolation(
            f"Invalid verifier verdict:\n"
            f"  received = \"{raw}\"\n"
            f"  expected = verified | contradicted | unverified | conflicted",
            agent="verifier",
            field="verdict",
            received=raw,
            expected="verified | contradicted | unverified | conflicted",
            ctx={"agent": "verifier", "field": "verdict", "received": raw, "expected_values": list(valid_verdicts)},
        )
    return clean


def _failure_update(
    state: HalluciGuardState, node: str, exc: BaseException, *, retryable: bool = False, error_type: str = None
) -> dict[str, Any]:
    """Generate a standardized state update dictionary for agent node failures."""
    etype = error_type or type(exc).__name__
    bus = add_bus_message(
        state,
        source_agent=node,
        target_agent="supervisor",
        message_type="ERROR_EVENT",
        payload={"error_type": etype, "message": "agent execution failed"},
        status="failed",
    )
    return {
        "errors": add_error(state, node, RuntimeError("agent execution failed"), retryable=retryable, error_type=etype),
        "error": f"{node} failed: {etype}",
        "route": "error",
        "terminal_status": "human_review" if retryable else "fallback",
        "verification_status": "agent_failed",
        "inter_agent_bus": bus,
        "updated_at": utc_now(),
        "trace": add_trace(
            state, node, "failed", error_type=etype, retryable=retryable
        ),
    }


async def _generate_node(state: HalluciGuardState) -> dict[str, Any]:
    """Base LLM node: Generate initial draft using OpenRouter if not pre-supplied."""
    node_start = start_timer()
    user_query = state.get("user_query", "")
    existing_response = state.get("llm_response", "")

    if existing_response and existing_response.strip():
        bus = add_bus_message(
            state,
            source_agent="caller",
            target_agent="supervisor",
            message_type="DRAFT_RESPONSE",
            payload={"draft": existing_response, "source": "pre_supplied"},
        )
        return {
            "draft_response": existing_response,
            "llm_response": existing_response,
            "base_llm": {
                "provider": "pre_supplied",
                "model": "caller_input",
                "latency_ms": 0,
            },
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "base_llm",
                "completed",
                latency_ms=0,
                provider="pre_supplied",
            ),
        }

    try:
        service = BaseLLMService()
        result = await service.generate(
            user_query=user_query,
            conversation_history=state.get("conversation_history", []),
            generation_mode=state.get("generation_mode", "normal"),
        )
        gen_result = _dump(result)
        if gen_result.get("status") not in {"success", "completed"}:
            exc = RuntimeError(str(gen_result.get("error") or "Base LLM generation failed"))
            update = _failure_update(state, "base_llm", exc)
            update["base_llm"] = gen_result
            update["final_response"] = "Base LLM generation failed. Please try again."
            return update

        draft = gen_result.get("draft_response", "")
        latency = gen_result.get("latency_ms", elapsed_ms(node_start))

        bus = add_bus_message(
            state,
            source_agent="base_llm",
            target_agent="supervisor",
            message_type="DRAFT_RESPONSE",
            payload={
                "draft": draft,
                "model": gen_result.get("model"),
                "provider": gen_result.get("provider"),
                "temperature": gen_result.get("temperature"),
            },
        )

        return {
            "draft_response": draft,
            "llm_response": draft,
            "final_response": draft,
            "base_llm": gen_result,
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "base_llm",
                "completed",
                latency_ms=latency,
                model=gen_result.get("model"),
                provider="openrouter",
            ),
        }
    except Exception as exc:
        update = _failure_update(state, "base_llm", exc)
        update["base_llm"] = {
            "provider": "openrouter",
            "status": "failed",
            "error": type(exc).__name__,
        }
        update["final_response"] = "Base LLM generation failed. Please try again."
        return update


def _generate_route(state: HalluciGuardState) -> str:
    if state.get("route") == "error" or not state.get("llm_response"):
        return "human_escalation"
    return "detector"


async def _detector_node(state: HalluciGuardState) -> dict[str, Any]:
    # Detector integration seam: the pre-retrieval pass extracts/triages claims.
    # The evidence-grounded classifier runs only when evidence is available, and
    # the bridge fails closed (routes to Verify) on any detector runtime failure;
    # it never fabricates an Accept or silently substitutes a different model.
    from .detector_bridge import run_detection
    from halluciguard_detector.phase1 import FAST_PATH_RELEASE_ENABLED

    node_start = start_timer()
    try:
        llm_resp = state.get("llm_response", "")
        if not llm_resp:
            raise ValueError("No LLM response available for detection.")

        def _run_detect():
            return run_detection(state["user_query"], llm_resp)

        detector = _dump(await asyncio.to_thread(_run_detect))
        if not isinstance(detector, dict):
            raise ValueError("invalid_detector_result")
        next_action = str(detector.get("next_action", ""))
        risk_level = str(detector.get("risk_level", "LOW")).upper()
        per_claim_results = list(detector.get("per_claim_results") or [])
        atomic_claims = [
            {
                "claim_id": str(item.get("claim_id") or f"c{index}"),
                "text": str(item.get("text") or "").strip(),
                "hallucination_probability": _valid_detector_score(item.get("hallucination_probability")),
                "risk_level": str(item.get("risk_level", "LOW")).upper(),
                "requires_verification": bool(
                    item.get("requires_verification", False)
                ),
            }
            for index, item in enumerate(per_claim_results, start=1)
            if str(item.get("text") or "").strip()
        ]
        if not atomic_claims:
            atomic_claims = [
                {
                    "claim_id": "c1",
                    "text": llm_resp,
                    "hallucination_probability": _valid_detector_score(detector.get("hallucination_probability")),
                    "risk_level": risk_level,
                    "requires_verification": True,
                }
            ]

        allow_fast_path = os.environ.get("ALLOW_DETECTOR_FAST_PATH", "false").lower() in ("true", "1")
        always_verify = os.environ.get("ALWAYS_VERIFY", "true").lower() in ("true", "1")
        is_stress = state.get("generation_mode") == "stress_test"
        detector_degraded = bool(detector.get("detector_degraded")) or str(detector.get("status", "")).lower() in {"failed", "degraded", "fallback", "unavailable"}
        score_valid = _valid_detector_score(detector.get("hallucination_probability")) is not None
        safe_fast_path = (FAST_PATH_RELEASE_ENABLED
                          and score_valid and detector.get("probability_available") is True
                          and detector.get("grounded") is True
                          and detector.get("calibrated") is True
                          and detector.get("inference_executed") is True
                          and str(detector.get("status", "")).lower() == "completed"
                          and risk_level == "LOW" and next_action.lower() == "accept")
        should_verify = (
            always_verify
            or not allow_fast_path
            or is_stress
            or detector_degraded
            or not safe_fast_path
            or risk_level in {"MEDIUM", "HIGH"}
            or next_action.lower().endswith("verify")
        )
        route = "verify" if should_verify else "accept"

        if route == "accept":
            bus = add_bus_message(
                state,
                source_agent="detector",
                target_agent="supervisor",
                message_type="DETECTOR_ACCEPT",
                payload={
                    "hallucination_probability": detector.get("hallucination_probability"),
                    "risk_level": detector.get("risk_level", "LOW"),
                },
            )
        else:
            bus = add_bus_message(
                state,
                source_agent="detector",
                target_agent="supervisor",
                message_type="SUSPICIOUS_CLAIMS",
                payload={
                    "suspicious_claims": atomic_claims,
                    "hallucination_probability": detector.get("hallucination_probability"),
                    "risk_level": detector.get("risk_level", "HIGH"),
                },
            )

        return {
            "detector": detector,
            "detector_result": detector,
            "detected_claims": atomic_claims,
            "route": route,
            "hallucination_probability": _valid_detector_score(detector.get("hallucination_probability")),
            "confidence": _valid_detector_score(detector.get("confidence_score")),
            "verification_status": (
                "detector_safe_fast_path"
                if route == "accept"
                else "verification_required"
            ),
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "detector",
                "completed",
                latency_ms=elapsed_ms(node_start),
                route=route,
                risk_level=detector.get("risk_level", "LOW"),
            ),
        }
    except Exception as exc:
        update = _failure_update(state, "detector", RuntimeError(type(exc).__name__))
        if str(state.get("llm_response") or "").strip():
            # The detector is OPTIONAL triage: on its failure we fail SAFE to the
            # Verifier, so the request has NOT failed. Clear the terminal
            # 'fallback'/error that _failure_update set so a later-accepted answer
            # is not mislabelled as a fallback; the detector error stays in
            # `errors` for observability (#35).
            update.update(
                route="verify",
                verification_status="verification_required",
                terminal_status=state.get("terminal_status"),
                error=None,
            )
        return update


def _detector_route(state: HalluciGuardState) -> str:
    if state.get("route") == "verify" and str(state.get("llm_response") or "").strip():
        return "verifier"
    if state.get("route") == "error":
        return "human_escalation"
    if state.get("route") == "verify":
        return "verifier"
    if state.get("route") == "accept":
        return "accept"  # Only the validated Detector node may set this route.
    return "verifier" if str(state.get("llm_response") or "").strip() else "human_escalation"


def _get_verifier_imports():
    """Import verifier agent classes with proper sys.path resolution."""
    verifier_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "agents", "verifier_agent")
    )
    if verifier_dir not in sys.path:
        sys.path.insert(0, verifier_dir)
    from api.pipeline import VerificationPipeline
    from schemas.models import SuspiciousClaim, VerifierInputV2

    return VerificationPipeline, SuspiciousClaim, VerifierInputV2


def _build_canonical_verifier_result(
    verifier: dict[str, Any], query_id: str, domain: str,
):
    """Transform raw verifier output into the canonical VerifierResult contract.

    BUG-001 FIX: Missing scores use 0.0, never fabricated optimism (0.8/0.9).
    Missing evidence scores are 0.0 because absence of evidence means no score.
    BUG-002 FIX: Unknown verdicts raise ContractViolation instead of defaulting to UNVERIFIED.
    """
    from orchestration.schemas import (
        VerifierResult as CanonicalVerifierResult,
        ClaimReport as CanonicalClaimReport,
        Evidence as CanonicalEvidence,
        VerdictLabel as CanonicalVerdictLabel,
        EntailmentLabel as CanonicalEntailmentLabel,
        ExecutionStatus,
        ContractViolation,
    )

    canonical_reports: list[CanonicalClaimReport] = []
    raw_reports = verifier.get("claim_evidence") or verifier.get("claim_reports", [])
    for report in raw_reports:
        if isinstance(report, CanonicalClaimReport):
            canonical_reports.append(report)
            continue
        c_id = report.get("claim_id", "c1")
        c_text = report.get("claim_text") or report.get("claim", "")
        # Canonicalize enum-repr verdicts ("VerdictLabel.verified") to the bare
        # value, matching the extraction in _verifier_node. Without use_enum_values
        # a dumped ClaimReport carries the enum whose str() is the prefixed form.
        verdict_raw = str(report.get("verdict", "")).strip().lower()
        if "." in verdict_raw:
            verdict_raw = verdict_raw.rsplit(".", 1)[-1]

        # BUG-002 FIX: Strict verdict validation
        # Only match exact known verdict strings, not prefixes.
        # Unknown strings like "verifed" raise ContractViolation.
        if verdict_raw in ("verified", "supported"):
            c_verdict = CanonicalVerdictLabel.VERIFIED
        elif verdict_raw in ("contradicted", "contradiction", "hallucinated"):
            c_verdict = CanonicalVerdictLabel.CONTRADICTED
        elif verdict_raw == "conflicted":
            c_verdict = CanonicalVerdictLabel.CONFLICTED
        elif verdict_raw in ("unverified", "unsupported", "unknown"):
            c_verdict = CanonicalVerdictLabel.UNVERIFIED
        elif verdict_raw == "":
            raise ContractViolation(
                f"Invalid verifier verdict: received empty string for claim {c_id}",
                agent="verifier", field="verdict", received="",
                expected="verified | contradicted | unverified | conflicted",
            )
        else:
            raise ContractViolation(
                f"Invalid verifier verdict:\n  received = \"{verdict_raw}\"\n  expected = verified | contradicted | unverified | conflicted",
                agent="verifier", field="verdict", received=verdict_raw,
                expected="verified | contradicted | unverified | conflicted",
            )

        canonical_ev_list: list[CanonicalEvidence] = []
        for ev in report.get("evidence", []):
            if isinstance(ev, CanonicalEvidence):
                canonical_ev_list.append(ev)
                continue
            raw_label = ev.get("entailment_label", "neutral")
            entail_raw = str(getattr(raw_label, "value", raw_label)).strip().lower()
            if entail_raw.startswith("entailmentlabel."):
                entail_raw = entail_raw.split(".", 1)[1]
            if entail_raw in {"contradiction", "contradicted", "contradicts", "refutes", "refuted"}:
                entail_lbl = CanonicalEntailmentLabel.CONTRADICTION
            elif entail_raw in {"entailment", "entails", "supported", "supports", "support"}:
                entail_lbl = CanonicalEntailmentLabel.ENTAILMENT
            else:
                entail_lbl = CanonicalEntailmentLabel.NEUTRAL

            # BUG-001 FIX: Missing scores use 0.0, not optimistic defaults
            canonical_ev_list.append(
                CanonicalEvidence(
                    evidence_id=str(ev.get("evidence_id") or uuid.uuid4()),
                    title=ev.get("title", ""),
                    source=ev.get("source", "Unknown"),
                    source_id=ev.get("source_id"),
                    url=ev.get("url"),
                    snippet=ev.get("snippet", ""),
                    entailment_label=entail_lbl,
                    entailment_score=float(ev.get("entailment_score", 0.0)),
                    credibility_score=float(ev.get("credibility_score", 0.0)),
                    nli_entailment=ev.get("nli_entailment"),
                    nli_contradiction=ev.get("nli_contradiction"),
                    nli_neutral=ev.get("nli_neutral"),
                    score_provenance=ev.get("score_provenance"),
                    relation_status=ev.get("relation_status"),
                )
            )

        # BUG-001 FIX: Missing scores use 0.0, not fabricated optimism
        canonical_reports.append(
            CanonicalClaimReport(
                claim_id=c_id,
                claim_text=c_text,
                verdict=c_verdict,
                support_score=float(report.get("support_score", 0.0)),
                contradiction_score=float(report.get("contradiction_score", 0.0)),
                confidence_score=float(report.get("confidence_score", report.get("trust_score", 0.0))),
                evidence=canonical_ev_list,
                retrieval_trace={key: value for key, value in (report.get("retrieval_trace") or {}).items()
                                 if key in {"backend_execution", "retrieval_degraded", "reranker_execution",
                                            "nli_execution", "evidence_flow", "subclaim_executions",
                                            "execution_origin", "cached_execution"}},
            )
        )

    # BUG-001 FIX: Missing overall confidence uses 0.0
    overall_evidence_conf = verifier.get("overall_evidence_confidence")
    overall_conf_raw = verifier.get("overall_confidence", overall_evidence_conf)
    overall_conf = float(overall_conf_raw) if overall_conf_raw is not None else 0.0

    # F2 FIX (was: hardcoded status=ExecutionStatus.COMPLETED).
    # VerifierOutputV2 has NO top-level status; it exposes per-stage
    # PipelineStageStatus entries where retrieval is marked "degraded" (zero
    # passages retrieved) or "failed" (adapter failure) — see
    # agents/verifier_agent/api/pipeline.py:787-805. Hardcoding COMPLETED told
    # the Judge and Re-Verifier that an *ungrounded* run was authoritative, so a
    # claim resting on no real evidence could be ACCEPTed (Judge L266 only
    # ABSTAINs on "failed") or slip through the Re-Verifier safety gate
    # (passed = COMPLETED and no contradictions). Derive the canonical status
    # from the worst stage instead: any failed -> FAILED, any degraded ->
    # DEGRADED, else COMPLETED. Absence of grounding is never "authoritative".
    stage_statuses: list[str] = []
    explicit_status = verifier.get("status")
    if explicit_status is not None:
        normalized_status = str(explicit_status).lower().rsplit(".", 1)[-1]
        stage_statuses.append(
            normalized_status if normalized_status in {"completed", "success", "failed", "degraded"}
            else "degraded"
        )
    for stage in verifier.get("pipeline_stages", []) or []:
        if isinstance(stage, dict):
            stage_statuses.append(str(stage.get("status", "")).lower())
        else:
            stage_statuses.append(str(getattr(stage, "status", "")).lower())
    if any("failed" in s for s in stage_statuses):
        derived_status = ExecutionStatus.FAILED
    elif any("degraded" in s for s in stage_statuses):
        derived_status = ExecutionStatus.DEGRADED
    else:
        derived_status = ExecutionStatus.COMPLETED

    return CanonicalVerifierResult(
        query_id=verifier.get("query_id", query_id),
        domain=verifier.get("domain", domain),
        claim_reports=canonical_reports,
        evidence=[ev for r in canonical_reports for ev in r.evidence],
        overall_confidence=overall_conf,
        status=derived_status,
    )


def _aggregate_verification_status(claims: list) -> str:
    """Aggregate claim-level verdicts into an answer-level VerificationStatus.

    BUG-003 FIX: Precedence rules (highest to lowest):
        1. Any CONTRADICTED -> CONTRADICTED
        2. Any CONFLICTED   -> CONFLICTED
        3. All VERIFIED     -> ALL_VERIFIED
        4. Mix of verified/unverified/unknown -> PARTIALLY_VERIFIED
        5. Everything else  -> UNVERIFIED
    """
    from orchestration.schemas import VerificationStatus

    verdicts = set()
    for claim in claims:
        v = str(getattr(claim, "verdict", ""))
        if hasattr(claim, "model_dump"):
            v = claim.model_dump().get("verdict", v)
        verdicts.add(str(v).strip().lower())

    if not verdicts:
        return VerificationStatus.UNVERIFIED.value

    has_contradicted = any(v in ("contradicted", "verdictlabel.contradicted") for v in verdicts)
    has_conflicted = any(v in ("conflicted", "verdictlabel.conflicted") for v in verdicts)
    all_verified = all(v in ("verified", "verdictlabel.verified") for v in verdicts)
    has_verified = any(v in ("verified", "verdictlabel.verified") for v in verdicts)

    if has_contradicted:
        return VerificationStatus.CONTRADICTED.value
    if has_conflicted:
        return VerificationStatus.CONFLICTED.value
    if all_verified:
        return VerificationStatus.ALL_VERIFIED.value
    if has_verified:
        return VerificationStatus.PARTIALLY_VERIFIED.value
    return VerificationStatus.UNVERIFIED.value


async def _claim_analyzer_node(state: HalluciGuardState) -> dict[str, Any]:
    """Extract ONLY the factual claims from the whole draft before retrieval.

    This is the single gate between the Base LLM draft and the Verifier. It
    overwrites ``detected_claims`` with factual-only claims so meta / discourse /
    opinion / instruction / transition / question spans never reach retrieval or
    the Verifier. It NEVER decides truth — that remains the Verifier's job.

    Fail-open: any analyzer error leaves the prior ``detected_claims`` untouched
    so the pipeline still runs; the deterministic fallback inside the analyzer
    already covers the offline / no-credential case.
    """
    node_start = start_timer()
    try:
        draft = (
            state.get("llm_response")
            or state.get("draft_response")
            or state.get("user_query")
            or ""
        )
        user_query = state.get("user_query", "")
        domain = state.get("domain", "general")

        from services.claim_analyzer import ClaimAnalyzer

        analysis = await ClaimAnalyzer().analyze(draft, user_query, domain)
        factual = analysis.factual_claims
        detected = [
            {
                "claim_id": c.claim_id,
                "text": c.claim_text,
                "search_queries": c.search_queries,
                "claim_type": c.claim_type,
                "original_sentence": c.original_sentence,
            }
            for c in factual
        ]
        trace = add_trace(
            state,
            "claim_analyzer",
            "completed",
            latency_ms=elapsed_ms(node_start),
            factual_count=len(factual),
            discarded_count=len(analysis.discarded),
            source=analysis.source,
            domain=analysis.domain,
        )
        return {
            "detected_claims": detected,
            "claims_gated": True,
            "claim_analysis": analysis.to_dict(),
            "domain": analysis.domain or domain,
            "trace": trace,
            "current_node": "claim_analyzer",
            "updated_at": utc_now(),
        }
    except Exception as exc:
        # Never block the pipeline on the gate; fall through with existing claims.
        trace = add_trace(
            state,
            "claim_analyzer",
            "failed",
            latency_ms=elapsed_ms(node_start),
            error_type=type(exc).__name__,
        )
        return {
            "trace": trace,
            "errors": add_error(state, "claim_analyzer", exc, retryable=False),
            "current_node": "claim_analyzer",
            "updated_at": utc_now(),
        }


async def _verifier_node(state: HalluciGuardState) -> dict[str, Any]:
    VerificationPipeline, SuspiciousClaim, VerifierInputV2 = _get_verifier_imports()
    node_start = start_timer()
    try:
        claim_text = (
            state.get("llm_response")
            or state.get("draft_response")
            or state.get("user_query")
            or ""
        )
        detected_claims = list(state.get("detected_claims") or [])
        suspicious_claims = [
            SuspiciousClaim(
                claim_id=str(item.get("claim_id") or f"c{index}"),
                text=str(item.get("text") or "").strip(),
            )
            for index, item in enumerate(detected_claims, start=1)
            if str(item.get("text") or "").strip()
        ]
        # Whole-draft fallback is ONLY valid when the Claim Analyzer gate did not
        # run. Once claims are gated, an empty list means "no checkable factual
        # claim" — verifying the raw draft would re-introduce the meta-sentence
        # leak (e.g. "Actually, that isn't correct.") the gate exists to prevent.
        if not suspicious_claims and not state.get("claims_gated"):
            suspicious_claims = [SuspiciousClaim(claim_id="c1", text=claim_text)]

        payload = VerifierInputV2(
            query_id=state.get("request_id")
            or state.get("execution_id")
            or str(uuid.uuid4()),
            domain=state.get("domain", "general"),
            suspicious_claims=suspicious_claims,
        )
        try:
            verifier_timeout = float(os.environ.get("VERIFIER_TIMEOUT_SECONDS", "120.0"))
            verifier_res = await asyncio.wait_for(VerificationPipeline().verify(payload), timeout=verifier_timeout)
            verifier = _dump(verifier_res)
        except asyncio.TimeoutError as timeout_exc:
            raise RuntimeError(
                f"Verifier timeout after {verifier_timeout}s: {timeout_exc}"
            ) from timeout_exc
        except Exception as exc:
            raise RuntimeError(
                f"Verifier failed: {type(exc).__name__}: {exc}"
            ) from exc

        expected_claims = {str(c.claim_id): str(c.text) for c in suspicious_claims}
        returned_reports = verifier.get("claim_evidence", [])
        returned_claims = {str(r.get("claim_id")): str(r.get("claim_text")) for r in returned_reports}
        if len(returned_reports) != len(expected_claims) or returned_claims != expected_claims:
            raise ValueError("Verifier report does not cover the requested claims exactly")

        judge_pairs: list[dict[str, Any]] = []
        evidence_all: list[dict[str, Any]] = []
        nli_results: list[dict[str, Any]] = []
        claims: list[dict[str, Any]] = []

        for report in verifier.get("claim_evidence", []):
            # A ClaimReport dumped without use_enum_values yields the VerdictLabel
            # enum, whose str() is the repr form "VerdictLabel.verified" (mixin str
            # enums still use Enum.__str__). Canonicalize to the bare value before the
            # strict contract check — the same enum-prefixed form _aggregate_verification_status
            # already defends against. This preserves the Verifier's factual verdict.
            verdict_raw = str(report.get("verdict", "")).strip().lower()
            if "." in verdict_raw:
                verdict_raw = verdict_raw.rsplit(".", 1)[-1]
            # BUG-002 FIX: Validate verdict strictly
            try:
                clean_verdict = _validate_verdict(verdict_raw)
            except Exception:
                clean_verdict = "unverified"
                raise

            if clean_verdict == "contradicted":
                clean_verdict = "contradicted"
            elif clean_verdict == "conflicted":
                clean_verdict = "conflicted"
            elif clean_verdict == "verified":
                clean_verdict = "verified"

            claims.append({
                "claim_id": report.get("claim_id"),
                "text": report.get("claim_text"),
                "verdict": clean_verdict,
            })
            evidence_items = report.get("evidence", [])
            for evidence in evidence_items:
                evidence_all.append(evidence)
                nli_results.append({
                    "claim": report.get("claim_text", ""),
                    "label": evidence.get("entailment_label"),
                    "score": evidence.get("entailment_score"),
                })
                judge_pairs.append({
                    "claim": report.get("claim_text", ""),
                    "evidence": evidence.get("snippet", ""),
                    "source": evidence.get("source", ""),
                    "url": evidence.get("url", ""),
                    "entailment_label": evidence.get("entailment_label", "neutral"),
                    "entailment_score": evidence.get("entailment_score", 0.0),
                    "credibility_score": evidence.get("credibility_score", 0.0),
                })

        bus = add_bus_message(
            state,
            source_agent="verifier",
            target_agent="supervisor",
            message_type="VERIFICATION_RESULT",
            payload={
                "claims_count": len(claims),
                "evidence_count": len(evidence_all),
            },
        )

        canonical_verifier_result = _build_canonical_verifier_result(
            verifier, payload.query_id, payload.domain
        )

        # BUG-003 FIX: Use VerificationStatus enum for answer-level aggregation
        verification_status = _aggregate_verification_status(canonical_verifier_result.claim_reports)

        return {
            "verifier": verifier,
            "verifier_result": _dump(canonical_verifier_result),
            "claims": claims,
            "judge_pairs": judge_pairs,
            "evidence": evidence_all,
            "retrieved_evidence": evidence_all,
            "ranked_evidence": evidence_all,
            "nli_results": nli_results,
            "verification_status": verification_status,
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "verifier",
                "completed",
                latency_ms=elapsed_ms(node_start),
                claim_count=len(claims),
                evidence_count=len(evidence_all),
                verification_status=verification_status,
            ),
        }
    except Exception as exc:
        from orchestration.schemas import VerifierResult as CanonicalVerifierResult, ExecutionStatus
        failed_res = CanonicalVerifierResult(
            query_id=payload.query_id if 'payload' in locals() else "q-failed",
            domain=state.get("domain", "general"),
            claim_reports=[],
            evidence=[],
            overall_confidence=0.0,
            status=ExecutionStatus.FAILED,
        )
        update = _failure_update(state, "verifier", exc, retryable=True, error_type=type(exc).__name__)
        update["verifier_result"] = _dump(failed_res)
        return update


async def _grounded_detector_node(state: HalluciGuardState) -> dict[str, Any]:
    """Run the trained detector after retrieval and before Judge.

    The first detector pass is necessarily evidence-free triage. This second
    pass closes the production integration gap: it supplies Verifier passages
    to the reference-grounded checkpoint, causing real model inference and
    calibrated sentence-level probabilities. Detector failure is fail-closed
    but does not discard the independently computed Verifier result.
    """
    from .detector_bridge import run_grounded_detection

    node_start = start_timer()
    llm_response = state.get("llm_response") or state.get("draft_response", "")
    evidence = list(state.get("retrieved_evidence") or state.get("evidence") or [])

    def _run_detect():
        return run_grounded_detection(
            state.get("user_query", ""),
            llm_response,
            evidence,
        )

    detector = _dump(await asyncio.to_thread(_run_detect))
    status = "completed" if detector.get("inference_executed") else "skipped"
    bus = add_bus_message(
        state,
        source_agent="detector",
        target_agent="judge",
        message_type="GROUNDED_DETECTOR_RESULT",
        payload={
            "hallucination_probability": detector.get("hallucination_probability"),
            "risk_level": detector.get("risk_level"),
            "model_loaded": detector.get("model_loaded", False),
            "inference_executed": detector.get("inference_executed", False),
            "evidence_count": len(evidence),
        },
    )
    return {
        "detector": detector,
        "detector_result": detector,
        "hallucination_probability": _valid_detector_score(detector.get("hallucination_probability")),
        "confidence": _valid_detector_score(detector.get("confidence_score")),
        "inter_agent_bus": bus,
        "updated_at": utc_now(),
        "trace": add_trace(
            state,
            "detector_grounded",
            status,
            latency_ms=elapsed_ms(node_start),
            model_loaded=detector.get("model_loaded", False),
            inference_executed=detector.get("inference_executed", False),
            evidence_count=len(evidence),
            risk_level=detector.get("risk_level", "HIGH"),
        ),
    }


def _verifier_route(state: HalluciGuardState) -> str:
    """
    Determine the next node after verification based on execution status.

    Args:
        state: The current pipeline state.

    Returns:
        The name of the next node: "human_escalation" if verification failed, or "judge" otherwise.
    """
    if state.get("route") == "error" or state.get("verification_status") == "agent_failed":
        return "human_escalation"
    return "judge"


async def _judge_node(state: HalluciGuardState) -> dict[str, Any]:
    from agents.judge_agent.judge_agent import JudgeAgent

    node_start = start_timer()
    try:
        verifier_output = state.get("verifier_result") or state.get("verifier", {})
        detector_output = state.get("detector_result") or state.get("detector", {})
        user_query = state.get("user_query", "")
        draft_resp = state.get("llm_response") or state.get("draft_response", "")
        domain = state.get("domain", "general")
        retry_count = state.get("retry_count", 0)
        max_retries = int(state.get("max_retries", 2))
        corr_attempts = int(state.get("correction_attempt_count", 0))
        reverification_res = state.get("reverification_result")
        # The post-correction reports describe the corrected candidate, not the
        # original draft. Judge retry instructions and final release must use
        # that same text. Missing candidate is an inconsistent stage result.
        if reverification_res is not None:
            correction = state.get("correction_result")
            draft_resp = correction.get("corrected_text") if isinstance(correction, dict) else None
        if not isinstance(draft_resp, str) or not draft_resp.strip():
            return _failure_update(
                state, "judge", RuntimeError("missing answer candidate"),
                retryable=True, error_type="MissingAnswerCandidate",
            )

        # BUG-016 FIX: Pass the actual retry_count to the Judge.
        # The Judge decides based on evidence; the Supervisor/orchestrator
        # manages retry limits. Do not mutate retry counters to force
        # graph reachability.

        def _run_judge():
            agent = JudgeAgent()
            return agent.evaluate(
                verifier_result=verifier_output,
                detector_result=detector_output,
                user_query=user_query,
                original_response=draft_resp,
                domain=domain,
                reverification_result=reverification_res,
                retry_count=retry_count,
                correction_attempt_count=corr_attempts,
            )

        judge_result = await asyncio.to_thread(_run_judge)
        dumped_judge = _dump(judge_result)

        decision_val = str(dumped_judge.get("decision", "ABSTAIN")).upper()
        severity_val = str(dumped_judge.get("severity", "LOW")).upper()
        corr_req = dumped_judge.get("correction_request")

        # Bounded retry tracking: strictly increment for VERIFY_AGAIN
        new_retry_count = retry_count + 1 if decision_val == "VERIFY_AGAIN" else retry_count

        if decision_val == "ACCEPT":
            if reverification_res is not None and (
                not isinstance(reverification_res, dict)
                or reverification_res.get("passed") is not True
                or type(reverification_res.get("remaining_contradictions")) is not int
                or reverification_res["remaining_contradictions"] != 0
                or str(reverification_res.get("status", "")).lower() not in {"completed", "success"}
            ):
                # Keep the reported Judge result for diagnosis, without treating
                # an inconsistent post-correction acceptance as a release.
                update = _failure_update(
                    state, "judge", RuntimeError("inconsistent reverification"),
                    retryable=True, error_type="InconsistentReverification",
                )
                update.update(judge=dumped_judge, judge_result=dumped_judge, judge_decision=decision_val)
                return update
            route = "memory"
            verification_status = "verified_and_accepted"
        elif decision_val == "CORRECT":
            active = state.get("active_agents")
            if active is not None and "corrector" not in active:
                route = "human_escalation"
            else:
                route = "corrector" if corr_attempts < state.get("max_retries", 2) else "reject"
            verification_status = "correction_requested"
        elif decision_val == "VERIFY_AGAIN":
            # Decide from the POST-increment count so the node's recorded
            # route/status matches the _judge_route edge (which runs on the merged,
            # already-incremented state); previously the node used the pre-increment
            # value and could advertise 'verifier' while the edge escalated (#34).
            route = "verifier" if new_retry_count < state.get("max_retries", 2) else "human_escalation"
            verification_status = "reverification_requested"
        elif decision_val == "REJECT":
            route = "reject"
            verification_status = "rejected_by_judge"
        else:
            route = "human_escalation"
            verification_status = "judge_abstain"

        bus = add_bus_message(
            state,
            source_agent="judge",
            target_agent="supervisor",
            message_type="JUDGE_DECISION",
            payload={
                "decision": decision_val,
                "severity": severity_val,
                "reason": dumped_judge.get("reason"),
                "has_correction_request": corr_req is not None,
            },
        )

        return {
            "judge": dumped_judge,
            "judge_result": dumped_judge,
            "judge_decision": decision_val,
            "severity": severity_val,
            "correction_request": corr_req,
            "route": route,
            "terminal_status": "accepted" if decision_val == "ACCEPT" else state.get("terminal_status"),
            **({"final_response": draft_resp} if decision_val == "ACCEPT" else {}),
            "retry_count": new_retry_count,
            "verification_status": verification_status,
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "judge",
                "completed",
                latency_ms=elapsed_ms(node_start),
                decision=decision_val,
                severity=severity_val,
            ),
        }
    except Exception as exc:
        return _failure_update(state, "judge", exc)


async def _corrector_node(state: HalluciGuardState) -> dict[str, Any]:
    from agents.corrector_agent.corrector import CorrectorAgent
    from orchestration.schemas import CorrectionRequest, ValidationStatus, ExecutionStatus

    node_start = start_timer()
    try:
        corr_req_data = state.get("correction_request")
        if not corr_req_data and isinstance(state.get("judge_result"), dict):
            corr_req_data = state.get("judge_result", {}).get("correction_request")

        # Coerce to canonical CorrectionRequest
        if isinstance(corr_req_data, CorrectionRequest):
            corr_req = corr_req_data
        elif isinstance(corr_req_data, dict) and corr_req_data:
            try:
                corr_req = CorrectionRequest.model_validate(corr_req_data)
            except Exception:
                corr_req = None
        else:
            corr_req = None

        if corr_req is None:
            original_resp = state.get("llm_response") or state.get("draft_response", "")
            user_q = state.get("user_query", "")
            v_res = state.get("verifier_result") or {}
            claims_to_correct = []
            claims_to_preserve = []
            trusted_ev = []
            contra_ev = []
            if isinstance(v_res, dict):
                for cr in v_res.get("claim_reports", []):
                    verdict_str = str(cr.get("verdict", "")).lower()
                    if "contradict" in verdict_str:
                        claims_to_correct.append(cr)
                        contra_ev.extend(cr.get("evidence", []))
                    elif "verif" in verdict_str and "unverif" not in verdict_str:
                        claims_to_preserve.append(cr)
                        trusted_ev.extend(cr.get("evidence", []))

            corr_req = CorrectionRequest(
                execution_id=state.get("execution_id") or state.get("request_id") or str(uuid.uuid4()),
                user_query=user_q,
                original_response=original_resp,
                claims_to_correct=claims_to_correct,
                claims_to_preserve=claims_to_preserve,
                trusted_evidence=trusted_ev,
                contradictory_evidence=contra_ev,
                correction_instructions="Repair contradicted claim(s) using evidence.",
            )

        provider = os.environ.get("HG_CORRECTOR_PROVIDER", "openrouter").strip().lower()
        if provider == "local":
            # Local specialized Corrector (on-disk Qwen LoRA); no remote calls.
            corr_res = await asyncio.to_thread(CorrectorAgent().correct, corr_req)
        else:
            # Any hosted value (openrouter/groq/gemini/hosted) routes through the
            # multi-provider failover router (Groq -> Gemini -> OpenRouter). Its
            # output remains untrusted until the dedicated Re-Verifier and Judge pass.
            from services.character_regenerator import CharacterRegenerator

            corr_res = await CharacterRegenerator().regenerate(corr_req)
        dumped_corr = _dump(corr_res)

        attempt_count = int(state.get("correction_attempt_count", 0)) + 1
        val_status = str(dumped_corr.get("validation_status", ValidationStatus.UNVALIDATED.value)).lower()
        exec_status = str(dumped_corr.get("status", ExecutionStatus.COMPLETED.value)).lower()

        corrected_text = dumped_corr.get("corrected_text", "")
        original_text = dumped_corr.get("original_text", state.get("llm_response", ""))

        # The Corrector fails closed: when regeneration produced no usable corrected
        # text (status FAILED / empty), do NOT feed the unchanged contradicted answer
        # back into the Re-Verifier on a loop it cannot win. Apply the configured
        # corrector fail policy instead: escalate to a human (default) or reject.
        correction_failed = exec_status in ("failed", "fallback") or not corrected_text
        if correction_failed:
            fail_mode = os.environ.get("HG_CORRECTOR_FAIL_MODE", "escalate").strip().lower()
            fail_route = "reject" if fail_mode == "reject" else "human_escalation"
            candidate_text = original_text
            # Surface the corrector's diagnostic failure category (and which
            # provider was last attempted) so operators can tell whether the
            # root cause was LLM provider reliability or claim/span matching.
            failure_category = dumped_corr.get("failure_category") or "OTHER"
            provider_used = dumped_corr.get("provider_used")
            bus = add_bus_message(
                state,
                source_agent="corrector",
                target_agent="supervisor",
                message_type="CORRECTION_FAILED",
                payload={
                    "validation_status": val_status,
                    "attempt_count": attempt_count,
                    "fail_mode": fail_mode,
                    "route": fail_route,
                    "failure_category": failure_category,
                    "provider_used": provider_used,
                },
            )
            return {
                "corrector": dumped_corr,
                "correction_result": dumped_corr,
                "correction_attempt_count": attempt_count,
                "final_response": candidate_text,
                "route": fail_route,
                "verification_status": "correction_failed",
                "inter_agent_bus": bus,
                "updated_at": utc_now(),
                "trace": add_trace(
                    state,
                    "corrector",
                    "failed",
                    latency_ms=elapsed_ms(node_start),
                    validation_status=val_status,
                    attempt_count=attempt_count,
                    fail_mode=fail_mode,
                    failure_category=failure_category,
                ),
            }

        candidate_text = corrected_text

        bus = add_bus_message(
            state,
            source_agent="corrector",
            target_agent="supervisor",
            message_type="CORRECTION_COMPLETED",
            payload={
                "validation_status": val_status,
                "attempt_count": attempt_count,
                "changed_claims_count": len(dumped_corr.get("changed_claims", [])),
                "is_reconstructed": bool(corrected_text and corrected_text != original_text),
            },
        )

        return {
            "corrector": dumped_corr,
            "correction_result": dumped_corr,
            "correction_attempt_count": attempt_count,
            "final_response": candidate_text,
            "route": "reverifier",
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "corrector",
                "completed" if exec_status in ("completed", "success") else "failed",
                latency_ms=elapsed_ms(node_start),
                validation_status=val_status,
                attempt_count=attempt_count,
            ),
        }
    except Exception as exc:
        return _failure_update(state, "corrector", exc)


async def _reverifier_node(state: HalluciGuardState) -> dict[str, Any]:
    from orchestration.schemas import (
        ReverificationResult,
        VerifierResult as CanonicalVerifierResult,
        ExecutionStatus,
    )
    VerificationPipeline, SuspiciousClaim, VerifierInputV2 = _get_verifier_imports()
    node_start = start_timer()
    try:
        corr_res = state.get("correction_result") or {}
        candidate_text = (
            corr_res.get("corrected_text")
            or state.get("final_response")
            or state.get("llm_response", "")
        )

        domain = state.get("domain", "general")
        query_id = (
            state.get("request_id")
            or state.get("execution_id")
            or str(uuid.uuid4())
        )

        # BUG-004/013 FIX: Use consistent claim decomposition with fallback.
        # If decomposition fails, use deterministic sentence-level splitting
        # instead of creating one giant claim.
        claim_texts: list[str] = []
        try:
            from agents.verifier_agent.claims.claim_decomposer import ClaimDecomposer
            claim_texts = ClaimDecomposer().decompose(candidate_text)
        except Exception:
            claim_texts = []

        # BUG-004 FIX: Deterministic fallback to sentence-level splitting.
        # Never create a single giant claim from the entire response.
        if not claim_texts:
            import re
            # Split on sentence boundaries
            claim_texts = [s.strip() for s in re.split(r'(?<=[.!?])\s+', candidate_text) if s.strip()]

        # If still empty or single giant claim, prefer HUMAN_REVIEW
        if not claim_texts:
            return {
                "reverification_result": {
                    "passed": False,
                    "remaining_contradictions": 0,
                    "status": "failed",
                    "failure_category": "CLAIM_DECOMPOSITION_FAILED",
                },
                "reverification_attempt_count": int(state.get("reverification_attempt_count", 0)) + 1,
                "route": "human_escalation",
                "inter_agent_bus": [],
                "updated_at": utc_now(),
                "trace": add_trace(state, "reverifier", "failed", reason="claim_decomposition_failed"),
            }

        suspicious_claims = [
            SuspiciousClaim(claim_id=f"rev-{idx+1}", text=txt)
            for idx, txt in enumerate(claim_texts)
        ]

        payload = VerifierInputV2(
            query_id=f"rev-{query_id}",
            domain=domain,
            suspicious_claims=suspicious_claims,
        )

        try:
            verifier_timeout = float(os.environ.get("VERIFIER_TIMEOUT_SECONDS", "120.0"))
            raw_verifier_res = await asyncio.wait_for(
                VerificationPipeline().verify(payload),
                timeout=verifier_timeout,
            )
            raw_verifier = _dump(raw_verifier_res)
            canonical_v_res = _build_canonical_verifier_result(
                raw_verifier, payload.query_id, payload.domain
            )
        except asyncio.TimeoutError as timeout_exc:
            canonical_v_res = CanonicalVerifierResult(
                query_id=payload.query_id,
                domain=payload.domain,
                claim_reports=[],
                evidence=[],
                overall_confidence=0.0,
                status=ExecutionStatus.FAILED,
            )
        except Exception as exc:
            canonical_v_res = CanonicalVerifierResult(
                query_id=payload.query_id,
                domain=payload.domain,
                claim_reports=[],
                evidence=[],
                overall_confidence=0.0,
                status=ExecutionStatus.FAILED,
            )

        remaining_contradictions = sum(
            1 for r in canonical_v_res.claim_reports
            if str(getattr(r, "verdict", "")).lower() in ("contradicted", "verdictlabel.contradicted")
        )
        expected_claims = {c.claim_id: c.text for c in suspicious_claims}
        actual_claims = {r.claim_id: r.claim_text for r in canonical_v_res.claim_reports}
        complete_coverage = (
            len(canonical_v_res.claim_reports) == len(expected_claims)
            and actual_claims == expected_claims
        )
        positively_verified = bool(canonical_v_res.claim_reports) and all(
            str(getattr(r, "verdict", "")).lower()
            in ("verified", "supported", "verdictlabel.verified")
            for r in canonical_v_res.claim_reports
        )
        evidence_grounded = all(
            _has_supporting_evidence(_dump(r)) for r in canonical_v_res.claim_reports
        )
        # The ReVerifier is the final safety gate for generated corrections.
        # Absence of a contradiction is not proof: an UNVERIFIED or CONFLICTED
        # regeneration must not be released as accepted. Require every corrected
        # atomic claim to be positively grounded by a completed verifier run.
        passed = (
            canonical_v_res.status == ExecutionStatus.COMPLETED
            and remaining_contradictions == 0
            and positively_verified
            and complete_coverage
            and evidence_grounded
        )

        # PHASE-4 INVARIANT (generic, no per-domain rule): a correction may be
        # factually true yet answer a DIFFERENT question than the user asked. It
        # then carries no contradiction and would pass the gate on evidence for
        # an unrelated fact. Before a *corrected* candidate can pass, require it
        # to still cover the salient topic of the ORIGINAL query. This can only
        # ever downgrade a pass to human review — it never manufactures an
        # ACCEPT — so it is safe against false positives on the accept side.
        off_topic_correction = False
        if passed and corr_res.get("corrected_text"):
            original_query = state.get("user_query", "") or state.get("query", "")
            if original_query and not _answer_addresses_query(original_query, candidate_text):
                passed = False
                off_topic_correction = True

        # §25: surface a machine-readable failure class whenever the gate fails.
        # A remaining contradiction (original unresolved OR newly introduced by the
        # correction) is distinct from a run that could not re-ground the candidate
        # at all (DEGRADED/FAILED verifier status, e.g. retrieval returned nothing).
        failure_category: str | None = None
        if not passed:
            if off_topic_correction:
                failure_category = "CORRECTION_OFF_TOPIC"
            elif remaining_contradictions > 0:
                failure_category = "REMAINING_CONTRADICTION"
            elif canonical_v_res.status == ExecutionStatus.FAILED:
                failure_category = "VERIFIER_FAILURE"
            elif not complete_coverage:
                failure_category = "INCOMPLETE_VERIFICATION"
            else:
                failure_category = "DEGRADED_REVERIFICATION"

        rev_result = ReverificationResult(
            passed=passed,
            verifier_result=canonical_v_res,
            remaining_contradictions=remaining_contradictions,
            status=ExecutionStatus.COMPLETED if canonical_v_res.status == ExecutionStatus.COMPLETED else ExecutionStatus.FAILED,
            failure_category=failure_category,
        )
        dumped_rev = _dump(rev_result)
        rev_attempts = int(state.get("reverification_attempt_count", 0)) + 1

        bus = add_bus_message(
            state,
            source_agent="reverifier",
            target_agent="supervisor",
            message_type="REVERIFICATION_RESULT",
            payload={
                "passed": passed,
                "remaining_contradictions": remaining_contradictions,
                "reverification_attempt": rev_attempts,
            },
        )

        return {
            "reverification_result": dumped_rev,
            "reverification_attempt_count": rev_attempts,
            # A completed re-verification ALWAYS returns to the Judge, which is the
            # sole arbiter of the post-correction outcome (accept / re-correct /
            # reject) via _evaluate_reverification. Only a crashed or failed verifier
            # run escalates (handled by _reverifier_route reading the FAILED status).
            "route": "judge",
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "reverifier",
                "completed" if rev_result.status == ExecutionStatus.COMPLETED else "failed",
                latency_ms=elapsed_ms(node_start),
                passed=passed,
                remaining_contradictions=remaining_contradictions,
                attempt_count=rev_attempts,
            ),
        }
    except Exception as exc:
        return _failure_update(state, "reverifier", exc, retryable=True, error_type=type(exc).__name__)


def _corrector_route(state: HalluciGuardState) -> str:
    """Route the corrector's outcome.

    A crash (route == "error") or a missing result always escalates. When the
    Corrector explicitly failed closed, the node has already chosen the configured
    fail route ("reject" or "human_escalation"); honour it rather than sending the
    unchanged answer to the Re-Verifier. Otherwise a usable candidate proceeds to
    re-verification.
    """
    route = state.get("route")
    if route == "error" or not state.get("correction_result"):
        return "human_escalation"
    if route in ("reject", "human_escalation"):
        return route
    return "reverifier"


def _reverifier_route(state: HalluciGuardState) -> str:
    """Only return to the Judge after a completed reverification run."""
    if state.get("route") == "error":
        return "human_escalation"
    result = state.get("reverification_result") or {}
    if str(result.get("status", "")).lower() not in {"completed", "success"}:
        return "human_escalation"
    return "judge"


def _judge_route(state: HalluciGuardState) -> str:
    """
    Determine the next node after judge arbitration based on the judge's decision.

    Args:
        state: The current pipeline state containing the judge decision.

    Returns:
        The name of the next node based on the judge decision:
        - ACCEPT: "memory"
        - CORRECT: "corrector" (if retries remain and corrector is active) or "reject"/"memory"
        - VERIFY_AGAIN: "verifier" (if retries remain) or "human_escalation"
        - REJECT: "reject"
        - ABSTAIN: "human_escalation"
        - error: "human_escalation"
    """
    if state.get("route") == "error":
        return "human_escalation"
    decision = str(state.get("judge_decision", "")).upper()
    if decision == "ACCEPT":
        return "memory"
    elif decision == "CORRECT":
        active = state.get("active_agents")
        if active is not None and "corrector" not in active:
            return "human_escalation"
        # Hard upper bound on correction retries
        corr_attempts = int(state.get("correction_attempt_count", 0))
        max_retries = int(state.get("max_retries", 2))
        if corr_attempts >= max_retries:
            return "reject"
        return "corrector"
    elif decision == "VERIFY_AGAIN":
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))
        if retry_count >= max_retries:
            return "human_escalation"
        return "verifier"
    elif decision == "REJECT":
        return "reject"
    elif decision == "ABSTAIN":
        return "human_escalation"
    return "human_escalation"


def _build_agent_outcomes(
    state: HalluciGuardState,
    *,
    memory_result: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a non-empty, truthful outcome for every production agent."""
    latest_trace = {
        str(event.get("node")): event
        for event in state.get("trace", [])
        if isinstance(event, dict) and event.get("node")
    }

    def outcome(node: str, result: Any, *, reason: str | None = None) -> dict[str, Any]:
        event = latest_trace.get(node)
        if event:
            return {
                "status": str(event.get("status", "completed")),
                "executed": True,
                "reason": reason,
                "result": result if result not in (None, {}, []) else {"status": event.get("status", "completed")},
            }
        return {
            "status": "not_required",
            "executed": False,
            "reason": reason or "conditional stage was not required for this route",
            "result": {"status": "not_required"},
        }

    corrector = state.get("correction_result") or state.get("corrector") or {}
    reverifier = state.get("reverification_result") or {}
    memory_payload = memory_result or state.get("memory_result") or state.get("memory") or {}
    return {
        "base_llm": outcome("base_llm", state.get("base_llm") or {}),
        "detector": outcome("detector", state.get("detector_result") or state.get("detector") or {}),
        "claim_analyzer": outcome("claim_analyzer", state.get("claim_analysis") or {}),
        "verifier": outcome("verifier", state.get("verifier_result") or state.get("verifier") or {}),
        "judge": outcome("judge", state.get("judge_result") or state.get("judge") or {}),
        "corrector": outcome(
            "corrector",
            corrector,
            reason=None if corrector else "Judge found no contradicted claim requiring repair",
        ),
        "reverifier": outcome(
            "reverifier",
            reverifier,
            reason=(
                None
                if reverifier
                else "No corrected answer was produced, so post-correction verification was unnecessary"
            ),
        ),
        "memory": {
            "status": str(memory_payload.get("status", "completed")),
            "executed": True,
            "reason": memory_payload.get("reason") or memory_payload.get("skipped_reason"),
            "result": memory_payload,
        },
    }


def _has_supporting_evidence(report: dict[str, Any]) -> bool:
    """Require an actual supporting passage, not merely an optimistic verdict."""
    return any(
        isinstance(e, dict)
        and isinstance(e.get("snippet"), str) and bool(e["snippet"].strip())
        and str(e.get("entailment_label", "")).lower().rsplit(".", 1)[-1]
            in {"entailment", "supported", "support"}
        for e in report.get("evidence", []) or []
    )


async def _memory_node(state: HalluciGuardState) -> dict[str, Any]:
    from agents.memory_agent.memory.memory_agent import MemoryAgent
    from agents.memory_agent.schemas.models import StoreFactRequest
    from orchestration.schemas import MemoryResult, MemoryStatus

    node_start = start_timer()

    # Memory is a side effect, not an authority to release or persist a held answer.
    release = release_view(state)
    rev_res = state.get("reverification_result")

    verified_reports: list[dict[str, Any]] = []

    # Memory must not store anything if the release contract is unconfirmed.
    if release["final_response"] is not None:
        if rev_res and isinstance(rev_res, dict):
            if rev_res.get("passed") is True:
                v_res = rev_res.get("verifier_result", {})
                for cr in v_res.get("claim_reports", []):
                    verdict_str = str(cr.get("verdict", "")).lower()
                    if verdict_str in {"verified", "verdictlabel.verified"}:
                        verified_reports.append(cr)
        elif not rev_res:
            v_res = state.get("verifier_result")
            if v_res and isinstance(v_res, dict):
                for cr in v_res.get("claim_reports", []):
                    verdict_str = str(cr.get("verdict", "")).lower()
                    if verdict_str in {"verified", "verdictlabel.verified"}:
                        verified_reports.append(cr)
            if not verified_reports:
                claim_evidence = state.get("verifier", {}).get("claim_evidence", [])
                verified_reports = [
                    r
                    for r in claim_evidence
                    if str(r.get("verdict", "")).lower()
                    in {"verified", "verdictlabel.verified"}
                ]

    # Legacy outputs may omit top-level status; reject explicit unhealthy status
    # and independently require evidence. Missing provenance is never invented.
    selected_verifier = (
        rev_res.get("verifier_result", {}) if isinstance(rev_res, dict)
        else state.get("verifier_result") or state.get("verifier") or {}
    )
    verifier_status = str(selected_verifier.get("status", "completed")).lower().rsplit(".", 1)[-1]
    unhealthy_stages = any(
        str(s.get("status", "")).lower() in {"failed", "degraded"}
        for s in selected_verifier.get("pipeline_stages", []) or [] if isinstance(s, dict)
    )
    verified_reports = [
        r for r in verified_reports
        if verifier_status in {"completed", "success"} and not unhealthy_stages
        and _has_supporting_evidence(r)
    ]

    if not verified_reports:
        memory = {
            "stored": [],
            "count": 0,
            "knowledge_graph": False,
            "vector_memory": False,
            "skipped_reason": "no_verified_claims_to_persist",
        }
        mem_result = MemoryResult(
            status=MemoryStatus.SKIPPED,
            stored_count=0,
            fact_ids=[],
            reason="no_verified_claims_to_persist",
        )
        bus = add_bus_message(
            state,
            source_agent="memory",
            target_agent="supervisor",
            message_type="MEMORY_WRITE_RESULT",
            payload={"stored_count": 0, "status": "skipped", "reason": "no_verified_claims"},
        )
        return {
            "memory": memory,
            "memory_result": _dump(mem_result),
            "agent_outcomes": _build_agent_outcomes(
                state, memory_result=_dump(mem_result)
            ),
            "final_response": state.get("final_response"),
            **({"terminal_status": release["terminal_status"],
                "verification_status": release["verification_status"]}
               if release["release_blocked_reason"] else {}),
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "memory",
                "skipped",
                latency_ms=elapsed_ms(node_start),
                reason=memory["skipped_reason"],
            ),
        }
    try:
        memory_agent = MemoryAgent()
        await memory_agent.initialize()
        stored = []
        try:
            # Build every StoreFactRequest, then persist as a batch. store_facts_batch
            # isolates per-claim failures (one bad claim is recorded in errors and the
            # rest still persist) so a single store error can never lose the whole
            # audit for a Judge-accepted answer.
            reqs = [
                StoreFactRequest(
                    claim_text=str(report.get("claim_text", "")),
                    domain=state.get("domain", "general"),
                    verdict="verified",
                    evidence=[
                        {
                            "source_id": e.get("source_id") or e.get("source", ""),
                            "title": e.get("title", ""),
                            "url": e.get("url"),
                            "snippet": e.get("snippet", ""),
                        }
                        for e in report.get("evidence", [])
                    ],
                    source_ids=[
                        str(e.get("source_id") or e.get("source", ""))
                        for e in report.get("evidence", [])
                        if e.get("source_id") or e.get("source")
                    ],
                    confidence=float(
                        report.get("confidence_score", report.get("trust_score", 0.0))
                    ),
                    metadata={
                        "execution_id": state.get("execution_id", ""),
                        "request_id": state.get("request_id", ""),
                    },
                )
                for report in verified_reports
            ]
            batch = await memory_agent.store_facts_batch(reqs)
            batch_results = getattr(batch, "results", [])
            stored = [_dump(r) for r in batch_results]
        finally:
            await memory_agent.close()

        memory = {
            "stored": stored,
            "count": len(stored),
            "knowledge_graph": True,
            "vector_memory": True,
        }
        # BUG-011 FIX: Use batch result counts correctly
        stored_count = getattr(batch, "stored", len(stored))
        duplicate_count = getattr(batch, "duplicates", 0)
        failed_count = getattr(batch, "failed", 0)
        if stored_count > 0:
            memory_status = MemoryStatus.STORED
        elif duplicate_count > 0 and failed_count == 0:
            memory_status = MemoryStatus.DUPLICATE
        else:
            memory_status = MemoryStatus.FAILED
        mem_result = MemoryResult(
            status=memory_status,
            stored_count=stored_count,
            duplicate_count=duplicate_count,
            failed_count=failed_count,
            fact_ids=[
                (
                    f.get("fact_id", f"fact-{i}")
                    if isinstance(f, dict)
                    else getattr(f, "fact_id", f"fact-{i}")
                )
                for i, f in enumerate(stored, start=1)
            ],
        )
        bus = add_bus_message(
            state,
            source_agent="memory",
            target_agent="supervisor",
            message_type="MEMORY_WRITE_RESULT",
            payload={
                "stored_count": stored_count,
                "duplicate_count": duplicate_count,
                "failed_count": failed_count,
                "status": memory_status.value,
            },
        )
        return {
            "memory": memory,
            "memory_result": _dump(mem_result),
            "agent_outcomes": _build_agent_outcomes(
                state, memory_result=_dump(mem_result)
            ),
            "final_response": state.get("final_response"),
            "inter_agent_bus": bus,
            "updated_at": utc_now(),
            "trace": add_trace(
                state,
                "memory",
                "completed",
                latency_ms=elapsed_ms(node_start),
                stored_count=stored_count,
                duplicate_count=duplicate_count,
                failed_count=failed_count,
            ),
        }
    except Exception as exc:
        # BUG-012 FIX: Memory is a side-effect/audit layer.
        # Memory failure must NOT invalidate an already accepted answer.
        # The answer remains accepted; memory failure is recorded for observability.
        answer_already_accepted = release_view(state)["final_response"] is not None
        update = _failure_update(state, "memory", exc, retryable=True, error_type=type(exc).__name__)
        update["final_response"] = state.get("final_response")
        # Preserve the accepted answer status; record memory failure separately
        if answer_already_accepted:
            update["answer_status"] = "ACCEPTED"
            update["memory_status"] = "FAILED"
            update["route"] = "memory"  # Stay at memory node, not escalate
            update["terminal_status"] = "accepted"  # Answer remains accepted
            update["verification_status"] = "verified_and_accepted"
        update["agent_outcomes"] = _build_agent_outcomes(
            state,
            memory_result={
                "status": "failed",
                "reason": f"memory execution failed: {type(exc).__name__}",
            },
        )
        return update


def _accept_node(state: HalluciGuardState) -> dict[str, Any]:
    """
    Terminal node that accepts the response without further verification or correction.

    Args:
        state: The current pipeline state.

    Returns:
        A state update dictionary marking the response as accepted.
    """
    return {
        "final_response": state.get("llm_response", ""),
        "terminal_status": "accepted",
        "verification_status": "accepted",
        "updated_at": utc_now(),
        "trace": add_trace(
            state, "accept", "completed", reason="accepted by detector/supervisor"
        ),
    }


def _reject_node(state: HalluciGuardState) -> dict[str, Any]:
    """
    Terminal node that rejects the response due to unresolvable contradictions or failures.

    Args:
        state: The current pipeline state.

    Returns:
        A state update dictionary marking the response as rejected with a fallback message.
    """
    msg = "The draft response could not be safely verified and has been rejected."
    return {
        "final_response": msg,
        "terminal_status": "rejected",
        "verification_status": "rejected",
        "updated_at": utc_now(),
        "trace": add_trace(
            state, "reject", "completed", decision="REJECT"
        ),
    }


def _human_escalation_node(state: HalluciGuardState) -> dict[str, Any]:
    """
    Terminal node that escalates the response to human review due to errors or judge abstention.

    Args:
        state: The current pipeline state.

    Returns:
        A state update dictionary marking the response for human review with a fallback message.
    """
    msg = "This response requires human review before it can be delivered."
    return {
        "final_response": msg,
        "terminal_status": "human_review",
        "verification_status": "human_review_required",
        "updated_at": utc_now(),
        "trace": add_trace(
            state,
            "human_escalation",
            "completed",
            errors=state.get("errors", []),
        ),
    }


def build_verification_graph(
    node_overrides: dict[str, Callable[..., Any]] | None = None,
):
    """Build and compile the LangGraph verification pipeline with all nodes and edges."""
    nodes = {
        "generate": _generate_node,
        "detector": _detector_node,
        "accept": _accept_node,
        "claim_analyzer": _claim_analyzer_node,
        "verifier": _verifier_node,
        "grounded_detector": _grounded_detector_node,
        "judge": _judge_node,
        "corrector": _corrector_node,
        "reverifier": _reverifier_node,
        "reject": _reject_node,
        "human_escalation": _human_escalation_node,
        "memory": _memory_node,
    }
    if node_overrides:
        nodes.update(node_overrides)

    graph = StateGraph(HalluciGuardState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "generate")
    graph.add_conditional_edges(
        "generate",
        _generate_route,
        {"detector": "detector", "human_escalation": "human_escalation"},
    )
    graph.add_conditional_edges(
        "detector",
        _detector_route,
        {"verifier": "claim_analyzer", "accept": "accept", "human_escalation": "human_escalation"},
    )
    # The Claim Analyzer sits between the Detector and the Verifier: it filters
    # the draft down to factual claims, then hands off for retrieval + NLI.
    graph.add_edge("claim_analyzer", "verifier")
    graph.add_conditional_edges(
        "verifier",
        _verifier_route,
        {"judge": "grounded_detector", "human_escalation": "human_escalation"},
    )
    graph.add_edge("grounded_detector", "judge")
    graph.add_conditional_edges(
        "judge",
        _judge_route,
        {
            "memory": "memory",
            "corrector": "corrector",
            "verifier": "verifier",
            "reject": "reject",
            "human_escalation": "human_escalation",
        },
    )
    graph.add_conditional_edges(
        "corrector",
        _corrector_route,
        {
            "reverifier": "reverifier",
            "reject": "reject",
            "human_escalation": "human_escalation",
        },
    )
    graph.add_conditional_edges(
        "reverifier",
        _reverifier_route,
        {"judge": "judge", "human_escalation": "human_escalation"},
    )
    # Every terminal outcome crosses the Memory boundary for an auditable trace;
    # Memory itself only persists Judge-accepted, verified claims.
    graph.add_edge("accept", "memory")
    graph.add_edge("reject", "memory")
    graph.add_edge("human_escalation", "memory")
    graph.add_edge("memory", END)

    return graph.compile()


_GRAPH = None


def get_verification_graph():
    """Get the singleton verification graph instance, building it if necessary."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_verification_graph()
    return _GRAPH


async def run_verification(
    user_query: str,
    llm_response: str = "",
    domain: str = "general",
    request_id: str | None = None,
    generation_mode: str = "normal",
    conversation_history: list[dict[str, str]] | None = None,
) -> HalluciGuardState:
    """Run the complete verification pipeline and return the final state."""
    execution_id = str(uuid.uuid4())
    now = utc_now()
    active_agents = [
        "base_llm",
        "detector",
        "claim_analyzer",
        "verifier",
        "judge",
        "corrector",
        "reverifier",
        "memory",
    ]
    disabled_agents: list[str] = []

    return await get_verification_graph().ainvoke(
        {
            "execution_id": execution_id,
            "request_id": request_id or execution_id,
            "user_query": user_query,
            "llm_response": llm_response,
            "draft_response": llm_response,
            "generation_mode": generation_mode,
            "conversation_history": conversation_history or [],
            "domain": domain,
            "active_agents": active_agents,
            "disabled_agents": disabled_agents,
            "retry_count": 0,
            "max_retries": 2,
            "correction_attempt_count": 0,
            "reverification_attempt_count": 0,
            "created_at": now,
            "updated_at": now,
            "inter_agent_bus": [],
            "trace": [],
            "errors": [],
            "audit": {
                "graph": "halluciguard_production_supervisor",
                "base_llm": "openrouter_qwen",
                "active_agents": active_agents,
                "disabled_agents": disabled_agents,
            },
        }
    )
