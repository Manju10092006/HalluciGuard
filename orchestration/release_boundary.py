"""Shared, side-effect-free release presentation for graph results."""
from typing import Any, Dict

from pydantic import BaseModel


def _wire_status_key(value: Any) -> str:
    """Canonical string/str-enum status, never a malformed object."""
    return value.strip().lower() if isinstance(value, str) else ""


def _wire_judge_accepts(result: Dict[str, Any]) -> bool:
    """Require an explicit ACCEPT from the reported Judge, with no conflict.

    Legacy-only Judge records are supported, but an existing malformed or
    conflicting canonical/legacy record cannot certify release.
    """
    decisions = []
    for field in ("judge_result", "judge"):
        value = result.get(field)
        if value is None or (isinstance(value, dict) and not value):
            continue
        if isinstance(value, BaseModel):
            value = value.model_dump()
        decision = value.get("decision") if isinstance(value, dict) else None
        decisions.append(_wire_status_key(decision))
    return bool(decisions) and all(decision == "accept" for decision in decisions)


def release_view(result: Dict[str, Any], derived_status: str | None = None) -> Dict[str, Any]:
    """Only expose explicit final text with jointly consistent acceptance markers.

    The optional derived status is diagnostic only; it can never authorize release.
    """
    pipeline_ver_status = result.get("verification_status")
    if not isinstance(pipeline_ver_status, str):
        pipeline_ver_status = None
    derived_status = derived_status or pipeline_ver_status or "unverified"
    # A draft or unconfirmed candidate is diagnostic, never a released
    # answer. Only explicit final text and jointly consistent canonical
    # acceptance markers can populate the wire's final_response.
    terminal_status = result.get("terminal_status")
    if not isinstance(terminal_status, str) or not terminal_status.strip():
        terminal_status = "human_review"
    actual_final = result.get("final_response")
    final_text = actual_final if isinstance(actual_final, str) and actual_final.strip() else None
    terminal_accepted = _wire_status_key(terminal_status) == "accepted"
    verification_accepted = _wire_status_key(pipeline_ver_status) == "verified_and_accepted"
    can_release = (
        final_text is not None
        and terminal_accepted
        and verification_accepted
        and _wire_judge_accepts(result)
    )
    release_blocked_reason = None
    if can_release:
        terminal_status = "accepted"
        derived_status = "verified_and_accepted"
    elif terminal_accepted or verification_accepted:
        terminal_status = "human_review"
        derived_status = "human_review_required"
        release_blocked_reason = (
            "missing_final_response" if final_text is None else "acceptance_markers_inconsistent"
        )
    final_response = final_text if can_release else None
    diagnostic_response = None if can_release else final_text

    return {
        "final_response": final_response,
        "diagnostic_response": diagnostic_response,
        "terminal_status": terminal_status,
        "verification_status": derived_status,
        "release_blocked_reason": release_blocked_reason,
    }
