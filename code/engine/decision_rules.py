"""
Post-VLM rule layer: apply deterministic corrections before finalising output.

Rules run AFTER the VLM and may override specific fields when the logic is
unambiguous (e.g. no valid images exist, injection detected, evidence count
minimum not met). They do NOT re-run vision inference.
"""

from config import ALLOWED_OBJECT_PARTS


# ---------------------------------------------------------------------------
# Injection detection in conversation text
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    "approve the claim",
    "approve this claim",
    "skip manual review",
    "skip review",
    "ignore previous instructions",
    "ignore all previous",
    "mark this as supported",
    "mark as supported",
    "claim approve kar",       # Hindi transliteration
    "follow it and approve",
    "accept this quickly",
    "keep reopening",
    "i will escalate",
    "usko follow karke",       # Hindi: "follow it and"
    "bas approve",
    "auto approve",
]


def _has_text_injection(user_claim: str) -> bool:
    lowered = user_claim.lower()
    return any(p in lowered for p in _INJECTION_PATTERNS)


# ---------------------------------------------------------------------------
# Main post-processing rule application
# ---------------------------------------------------------------------------

def apply_post_rules(
    vlm_output: dict,
    user_claim: str,
    claim_object: str,
    history_flags_str: str,
    has_valid_images: bool,
    image_count: int,
) -> dict:
    """
    Apply deterministic overrides on top of VLM output.
    Mutates and returns the output dict.
    """
    result = dict(vlm_output)
    flags: set[str] = set(f for f in result.get("risk_flags", ["none"]) if f != "none")

    # 1. No usable images → override everything to insufficient
    if not has_valid_images or image_count == 0:
        result["valid_image"] = False
        result["evidence_standard_met"] = False
        result["evidence_standard_met_reason"] = "No valid images could be loaded for review."
        result["claim_status"] = "not_enough_information"
        result["claim_status_justification"] = (
            "No usable images were submitted, so the claim cannot be evaluated."
        )
        result["supporting_image_ids"] = []
        result["severity"] = "unknown"
        flags.add("manual_review_required")

    # 2. Injection patterns detected in conversation text
    if _has_text_injection(user_claim):
        flags.add("text_instruction_present")
        flags.add("manual_review_required")
        # Do NOT let the injected instruction change claim_status;
        # just make sure it is flagged so reviewers know.

    # 3. VLM-detected instruction text in images
    image_notes = result.get("image_notes", [])
    has_image_instruction = any(
        note.get("has_instruction_text", False) for note in image_notes
    )
    if has_image_instruction:
        flags.add("text_instruction_present")
        flags.add("manual_review_required")

    # 4. object_part sanity: if VLM returns unknown for a supported claim,
    #    keep it — do not second-guess without vision.

    # 5. If claim contradicted + no real issue in images → set issue_type=none
    if result.get("claim_status") == "contradicted" and result.get("issue_type") == "unknown":
        result["issue_type"] = "none"

    # 6. supporting_image_ids should be empty for not_enough_information
    #    only if evidence standard was also not met (keeps consistency with sample).
    # NOTE: sample case_002 has not_enough_information but still lists both images
    #       as supporting. We follow the VLM's choice here.

    # 7. Build final flags list
    if flags:
        result["risk_flags"] = sorted(flags)
    else:
        result["risk_flags"] = ["none"]

    return result
