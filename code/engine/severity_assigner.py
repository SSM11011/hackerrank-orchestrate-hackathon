"""Merge VLM risk flags with user history flags; enforce allowed values."""

from config import ALLOWED_RISK_FLAGS, ALLOWED_SEVERITIES


# Map (issue_type, claim_status) to baseline severity
_SEVERITY_MATRIX: dict[tuple[str, str], str] = {
    ("glass_shatter", "supported"): "high",
    ("broken_part", "supported"): "high",
    ("missing_part", "supported"): "high",
    ("crack", "supported"): "medium",
    ("dent", "supported"): "medium",
    ("crushed_packaging", "supported"): "medium",
    ("torn_packaging", "supported"): "medium",
    ("water_damage", "supported"): "medium",
    ("scratch", "supported"): "low",
    ("stain", "supported"): "low",
    ("none", "supported"): "none",
    ("none", "contradicted"): "none",
    ("none", "not_enough_information"): "none",
}


def merge_risk_flags(
    vlm_flags: list[str],
    history_flags_str: str,
) -> list[str]:
    """
    Combine risk flags from VLM output and user history.
    Deduplicates and filters to allowed values.
    Returns ['none'] if no real flags exist.
    """
    combined: set[str] = set()

    for f in vlm_flags:
        cleaned = f.strip().lower()
        if cleaned in ALLOWED_RISK_FLAGS and cleaned != "none":
            combined.add(cleaned)

    if history_flags_str:
        for f in history_flags_str.split(";"):
            cleaned = f.strip().lower()
            if cleaned in ALLOWED_RISK_FLAGS and cleaned != "none":
                combined.add(cleaned)

    if not combined:
        return ["none"]
    return sorted(combined)


def compute_severity(
    issue_type: str,
    claim_status: str,
    vlm_severity: str,
) -> str:
    """
    Combine matrix-based severity with VLM's assessment.
    VLM severity takes precedence if it is a valid non-unknown value;
    otherwise fall back to the matrix.
    """
    if claim_status == "contradicted":
        return "none"

    if claim_status == "not_enough_information":
        return "unknown"

    if vlm_severity in ALLOWED_SEVERITIES and vlm_severity != "unknown":
        return vlm_severity

    matrix_key = (issue_type, claim_status)
    return _SEVERITY_MATRIX.get(matrix_key, "unknown")
