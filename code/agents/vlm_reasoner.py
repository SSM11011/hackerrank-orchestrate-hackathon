"""Gemini VLM orchestration: send claim + images, return structured JSON."""

import json
import re
import time
import pathlib
from typing import Any
import warnings

# Suppress deprecation warning from the old google-generativeai package
warnings.filterwarnings("ignore", category=FutureWarning, module="google")
import google.generativeai as genai
from PIL import Image

from config import (
    DEFAULT_MODEL,
    MAX_RETRIES,
    REQUEST_DELAY_SECONDS,
    VLM_SYSTEM_INSTRUCTION,
    VLM_ANALYSIS_PROMPT,
    PER_IMAGE_PROMPT,
    PER_IMAGE_AGGREGATION_PROMPT,
    FEW_SHOT_PREFIX,
    ALLOWED_CLAIM_STATUSES,
    ALLOWED_SEVERITIES,
    ALLOWED_ISSUE_TYPES,
    ALLOWED_RISK_FLAGS,
    ALLOWED_OBJECT_PARTS,
)
from utils.data_loader import extract_image_ids, format_evidence_requirements_text


def _configure_gemini(api_key: str, model_name: str) -> genai.GenerativeModel:
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name=model_name,
        system_instruction=VLM_SYSTEM_INSTRUCTION,
    )


def _parse_retry_delay(error_str: str) -> float:
    """Extract suggested retry delay from a 429 error message; default 20s."""
    match = re.search(r"retry_delay\s*\{\s*seconds:\s*(\d+)", str(error_str))
    if match:
        return float(match.group(1)) + 2.0
    # Try plain 'retry in Xs' pattern
    match = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", str(error_str), re.I)
    if match:
        return float(match.group(1)) + 2.0
    return 20.0


def _extract_json(text: str) -> dict:
    """Robustly extract a JSON object from LLM response text."""
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text.strip(), flags=re.MULTILINE)
    text = text.strip()

    # Try direct parse first
    try:
        parsed = json.loads(text)
        # Some models wrap the object in a list
        if isinstance(parsed, list) and parsed:
            parsed = parsed[0]
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Find the first { ... } block
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from response: {text[:300]}")


def _sanitize_output(raw: dict, claim_object: str, image_ids: list[str]) -> dict:
    """
    Enforce allowed values on the VLM output.
    Falls back to 'unknown' for invalid enum values instead of crashing.
    """
    allowed_parts = ALLOWED_OBJECT_PARTS.get(claim_object, set())

    # claim_status
    status = raw.get("claim_status", "not_enough_information")
    if status not in ALLOWED_CLAIM_STATUSES:
        status = "not_enough_information"

    # severity
    severity = raw.get("severity", "unknown")
    if severity not in ALLOWED_SEVERITIES:
        severity = "unknown"

    # issue_type
    issue = raw.get("issue_type", "unknown")
    if issue not in ALLOWED_ISSUE_TYPES:
        issue = "unknown"

    # object_part
    part = raw.get("object_part", "unknown")
    if part not in allowed_parts:
        part = "unknown"

    # risk_flags - filter to allowed set and deduplicate
    raw_flags = raw.get("risk_flags", ["none"])
    if isinstance(raw_flags, str):
        raw_flags = [f.strip() for f in raw_flags.split(";")]
    flags = [f for f in raw_flags if f in ALLOWED_RISK_FLAGS]
    if not flags:
        flags = ["none"]

    # supporting_image_ids - keep only valid IDs
    raw_supp = raw.get("supporting_image_ids", [])
    if isinstance(raw_supp, str):
        raw_supp = [s.strip() for s in raw_supp.split(";") if s.strip()]
    supporting = [s for s in raw_supp if s in image_ids]

    # booleans
    evidence_met = bool(raw.get("evidence_standard_met", False))
    valid_img = bool(raw.get("valid_image", True))

    return {
        "evidence_standard_met": evidence_met,
        "evidence_standard_met_reason": str(raw.get("evidence_standard_met_reason", ""))[:500],
        "valid_image": valid_img,
        "issue_type": issue,
        "object_part": part,
        "claim_status": status,
        "claim_status_justification": str(raw.get("claim_status_justification", ""))[:1000],
        "supporting_image_ids": supporting,
        "risk_flags": flags,
        "severity": severity,
        "image_notes": raw.get("image_notes", []),
    }


def _build_prompt(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    image_ids: list[str],
    evidence_requirements: list[dict],
) -> str:
    reqs_text = format_evidence_requirements_text(evidence_requirements)
    return VLM_ANALYSIS_PROMPT.format(
        claim_object=claim_object,
        num_images=len(image_ids),
        image_ids=", ".join(image_ids),
        user_claim=user_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        evidence_requirements=reqs_text,
    )


# Models tried in order when daily quota is exhausted on earlier ones
FALLBACK_MODEL_CHAIN = [
    DEFAULT_MODEL,
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
]

# Track which models have hit their daily limit this process run
_exhausted_models: set[str] = set()


def _is_daily_limit_error(err_str: str) -> bool:
    return "PerDay" in err_str or "per_day" in err_str.lower()


def _call_with_fallback(
    contents: list,
    claim_object: str,
    image_ids: list[str],
    api_key: str,
    model_name: str,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """
    Try model_name first, then walk FALLBACK_MODEL_CHAIN if daily quota is hit.
    """
    chain = [model_name] + [m for m in FALLBACK_MODEL_CHAIN if m != model_name]

    for candidate in chain:
        if candidate in _exhausted_models:
            continue

        model = _configure_gemini(api_key, candidate)
        last_error: Exception = RuntimeError("No attempts made")

        for attempt in range(MAX_RETRIES):
            try:
                response = model.generate_content(
                    contents,
                    generation_config=genai.types.GenerationConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                    ),
                )
                raw_json = _extract_json(response.text)
                result = _sanitize_output(raw_json, claim_object, image_ids)
                result["_model_used"] = candidate
                return result
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if _is_daily_limit_error(err_str):
                    print(f"  [DAILY LIMIT] {candidate} daily quota exhausted; trying next model.")
                    _exhausted_models.add(candidate)
                    break  # move to next model in chain
                elif "429" in err_str or "quota" in err_str.lower():
                    wait = _parse_retry_delay(err_str)
                    print(f"  [RATE LIMIT] {candidate}: waiting {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})")
                    time.sleep(wait)
                else:
                    wait = REQUEST_DELAY_SECONDS * (2 ** attempt)
                    time.sleep(wait)

        if candidate not in _exhausted_models:
            # Non-quota error exhausted retries for this model
            print(f"  [WARN] {candidate} failed: {last_error}")

    return None  # all models exhausted


def analyze_claim(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    pil_images: list[Image.Image],
    image_ids: list[str],
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    prompt_prefix: str = "",
) -> dict[str, Any]:
    """
    Send claim text + images to Gemini and return a sanitized structured result.
    Automatically falls back to alternative models if daily quota is exhausted.

    prompt_prefix: optional text prepended to the prompt (used for few-shot examples).
    temperature: sampling temperature (used for self-consistency variation).
    """
    prompt = _build_prompt(
        claim_object, user_claim, history_summary, history_flags,
        image_ids, evidence_requirements,
    )
    if prompt_prefix:
        prompt = prompt_prefix + "\n\n" + prompt
    contents = [prompt] + pil_images

    result = _call_with_fallback(
        contents, claim_object, image_ids, api_key, model_name, temperature=temperature,
    )

    if result is not None:
        return result

    # All models exhausted / failed — safe fallback
    print(f"  [WARN] All models failed for this claim.")
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "VLM analysis failed; defaulting to insufficient evidence.",
        "valid_image": False,
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Automated analysis could not be completed for this claim.",
        "supporting_image_ids": [],
        "risk_flags": ["manual_review_required"],
        "severity": "unknown",
        "image_notes": [],
    }


# ---------------------------------------------------------------------------
# Strategy B: two-step approach (text parsing first, then visual analysis)
# ---------------------------------------------------------------------------

TEXT_EXTRACTION_PROMPT = """Extract the core damage claim from this customer conversation.
Return JSON with exactly these fields:
{{
  "claimed_part": "the specific part the user says is damaged",
  "claimed_issue": "the type of damage they describe (dent, scratch, crack, etc.)",
  "claim_summary": "one sentence summary of what the user claims"
}}
Conversation:
{user_claim}"""


def extract_claim_intent_text_only(
    user_claim: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, str]:
    """
    Strategy B step 1: text-only call to extract structured claim intent.
    Returns {'claimed_part', 'claimed_issue', 'claim_summary'}.
    """
    prompt = TEXT_EXTRACTION_PROMPT.format(user_claim=user_claim)

    chain = [model_name] + [m for m in FALLBACK_MODEL_CHAIN if m != model_name]
    for candidate in chain:
        if candidate in _exhausted_models:
            continue
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(candidate)
        for attempt in range(MAX_RETRIES):
            try:
                resp = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                return _extract_json(resp.text)
            except Exception as exc:
                err_str = str(exc)
                if _is_daily_limit_error(err_str):
                    _exhausted_models.add(candidate)
                    break
                time.sleep(REQUEST_DELAY_SECONDS * (2 ** attempt))

    return {"claimed_part": "unknown", "claimed_issue": "unknown", "claim_summary": user_claim[:200]}


def analyze_claim_two_step(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    pil_images: list[Image.Image],
    image_ids: list[str],
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """
    Strategy B: first extract claim intent with text-only call,
    then enrich the visual analysis prompt with the extracted intent.
    """
    intent = extract_claim_intent_text_only(user_claim, api_key, model_name)
    time.sleep(REQUEST_DELAY_SECONDS)

    enriched_claim = (
        f"{user_claim}\n\n"
        f"[Extracted intent] Claimed part: {intent.get('claimed_part', '')}. "
        f"Claimed issue: {intent.get('claimed_issue', '')}."
    )

    result = analyze_claim(
        claim_object=claim_object,
        user_claim=enriched_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        pil_images=pil_images,
        image_ids=image_ids,
        evidence_requirements=evidence_requirements,
        api_key=api_key,
        model_name=model_name,
    )
    result["_strategy"] = "two_step"
    return result


# ---------------------------------------------------------------------------
# Shared low-level text generation helper (used by strategies C, D, E)
# ---------------------------------------------------------------------------

def _generate_with_fallback(
    contents: list,
    api_key: str,
    model_name: str,
    temperature: float = 0.1,
) -> str | None:
    """
    Low-level: return the raw response text, walking the model fallback chain
    when a daily quota is exhausted. Returns None if every model fails.
    """
    chain = [model_name] + [m for m in FALLBACK_MODEL_CHAIN if m != model_name]
    for candidate in chain:
        if candidate in _exhausted_models:
            continue
        model = _configure_gemini(api_key, candidate)
        last_error: Exception = RuntimeError("No attempts made")
        for attempt in range(MAX_RETRIES):
            try:
                resp = model.generate_content(
                    contents,
                    generation_config=genai.types.GenerationConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                    ),
                )
                return resp.text
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if _is_daily_limit_error(err_str):
                    _exhausted_models.add(candidate)
                    break
                elif "429" in err_str or "quota" in err_str.lower():
                    time.sleep(_parse_retry_delay(err_str))
                else:
                    time.sleep(REQUEST_DELAY_SECONDS * (2 ** attempt))
        if candidate not in _exhausted_models:
            print(f"  [WARN] {candidate} failed: {last_error}")
    return None


def _empty_fallback_result() -> dict[str, Any]:
    """Safe fallback when all models fail for a claim."""
    return {
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "VLM analysis failed; defaulting to insufficient evidence.",
        "valid_image": False,
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Automated analysis could not be completed for this claim.",
        "supporting_image_ids": [],
        "risk_flags": ["manual_review_required"],
        "severity": "unknown",
        "image_notes": [],
    }


# ---------------------------------------------------------------------------
# Strategy C: per-image analysis then aggregation
# ---------------------------------------------------------------------------

def _inspect_single_image(
    pil_image: Image.Image,
    image_id: str,
    claim_object: str,
    claim_summary: str,
    api_key: str,
    model_name: str,
) -> dict[str, Any]:
    """Inspect one image and return its raw structured findings."""
    allowed_parts = ", ".join(sorted(ALLOWED_OBJECT_PARTS.get(claim_object, {"unknown"})))
    prompt = PER_IMAGE_PROMPT.format(
        claim_object=claim_object,
        image_id=image_id,
        claim_summary=claim_summary,
        allowed_parts=allowed_parts,
    )
    text = _generate_with_fallback([prompt, pil_image], api_key, model_name)
    if text is None:
        return {"image_id": image_id, "object_in_image": "unclear",
                "object_matches_claim": False, "visible_part": "unknown",
                "visible_issue": "unknown", "damage_visible": False,
                "quality_ok": False, "quality_problem": "none",
                "has_instruction_text": False, "severity_hint": "unknown",
                "description": "Image could not be analyzed."}
    try:
        finding = _extract_json(text)
        finding["image_id"] = image_id  # ensure ID is correct
        return finding
    except Exception:
        return {"image_id": image_id, "object_in_image": "unclear",
                "object_matches_claim": False, "visible_part": "unknown",
                "visible_issue": "unknown", "damage_visible": False,
                "quality_ok": False, "quality_problem": "none",
                "has_instruction_text": False, "severity_hint": "unknown",
                "description": "Image analysis returned malformed data."}


def _format_per_image_findings(findings: list[dict]) -> str:
    """Format per-image findings as readable text for the aggregation prompt."""
    lines = []
    for f in findings:
        lines.append(
            f"- {f.get('image_id', '?')}: object={f.get('object_in_image', '?')}, "
            f"matches_claim={f.get('object_matches_claim', '?')}, "
            f"part={f.get('visible_part', '?')}, issue={f.get('visible_issue', '?')}, "
            f"damage_visible={f.get('damage_visible', '?')}, "
            f"quality_ok={f.get('quality_ok', '?')} ({f.get('quality_problem', 'none')}), "
            f"instruction_text={f.get('has_instruction_text', False)}, "
            f"severity_hint={f.get('severity_hint', 'unknown')}. "
            f"\"{f.get('description', '')}\""
        )
    return "\n".join(lines)


def analyze_claim_per_image(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    pil_images: list[Image.Image],
    image_ids: list[str],
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """
    Strategy C: inspect each image separately, then aggregate the findings into
    one final decision via a text-only reasoning call.
    Directly satisfies REQ_GENERAL_MULTI_IMAGE (consider each image separately).
    """
    if not pil_images:
        return _empty_fallback_result()

    # Step 1: per-image inspection (one call per image)
    findings: list[dict] = []
    for img, img_id in zip(pil_images, image_ids):
        findings.append(_inspect_single_image(
            img, img_id, claim_object, user_claim[:300], api_key, model_name,
        ))
        time.sleep(REQUEST_DELAY_SECONDS)

    # Step 2: aggregation (text-only)
    allowed_parts = ", ".join(sorted(ALLOWED_OBJECT_PARTS.get(claim_object, {"unknown"})))
    agg_prompt = PER_IMAGE_AGGREGATION_PROMPT.format(
        claim_object=claim_object,
        user_claim=user_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        evidence_requirements=format_evidence_requirements_text(evidence_requirements),
        per_image_findings=_format_per_image_findings(findings),
        allowed_parts=allowed_parts,
    )
    text = _generate_with_fallback([agg_prompt], api_key, model_name)
    if text is None:
        result = _empty_fallback_result()
    else:
        try:
            raw = _extract_json(text)
            result = _sanitize_output(raw, claim_object, image_ids)
        except Exception:
            result = _empty_fallback_result()

    # Carry through per-image instruction-text detection so the rule layer sees it
    result["image_notes"] = [
        {"image_id": f.get("image_id"), "has_instruction_text": bool(f.get("has_instruction_text", False))}
        for f in findings
    ]
    result["_strategy"] = "per_image"
    return result


# ---------------------------------------------------------------------------
# Strategy D: few-shot prompting
# ---------------------------------------------------------------------------

def analyze_claim_few_shot(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    pil_images: list[Image.Image],
    image_ids: list[str],
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """
    Strategy D: same single-call analysis as Strategy A, but prepend curated
    demonstration examples to calibrate severity, flags, and status conventions.
    """
    result = analyze_claim(
        claim_object=claim_object,
        user_claim=user_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        pil_images=pil_images,
        image_ids=image_ids,
        evidence_requirements=evidence_requirements,
        api_key=api_key,
        model_name=model_name,
        prompt_prefix=FEW_SHOT_PREFIX,
    )
    result["_strategy"] = "few_shot"
    return result


# ---------------------------------------------------------------------------
# Strategy E: self-consistency voting
# ---------------------------------------------------------------------------

def _mode(values: list) -> Any:
    """Return the most common value; first-seen on ties. None for empty input."""
    if not values:
        return None
    counts: dict = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts.values())
    for v in values:  # preserve first-seen order on ties
        if counts[v] == best:
            return v
    return values[0]


# Tie-break priority for claim_status: prefer the more conservative outcome
_STATUS_PRIORITY = ["not_enough_information", "contradicted", "supported"]


def _vote_claim_status(statuses: list[str]) -> str:
    """Majority vote on claim_status; ties broken toward the conservative side."""
    counts: dict[str, int] = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    best = max(counts.values())
    tied = [s for s, c in counts.items() if c == best]
    for s in _STATUS_PRIORITY:
        if s in tied:
            return s
    return tied[0]


def _vote_results(results: list[dict]) -> dict[str, Any]:
    """Combine multiple analysis runs into one via majority voting."""
    if not results:
        return _empty_fallback_result()
    if len(results) == 1:
        return results[0]

    winning_status = _vote_claim_status([r["claim_status"] for r in results])
    # Use only the runs that agree with the winning status for the other fields
    agreeing = [r for r in results if r["claim_status"] == winning_status] or results
    representative = agreeing[0]

    # Risk flags: keep flags that appear in at least half of the agreeing runs
    threshold = (len(agreeing) + 1) // 2
    flag_counts: dict[str, int] = {}
    for r in agreeing:
        for f in set(r.get("risk_flags", [])):
            if f != "none":
                flag_counts[f] = flag_counts.get(f, 0) + 1
    voted_flags = sorted([f for f, c in flag_counts.items() if c >= threshold])
    if not voted_flags:
        voted_flags = ["none"]

    return {
        "evidence_standard_met": _mode([r["evidence_standard_met"] for r in agreeing]),
        "evidence_standard_met_reason": representative["evidence_standard_met_reason"],
        "valid_image": _mode([r["valid_image"] for r in agreeing]),
        "issue_type": _mode([r["issue_type"] for r in agreeing]),
        "object_part": _mode([r["object_part"] for r in agreeing]),
        "claim_status": winning_status,
        "claim_status_justification": representative["claim_status_justification"],
        "supporting_image_ids": representative["supporting_image_ids"],
        "risk_flags": voted_flags,
        "severity": _mode([r["severity"] for r in agreeing]),
        "image_notes": representative.get("image_notes", []),
    }


def analyze_claim_self_consistency(
    claim_object: str,
    user_claim: str,
    history_summary: str,
    history_flags: str,
    pil_images: list[Image.Image],
    image_ids: list[str],
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    num_samples: int = 3,
) -> dict[str, Any]:
    """
    Strategy E: run the single-prompt analysis num_samples times with raised
    temperature, then majority-vote the results to reduce variance.
    """
    runs: list[dict] = []
    for i in range(num_samples):
        temp = 0.1 if i == 0 else 0.5  # first run deterministic, rest varied
        runs.append(analyze_claim(
            claim_object=claim_object,
            user_claim=user_claim,
            history_summary=history_summary,
            history_flags=history_flags,
            pil_images=pil_images,
            image_ids=image_ids,
            evidence_requirements=evidence_requirements,
            api_key=api_key,
            model_name=model_name,
            temperature=temp,
        ))
        time.sleep(REQUEST_DELAY_SECONDS)

    result = _vote_results(runs)
    result["_strategy"] = "self_consistency"
    return result
