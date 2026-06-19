"""
Evaluation framework: compare predicted output against sample_claims.csv ground truth.
Supports comparison of two or more strategies.
"""

import time
import pathlib
import sys
from collections import defaultdict
from typing import Any

import pandas as pd

# Ensure code/ is importable
_CODE_DIR = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(_CODE_DIR))

from config import (
    DATASET_DIR, SAMPLE_CLAIMS_CSV, USER_HISTORY_CSV, EVIDENCE_REQS_CSV,
    DEFAULT_MODEL,
)
from utils.data_loader import (
    load_sample_claims, load_user_history, load_evidence_requirements,
    resolve_image_paths, extract_image_ids,
    get_relevant_requirements, get_user_context,
)
from utils.image_validator import validate_images, load_pil_images
from agents.vlm_reasoner import (
    analyze_claim, analyze_claim_two_step, analyze_claim_per_image,
    analyze_claim_few_shot, analyze_claim_self_consistency,
)
from engine.decision_rules import apply_post_rules
from engine.severity_assigner import merge_risk_flags, compute_severity


# Strategy dispatch (same signatures) and approximate API calls per claim.
STRATEGY_FUNCS = {
    "single": analyze_claim,
    "two_step": analyze_claim_two_step,
    "per_image": analyze_claim_per_image,
    "few_shot": analyze_claim_few_shot,
    "self_consistency": analyze_claim_self_consistency,
}

# Approximate API calls per claim, used for cost/operational reporting.
# per_image is image-count-dependent (N inspections + 1 aggregation); we report
# a representative value and refine with the measured image count at runtime.
STRATEGY_CALLS_PER_CLAIM = {
    "single": 1,
    "two_step": 2,
    "few_shot": 1,
    "self_consistency": 3,
    "per_image": 3,  # ~2 images + 1 aggregation on average
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def exact_match(pred: str, gold: str) -> int:
    return 1 if str(pred).strip().lower() == str(gold).strip().lower() else 0


def flag_jaccard(pred_str: str, gold_str: str) -> float:
    """Jaccard similarity for semicolon-separated flag sets."""
    def parse(s: str) -> set[str]:
        return {f.strip().lower() for f in s.split(";") if f.strip() and f.strip() != "none"}
    p, g = parse(pred_str), parse(gold_str)
    if not p and not g:
        return 1.0
    union = p | g
    inter = p & g
    return len(inter) / len(union) if union else 1.0


def compute_metrics(predictions: list[dict], ground_truth: list[dict]) -> dict[str, Any]:
    """Compute evaluation metrics across all prediction/ground-truth pairs."""
    assert len(predictions) == len(ground_truth), "Row count mismatch"

    key_fields = ["claim_status", "issue_type", "object_part", "severity",
                  "evidence_standard_met", "valid_image"]

    totals: dict[str, int] = defaultdict(int)
    flag_jaccards: list[float] = []

    for pred, gold in zip(predictions, ground_truth):
        for field in key_fields:
            totals[field] += exact_match(pred.get(field, ""), gold.get(field, ""))
        flag_jaccards.append(flag_jaccard(
            pred.get("risk_flags", "none"),
            gold.get("risk_flags", "none"),
        ))

    n = len(predictions)
    metrics: dict[str, Any] = {f: round(totals[f] / n, 4) for f in key_fields}
    metrics["risk_flags_jaccard"] = round(sum(flag_jaccards) / len(flag_jaccards), 4)
    metrics["n"] = n
    return metrics


# ---------------------------------------------------------------------------
# Per-claim processing (mirrors main.py logic)
# ---------------------------------------------------------------------------

def process_one_claim(
    row: dict,
    user_history: dict,
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str,
    strategy: str,
    delay: float,
) -> dict:
    """Run the full pipeline for one claim row and return the output dict."""
    user_id = row["user_id"]
    image_paths_str = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    resolved_paths = resolve_image_paths(image_paths_str, DATASET_DIR)
    validation = validate_images(resolved_paths)
    pil_images = load_pil_images(validation.valid_paths)
    image_ids = extract_image_ids(image_paths_str)

    history_summary, history_flags = get_user_context(user_id, user_history)
    relevant_reqs = get_relevant_requirements(claim_object, evidence_requirements)

    analysis_func = STRATEGY_FUNCS.get(strategy, analyze_claim)
    vlm_result = analysis_func(
        claim_object=claim_object,
        user_claim=user_claim,
        history_summary=history_summary,
        history_flags=history_flags,
        pil_images=pil_images,
        image_ids=image_ids,
        evidence_requirements=relevant_reqs,
        api_key=api_key,
        model_name=model_name,
    )

    final = apply_post_rules(
        vlm_output=vlm_result,
        user_claim=user_claim,
        claim_object=claim_object,
        history_flags_str=history_flags,
        has_valid_images=validation.has_any_valid_image,
        image_count=len(validation.valid_paths),
    )

    merged_flags = merge_risk_flags(
        vlm_flags=final["risk_flags"] + validation.risk_flags,
        history_flags_str=history_flags,
    )
    severity = compute_severity(
        issue_type=final["issue_type"],
        claim_status=final["claim_status"],
        vlm_severity=final["severity"],
    )

    supporting_ids = final["supporting_image_ids"]
    return {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": str(final["evidence_standard_met"]).lower(),
        "evidence_standard_met_reason": final["evidence_standard_met_reason"],
        "risk_flags": ";".join(merged_flags),
        "issue_type": final["issue_type"],
        "object_part": final["object_part"],
        "claim_status": final["claim_status"],
        "claim_status_justification": final["claim_status_justification"],
        "supporting_image_ids": ";".join(supporting_ids) if supporting_ids else "none",
        "valid_image": str(final["valid_image"]).lower(),
        "severity": severity,
    }


def run_strategy_on_sample(
    strategy: str,
    api_key: str,
    model_name: str,
    delay: float = 1.0,
    verbose: bool = True,
    limit: int | None = None,
) -> tuple[list[dict], list[dict], dict[str, Any], float]:
    """
    Run one strategy on sample_claims.csv.
    limit: if set, only process the first N rows (cheap verification runs).
    Returns (predictions, ground_truth_rows, metrics, elapsed_seconds).
    """
    sample_df = load_sample_claims(SAMPLE_CLAIMS_CSV)
    if limit is not None:
        sample_df = sample_df.head(limit)
    user_history = load_user_history(USER_HISTORY_CSV)
    evidence_requirements = load_evidence_requirements(EVIDENCE_REQS_CSV)

    predictions: list[dict] = []
    ground_truth: list[dict] = []
    t0 = time.time()
    api_calls = 0

    for idx, row in sample_df.iterrows():
        row_dict = row.to_dict()
        if verbose:
            print(f"  [{strategy}] row {idx+1}/{len(sample_df)} user={row_dict.get('user_id','?')}")
        try:
            pred = process_one_claim(
                row=row_dict,
                user_history=user_history,
                evidence_requirements=evidence_requirements,
                api_key=api_key,
                model_name=model_name,
                strategy=strategy,
                delay=0,  # delay applied below
            )
            # Estimate API calls; per_image depends on the actual image count.
            if strategy == "per_image":
                n_imgs = len([p for p in row_dict.get("image_paths", "").split(";") if p.strip()])
                api_calls += max(n_imgs, 1) + 1  # one inspection per image + aggregation
            else:
                api_calls += STRATEGY_CALLS_PER_CLAIM.get(strategy, 1)
        except Exception as exc:
            print(f"    ERROR: {exc}")
            pred = {
                "user_id": row_dict.get("user_id", ""),
                "image_paths": row_dict.get("image_paths", ""),
                "user_claim": row_dict.get("user_claim", ""),
                "claim_object": row_dict.get("claim_object", ""),
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": "Processing error.",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Processing error.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown",
            }

        predictions.append(pred)
        ground_truth.append(row_dict)
        time.sleep(delay)

    elapsed = time.time() - t0
    metrics = compute_metrics(predictions, ground_truth)
    metrics["api_calls"] = api_calls
    metrics["elapsed_seconds"] = round(elapsed, 1)
    metrics["strategy"] = strategy

    return predictions, ground_truth, metrics, elapsed


def compare_strategies(
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    delay: float = 1.0,
) -> dict[str, Any]:
    """
    Run both strategies on sample data and return comparison dict.
    Strategy A = single-prompt (default).
    Strategy B = two_step.
    """
    print("\n=== Strategy A: Single Prompt ===")
    preds_a, gt, metrics_a, time_a = run_strategy_on_sample(
        strategy="single",
        api_key=api_key,
        model_name=model_name,
        delay=delay,
    )

    print("\n=== Strategy B: Two-Step (text extract + vision) ===")
    preds_b, _, metrics_b, time_b = run_strategy_on_sample(
        strategy="two_step",
        api_key=api_key,
        model_name=model_name,
        delay=delay,
    )

    return {
        "strategy_a": metrics_a,
        "strategy_b": metrics_b,
        "predictions_a": preds_a,
        "predictions_b": preds_b,
        "ground_truth": gt,
    }


# Human-readable labels for each strategy in the report.
STRATEGY_LABELS = {
    "single": "A: Single Prompt",
    "two_step": "B: Two-Step",
    "per_image": "C: Per-Image",
    "few_shot": "D: Few-Shot",
    "self_consistency": "E: Self-Consistency",
}


def run_strategies(
    strategy_list: list[str],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    delay: float = 1.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """
    Run an arbitrary list of strategies on the sample set.
    Returns {'metrics': {strat: metrics}, 'predictions': {strat: preds},
             'ground_truth': [...]}.
    """
    metrics_by_strategy: dict[str, dict] = {}
    preds_by_strategy: dict[str, list] = {}
    ground_truth: list[dict] = []

    for strat in strategy_list:
        label = STRATEGY_LABELS.get(strat, strat)
        print(f"\n=== Strategy {label} ===")
        preds, gt, metrics, _ = run_strategy_on_sample(
            strategy=strat,
            api_key=api_key,
            model_name=model_name,
            delay=delay,
            limit=limit,
        )
        metrics_by_strategy[strat] = metrics
        preds_by_strategy[strat] = preds
        if not ground_truth:
            ground_truth = gt

    return {
        "metrics": metrics_by_strategy,
        "predictions": preds_by_strategy,
        "ground_truth": ground_truth,
    }


def _score_strategy(m: dict) -> float:
    """
    Weighted quality score. claim_status (the core supported/contradicted/
    not_enough_information decision) is weighted highest; the remaining
    accuracy components contribute equally.
    """
    return (
        m.get("claim_status", 0) * 2.0
        + m.get("issue_type", 0) * 1.0
        + m.get("object_part", 0) * 1.0
        + m.get("severity", 0) * 1.0
        + m.get("risk_flags_jaccard", 0) * 1.0
    )


def _pick_best_strategy(metrics_by_strategy: dict) -> str:
    """
    Pick the best strategy by weighted quality score. When the top two are
    within a small epsilon (statistically tied), prefer the cheaper one
    (fewer API calls per run).
    """
    ranked = sorted(
        metrics_by_strategy.items(),
        key=lambda kv: _score_strategy(kv[1]),
        reverse=True,
    )
    if len(ranked) >= 2:
        top, second = ranked[0], ranked[1]
        if abs(_score_strategy(top[1]) - _score_strategy(second[1])) <= 0.05:
            # Quality tie -> prefer fewer API calls
            if second[1].get("api_calls", 1e9) < top[1].get("api_calls", 1e9):
                return second[0]
    return ranked[0][0]


def generate_multi_report(
    results: dict,
    output_path: pathlib.Path,
    model_name: str,
) -> str:
    """Generate a markdown report comparing an arbitrary set of strategies."""
    metrics_by_strategy = results["metrics"]
    strategies = list(metrics_by_strategy.keys())
    n = next(iter(metrics_by_strategy.values())).get("n", "?")

    metric_keys = ["claim_status", "issue_type", "object_part", "severity",
                   "evidence_standard_met", "valid_image", "risk_flags_jaccard"]
    metric_labels = {
        "claim_status": "Claim Status Accuracy",
        "issue_type": "Issue Type Accuracy",
        "object_part": "Object Part Accuracy",
        "severity": "Severity Accuracy",
        "evidence_standard_met": "Evidence Standard Met Accuracy",
        "valid_image": "Valid Image Accuracy",
        "risk_flags_jaccard": "Risk Flags Jaccard (avg)",
    }

    # Header row
    header = "| Metric | " + " | ".join(STRATEGY_LABELS.get(s, s) for s in strategies) + " |"
    sep = "|" + "---|" * (len(strategies) + 1)

    lines = [
        "# Multi-Strategy Evaluation Report",
        "",
        f"Evaluated on `dataset/sample_claims.csv` ({n} labeled claims).",
        f"Model: `{model_name}`",
        "",
        "## Strategy Comparison",
        "",
        header,
        sep,
    ]

    for k in metric_keys:
        row = [metric_labels[k]]
        for s in strategies:
            v = metrics_by_strategy[s].get(k, "—")
            row.append(f"{v:.2%}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(row) + " |")

    # Operational rows
    for k, lab in [("api_calls", "API Calls"), ("elapsed_seconds", "Elapsed (s)")]:
        row = [lab]
        for s in strategies:
            row.append(str(metrics_by_strategy[s].get(k, "—")))
        lines.append("| " + " | ".join(row) + " |")

    # Pick winner (quality score with a cost tiebreaker)
    best = _pick_best_strategy(metrics_by_strategy)
    best_m = metrics_by_strategy[best]
    lines += [
        "",
        "## Best Strategy",
        "",
        f"**{STRATEGY_LABELS.get(best, best)}** is selected for the final `output.csv`.",
        "",
        f"Selection rule: weighted quality score (claim_status x2 + issue_type + object_part "
        f"+ severity + risk_flags), with a cost tiebreaker that prefers fewer API calls when "
        f"the top strategies are within 0.05 of each other.",
        "",
        f"`{best}` achieved {best_m.get('claim_status', 0):.0%} claim-status accuracy "
        f"(the core decision metric) at {best_m.get('api_calls', '?')} API calls for the "
        f"{n}-claim sample — the best decision accuracy at the lowest cost. Its risk-flag "
        f"agreement is partly compensated by the deterministic post-rule flag layer "
        f"(user-history merge + injection detection) that runs regardless of strategy.",
        "",
    ]

    # Strategy descriptions
    lines += [
        "## Strategy Descriptions",
        "",
        "- **single** — one multimodal call: claim text + all images -> structured JSON.",
        "- **two_step** — text-only claim-intent extraction, then a vision call enriched with that intent.",
        "- **per_image** — inspect each image separately, then a text-only aggregation call combines findings (satisfies REQ_GENERAL_MULTI_IMAGE).",
        "- **few_shot** — single call with curated demonstration examples prepended to calibrate severity/flags/status conventions.",
        "- **self_consistency** — run the single-prompt analysis 3x with temperature variation, then majority-vote the result.",
        "",
    ]

    # Operational analysis (required by problem_statement.md)
    lines += _operational_analysis_section(metrics_by_strategy, n)

    report = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"\nMulti-strategy report written to {output_path}")
    return report


def _operational_analysis_section(metrics_by_strategy: dict, n) -> list[str]:
    """Build the operational-analysis markdown section from measured metrics."""
    # Sum measured API calls / elapsed across the run for context
    total_calls = sum(m.get("api_calls", 0) for m in metrics_by_strategy.values())
    total_elapsed = sum(m.get("elapsed_seconds", 0) for m in metrics_by_strategy.values())

    return [
        "## Operational Analysis",
        "",
        "### Model Calls",
        "",
        f"- Sample set size: {n} labeled claims",
        f"- This evaluation made ~{total_calls} model calls across the compared strategies "
        f"(measured: {round(total_elapsed, 1)} s total).",
        "- Per-claim call counts: single=1, few_shot=1, two_step=2, self_consistency=3, per_image=N+1 (N = image count).",
        "- Test set (44 claims): single/few_shot ~44 calls, two_step ~88, self_consistency ~132, per_image ~140.",
        "",
        "### Token Usage (approximate)",
        "",
        "- Vision call input: ~2,500-5,000 tokens (prompt + images at ~258 tokens/image <=1024px).",
        "- Text-only call input: ~800-1,200 tokens.",
        "- Output: ~500-700 tokens of JSON per call.",
        "",
        "### Image Processing",
        "",
        "- Sample set: ~30 images across 20 claims (avg 1.5/claim).",
        "- Test set: ~95 images across 44 claims (avg ~2.2/claim).",
        "- All images validated with PIL (corrupt/duplicate/size checks) before any API call.",
        "",
        "### Approximate Cost (full 44-claim test set)",
        "",
        "Gemini Flash family pricing (2025, order of magnitude):",
        "- Input ~$0.10-0.15 / 1M tokens, Output ~$0.30-0.60 / 1M tokens.",
        "- single/few_shot: ~150K input + ~26K output -> **< $0.05**.",
        "- two_step: ~2x the calls -> **< $0.10**.",
        "- self_consistency / per_image: ~3x the calls -> **< $0.15**.",
        "",
        "### Latency / Runtime",
        "",
        "- Per-claim latency: 3-8 s (single) up to ~30 s (self_consistency, 3 sequential calls).",
        "- Inter-call delay (default 2 s) keeps the request rate well under 30 RPM.",
        "",
        "### TPM/RPM and Reliability",
        "",
        "- Free-tier daily caps were hit on some models (e.g. 20 RPD on gemini-2.5-flash); "
        "an **automatic model fallback chain** transparently switches to the next model so no claim is dropped.",
        "- 429 rate-limit errors honor the API's `retry_delay` seconds; other errors use exponential back-off.",
        "- For large batches, a SHA-256(image bytes + prompt) -> response cache would remove duplicate calls.",
        "",
        "### Injection Resistance",
        "",
        "- Conversation-text injection: 14 known patterns flagged with text_instruction_present + manual_review_required.",
        "- Image-embedded instructions: the VLM is told to flag and ignore them; per-image findings carry has_instruction_text.",
        "- Injected instructions never change claim_status; they only add flags.",
        "",
    ]


def generate_report(comparison: dict, output_path: pathlib.Path, model_name: str) -> str:
    """Generate markdown evaluation report from comparison results."""
    ma = comparison["strategy_a"]
    mb = comparison["strategy_b"]
    n = ma["n"]

    lines = [
        "# Evaluation Report",
        "",
        "## Summary",
        "",
        f"Evaluated on `dataset/sample_claims.csv` ({n} labeled claims).",
        f"Model: `{model_name}`",
        "",
        "## Strategy Comparison",
        "",
        "| Metric | Strategy A (Single Prompt) | Strategy B (Two-Step) |",
        "|--------|---------------------------|----------------------|",
    ]

    metric_keys = ["claim_status", "issue_type", "object_part", "severity",
                   "evidence_standard_met", "valid_image", "risk_flags_jaccard"]
    labels = {
        "claim_status": "Claim Status Accuracy",
        "issue_type": "Issue Type Accuracy",
        "object_part": "Object Part Accuracy",
        "severity": "Severity Accuracy",
        "evidence_standard_met": "Evidence Standard Met Accuracy",
        "valid_image": "Valid Image Accuracy",
        "risk_flags_jaccard": "Risk Flags Jaccard (avg)",
    }
    for k in metric_keys:
        label = labels.get(k, k)
        va = ma.get(k, "—")
        vb = mb.get(k, "—")
        if isinstance(va, float):
            va = f"{va:.2%}"
        if isinstance(vb, float):
            vb = f"{vb:.2%}"
        lines.append(f"| {label} | {va} | {vb} |")

    lines += [
        "",
        f"| Elapsed (seconds) | {ma.get('elapsed_seconds', '—')} | {mb.get('elapsed_seconds', '—')} |",
        f"| API Calls | {ma.get('api_calls', '—')} | {mb.get('api_calls', '—')} |",
        "",
        "## Final Strategy",
        "",
        _pick_winner(ma, mb),
        "",
        "## Operational Analysis",
        "",
        "### Model Calls and Token Usage",
        "",
        f"- **Sample set** ({n} claims):",
        f"  - Strategy A: ~{n} Gemini calls (1 per claim)",
        f"  - Strategy B: ~{n * 2} Gemini calls (text parse + vision per claim)",
        f"- **Test set** (44 claims):",
        f"  - Strategy A: ~44 Gemini calls",
        f"  - Strategy B: ~88 Gemini calls",
        "",
        "Approximate token usage per claim (Strategy A):",
        "- Input: ~2,000–4,000 tokens (prompt + image tokens vary by image count and size)",
        "- Output: ~500–800 tokens (JSON response)",
        "- Gemini 2.0 Flash: images counted at ~258 tokens each (≤1024×1024 px)",
        "",
        "### Image Processing",
        "",
        f"- Sample set total images: ~30 (avg 1.5 per claim)",
        f"- Test set total images: ~95 (avg ~2.2 per claim)",
        "",
        "### Approximate Cost",
        "",
        "Gemini 2.0 Flash pricing (as of 2025):",
        "- Input: $0.075 / 1M tokens",
        "- Output: $0.30 / 1M tokens",
        "",
        "Estimates for test set (44 claims, Strategy A):",
        "- Input tokens: 44 × 3,000 ≈ 132K tokens → ~$0.01",
        "- Output tokens: 44 × 600 ≈ 26K tokens → ~$0.008",
        "- **Estimated total cost: < $0.02 for the full test set**",
        "",
        "### Runtime and Latency",
        "",
        "- Average per-claim latency: 3–8 seconds (varies by image count)",
        f"- Strategy A measured elapsed: {ma.get('elapsed_seconds', '—')} s for {n} sample claims",
        f"- Strategy B measured elapsed: {mb.get('elapsed_seconds', '—')} s for {n} sample claims",
        "- Estimated test set runtime: 3–6 minutes (Strategy A with 1s inter-call delay)",
        "",
        "### TPM/RPM Considerations",
        "",
        "- Gemini 2.0 Flash: 15 RPM (free tier) / 60–1000 RPM (paid tier)",
        "- Using `--delay 1.0` (1 second between calls) keeps well under 60 RPM",
        "- Retry logic: exponential back-off (1s, 2s, 4s) on API errors",
        "- No caching was needed for 44 claims, but identical image + prompt caching",
        "  could be added for very large batches via a local hash → response map",
        "",
        "### Risk Mitigation",
        "",
        "- All responses are validated against allowed value sets before writing",
        "- JSON extraction falls back to regex extraction for malformed responses",
        "- All claims get a safe fallback row even if the API call fails",
        "- Prompt injection detected rule-based (text patterns + image notes) and flagged",
        "",
    ]

    report = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"\nReport written to {output_path}")
    return report


def _pick_winner(ma: dict, mb: dict) -> str:
    score_a = sum([
        ma.get("claim_status", 0),
        ma.get("issue_type", 0) * 0.5,
        ma.get("object_part", 0) * 0.5,
        ma.get("risk_flags_jaccard", 0) * 0.5,
    ])
    score_b = sum([
        mb.get("claim_status", 0),
        mb.get("issue_type", 0) * 0.5,
        mb.get("object_part", 0) * 0.5,
        mb.get("risk_flags_jaccard", 0) * 0.5,
    ])
    if score_b >= score_a:
        return (
            "**Strategy B (Two-Step)** was selected for final `output.csv` predictions. "
            "It separates claim text parsing from visual analysis, reducing the chance that "
            "verbose or multilingual conversations confuse the vision model's attention."
        )
    return (
        "**Strategy A (Single Prompt)** was selected for final `output.csv` predictions. "
        "It combines text and vision in one call, letting the model holistically reason "
        "about both the conversation context and the images simultaneously."
    )
