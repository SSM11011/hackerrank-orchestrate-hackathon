"""
Main entry point: process dataset/claims.csv and write output.csv.

Usage:
    cd code/
    GEMINI_API_KEY=<your_key> python main.py

Or pass the key as a command-line argument:
    python main.py --api-key <your_key>

Options:
    --api-key KEY      Gemini API key (default: $GEMINI_API_KEY env var)
    --model MODEL      Gemini model name (default: gemini-2.0-flash)
    --strategy STRAT   one of: single (default), two_step, per_image,
                       few_shot, self_consistency
    --input PATH       Input CSV (default: dataset/claims.csv)
    --output PATH      Output CSV (default: output.csv in repo root)
    --delay SECS       Delay between API calls in seconds (default: 1.0)
"""

import argparse
import os
import pathlib
import sys
import time

import pandas as pd
from tqdm import tqdm

# Ensure the code/ directory is in sys.path so sibling imports work
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from config import (
    DATASET_DIR, OUTPUT_CSV, TEST_CLAIMS_CSV,
    USER_HISTORY_CSV, EVIDENCE_REQS_CSV,
    OUTPUT_COLUMNS, DEFAULT_MODEL, REQUEST_DELAY_SECONDS,
)
from utils.data_loader import (
    load_claims, load_user_history, load_evidence_requirements,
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


# Map strategy name -> analysis function. All share the same signature
# (claim_object, user_claim, history_summary, history_flags, pil_images,
#  image_ids, evidence_requirements, api_key, model_name).
STRATEGY_FUNCS = {
    "single": analyze_claim,
    "two_step": analyze_claim_two_step,
    "per_image": analyze_claim_per_image,
    "few_shot": analyze_claim_few_shot,
    "self_consistency": analyze_claim_self_consistency,
}


def process_claim(
    row: dict,
    user_history: dict,
    evidence_requirements: list[dict],
    api_key: str,
    model_name: str,
    strategy: str,
) -> dict:
    """Process a single claim row and return the output dict."""
    user_id = row["user_id"]
    image_paths_str = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    # --- Image loading and validation ---
    resolved_paths = resolve_image_paths(image_paths_str, DATASET_DIR)
    validation = validate_images(resolved_paths)
    pil_images = load_pil_images(validation.valid_paths)
    image_ids = extract_image_ids(image_paths_str)

    # --- User history context ---
    history_summary, history_flags = get_user_context(user_id, user_history)

    # --- Evidence requirements ---
    relevant_reqs = get_relevant_requirements(claim_object, evidence_requirements)

    # --- VLM analysis (dispatch on strategy) ---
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

    # --- Post-processing rules ---
    final = apply_post_rules(
        vlm_output=vlm_result,
        user_claim=user_claim,
        claim_object=claim_object,
        history_flags_str=history_flags,
        has_valid_images=validation.has_any_valid_image,
        image_count=len(validation.valid_paths),
    )

    # --- Risk flags (merge VLM + history + validation) ---
    merged_flags = merge_risk_flags(
        vlm_flags=final["risk_flags"] + validation.risk_flags,
        history_flags_str=history_flags,
    )

    # --- Severity (post-rule, uses merged claim_status) ---
    severity = compute_severity(
        issue_type=final["issue_type"],
        claim_status=final["claim_status"],
        vlm_severity=final["severity"],
    )

    # --- Assemble output row ---
    supporting_ids = final["supporting_image_ids"]
    supporting_str = ";".join(supporting_ids) if supporting_ids else "none"
    risk_str = ";".join(merged_flags)

    return {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": str(final["evidence_standard_met"]).lower(),
        "evidence_standard_met_reason": final["evidence_standard_met_reason"],
        "risk_flags": risk_str,
        "issue_type": final["issue_type"],
        "object_part": final["object_part"],
        "claim_status": final["claim_status"],
        "claim_status_justification": final["claim_status_justification"],
        "supporting_image_ids": supporting_str,
        "valid_image": str(final["valid_image"]).lower(),
        "severity": severity,
    }


def run_pipeline(
    input_csv: pathlib.Path,
    output_csv: pathlib.Path,
    api_key: str,
    model_name: str,
    strategy: str,
    delay: float,
) -> pd.DataFrame:
    """Run the full claim verification pipeline and write output.csv."""
    print(f"\n=== Damage Claim Verification Pipeline ===")
    print(f"Input:    {input_csv}")
    print(f"Output:   {output_csv}")
    print(f"Model:    {model_name}")
    print(f"Strategy: {strategy}")
    print()

    claims_df = load_claims(input_csv)
    user_history = load_user_history(USER_HISTORY_CSV)
    evidence_requirements = load_evidence_requirements(EVIDENCE_REQS_CSV)

    results = []
    errors = []

    for idx, row in tqdm(claims_df.iterrows(), total=len(claims_df), desc="Processing claims"):
        row_dict = row.to_dict()
        claim_id = f"row_{idx} user={row_dict.get('user_id','?')}"

        try:
            result = process_claim(
                row=row_dict,
                user_history=user_history,
                evidence_requirements=evidence_requirements,
                api_key=api_key,
                model_name=model_name,
                strategy=strategy,
            )
            results.append(result)
            print(f"  [{claim_id}] status={result['claim_status']} severity={result['severity']}")
        except Exception as exc:
            errors.append((claim_id, str(exc)))
            print(f"  [{claim_id}] ERROR: {exc}")
            # Emit a safe fallback row so output.csv always has correct row count
            results.append({
                "user_id": row_dict.get("user_id", ""),
                "image_paths": row_dict.get("image_paths", ""),
                "user_claim": row_dict.get("user_claim", ""),
                "claim_object": row_dict.get("claim_object", ""),
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": "Processing error occurred.",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Automated processing failed; manual review required.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown",
            })

        if delay > 0:
            time.sleep(delay)

    if errors:
        print(f"\n[WARN] {len(errors)} claims had errors:")
        for cid, err in errors:
            print(f"  {cid}: {err}")

    out_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)

    # Verify row count matches input
    assert len(out_df) == len(claims_df), (
        f"Output row count {len(out_df)} != input row count {len(claims_df)}"
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"\nWrote {len(out_df)} rows to {output_csv}")
    return out_df


def main():
    parser = argparse.ArgumentParser(description="Damage claim verification pipeline")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--strategy",
        choices=["single", "two_step", "per_image", "few_shot", "self_consistency"],
        default="single",
    )
    parser.add_argument("--input", default=str(TEST_CLAIMS_CSV))
    parser.add_argument("--output", default=str(OUTPUT_CSV))
    parser.add_argument("--delay", type=float, default=REQUEST_DELAY_SECONDS)
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: GEMINI_API_KEY not set. Use --api-key or set the env var.")
        sys.exit(1)

    run_pipeline(
        input_csv=pathlib.Path(args.input),
        output_csv=pathlib.Path(args.output),
        api_key=args.api_key,
        model_name=args.model,
        strategy=args.strategy,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
