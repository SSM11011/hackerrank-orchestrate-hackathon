"""
Evaluation entry point.

Usage:
    cd code/
    GEMINI_API_KEY=<key> python evaluation/main.py

    # Compare a custom set of strategies:
    python evaluation/main.py --strategies single,two_step,few_shot,per_image,self_consistency

    # Cheap verification run on just the first 3 sample rows:
    python evaluation/main.py --strategies single,few_shot --limit 3

Options:
    --api-key KEY        Gemini API key (default: $GEMINI_API_KEY env var)
    --model MODEL        Gemini model name (default from config)
    --delay SECS         Delay between API calls (default: 2.0)
    --strategies LIST    Comma-separated strategies to compare. When given, runs
                         the multi-strategy report. Choices: single, two_step,
                         per_image, few_shot, self_consistency
    --limit N            Only evaluate the first N sample rows (saves API calls)
    --skip-b             (legacy) Only run Strategy A
"""

import argparse
import os
import pathlib
import sys

import pandas as pd

# Ensure code/ root is importable
_CODE_DIR = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(_CODE_DIR))

from config import DEFAULT_MODEL, REQUEST_DELAY_SECONDS, OUTPUT_COLUMNS
from evaluation.evaluator import (
    run_strategy_on_sample,
    compare_strategies,
    generate_report,
    run_strategies,
    generate_multi_report,
)

EVAL_DIR = pathlib.Path(__file__).parent
REPORT_PATH = EVAL_DIR / "evaluation_report.md"
MULTI_REPORT_PATH = EVAL_DIR / "evaluation_report.md"
PREDICTIONS_A_PATH = EVAL_DIR / "predictions_strategy_a.csv"
PREDICTIONS_B_PATH = EVAL_DIR / "predictions_strategy_b.csv"

ALL_STRATEGIES = ["single", "two_step", "per_image", "few_shot", "self_consistency"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate claim verification strategies")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--delay", type=float, default=REQUEST_DELAY_SECONDS)
    parser.add_argument("--strategies", default="",
                        help="Comma-separated strategies (multi-strategy report mode)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only evaluate the first N sample rows")
    parser.add_argument("--skip-b", action="store_true",
                        help="(legacy) Only run Strategy A")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: GEMINI_API_KEY not set. Use --api-key or set the env var.")
        sys.exit(1)

    print(f"Model: {args.model}")
    print(f"Delay between calls: {args.delay}s")
    if args.limit:
        print(f"Row limit: {args.limit}")
    print()

    # --- Multi-strategy mode ---
    if args.strategies:
        strategy_list = [s.strip() for s in args.strategies.split(",") if s.strip()]
        invalid = [s for s in strategy_list if s not in ALL_STRATEGIES]
        if invalid:
            print(f"ERROR: unknown strategies {invalid}. Choices: {ALL_STRATEGIES}")
            sys.exit(1)

        results = run_strategies(
            strategy_list=strategy_list,
            api_key=args.api_key,
            model_name=args.model,
            delay=args.delay,
            limit=args.limit,
        )

        for strat in strategy_list:
            _save_predictions(
                results["predictions"][strat],
                EVAL_DIR / f"predictions_{strat}.csv",
            )
            _print_metrics(strat, results["metrics"][strat])

        generate_multi_report(results, MULTI_REPORT_PATH, model_name=args.model)
        print("\nEvaluation complete.")
        return

    # --- Legacy A/B mode ---
    if args.skip_b:
        print("=== Strategy A: Single Prompt ===")
        preds_a, gt, metrics_a, _ = run_strategy_on_sample(
            strategy="single",
            api_key=args.api_key,
            model_name=args.model,
            delay=args.delay,
            limit=args.limit,
        )
        _save_predictions(preds_a, PREDICTIONS_A_PATH)
        _print_metrics("Strategy A", metrics_a)
        comparison = {
            "strategy_a": metrics_a,
            "strategy_b": metrics_a,
            "predictions_a": preds_a,
            "predictions_b": preds_a,
            "ground_truth": gt,
        }
    else:
        comparison = compare_strategies(
            api_key=args.api_key,
            model_name=args.model,
            delay=args.delay,
        )
        _save_predictions(comparison["predictions_a"], PREDICTIONS_A_PATH)
        _save_predictions(comparison["predictions_b"], PREDICTIONS_B_PATH)
        _print_metrics("Strategy A (Single Prompt)", comparison["strategy_a"])
        _print_metrics("Strategy B (Two-Step)", comparison["strategy_b"])

    generate_report(comparison, REPORT_PATH, model_name=args.model)
    print("\nEvaluation complete.")


def _save_predictions(preds: list[dict], path: pathlib.Path):
    if not preds:
        print(f"  (no predictions to save for {path.name})")
        return
    df = pd.DataFrame(preds, columns=[c for c in OUTPUT_COLUMNS if c in preds[0]])
    df.to_csv(path, index=False)
    print(f"Saved predictions to {path}")


def _print_metrics(label: str, metrics: dict):
    print(f"\n--- {label} Metrics ---")
    key_order = ["claim_status", "issue_type", "object_part", "severity",
                 "evidence_standard_met", "valid_image", "risk_flags_jaccard",
                 "api_calls", "elapsed_seconds", "n"]
    for k in key_order:
        if k in metrics:
            v = metrics[k]
            if isinstance(v, float) and k not in ("elapsed_seconds", "api_calls"):
                print(f"  {k}: {v:.2%}")
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
