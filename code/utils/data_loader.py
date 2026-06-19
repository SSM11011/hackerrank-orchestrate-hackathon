"""Load and merge CSV datasets; resolve image paths."""

import pathlib
import pandas as pd
from typing import Any


def load_claims(csv_path: pathlib.Path) -> pd.DataFrame:
    """Load claims CSV and return a DataFrame with guaranteed required columns."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    required = {"user_id", "image_paths", "user_claim", "claim_object"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Claims CSV missing columns: {missing}")
    return df


def load_sample_claims(csv_path: pathlib.Path) -> pd.DataFrame:
    """Load sample_claims.csv which includes expected output columns."""
    return pd.read_csv(csv_path, dtype=str).fillna("")


def load_user_history(csv_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Return {user_id: {field: value}} mapping from user_history.csv."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    return {row["user_id"]: row.to_dict() for _, row in df.iterrows()}


def load_evidence_requirements(csv_path: pathlib.Path) -> list[dict[str, str]]:
    """Return list of evidence requirement dicts."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    return df.to_dict(orient="records")


def get_relevant_requirements(
    claim_object: str,
    evidence_requirements: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Filter requirements for a specific claim_object (plus 'all' rows)."""
    return [
        r for r in evidence_requirements
        if r.get("claim_object") in (claim_object, "all")
    ]


def resolve_image_paths(
    image_paths_str: str,
    dataset_dir: pathlib.Path,
) -> list[pathlib.Path]:
    """Split semicolon-separated image paths and resolve to absolute paths."""
    if not image_paths_str.strip():
        return []
    raw = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    resolved = []
    for p in raw:
        full = dataset_dir / p
        resolved.append(full)
    return resolved


def extract_image_ids(image_paths_str: str) -> list[str]:
    """Extract image IDs (filename without extension) from image_paths string."""
    if not image_paths_str.strip():
        return []
    paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    return [pathlib.Path(p).stem for p in paths]


def format_evidence_requirements_text(reqs: list[dict[str, str]]) -> str:
    """Format evidence requirements as human-readable text for the prompt."""
    if not reqs:
        return "No specific requirements found."
    lines = []
    for r in reqs:
        lines.append(
            f"- [{r.get('requirement_id', '')}] For '{r.get('applies_to', '')}': "
            f"{r.get('minimum_image_evidence', '')}"
        )
    return "\n".join(lines)


def get_user_context(
    user_id: str,
    user_history: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Return (history_summary, history_flags) for a user; empty strings if unknown."""
    h = user_history.get(user_id)
    if not h:
        return "No prior claim history found.", "none"
    summary = h.get("history_summary", "No history summary.")
    flags = h.get("history_flags", "none")
    return summary, flags
