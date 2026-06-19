# Multi-Strategy Evaluation Report

Evaluated on `dataset/sample_claims.csv` (20 labeled claims).
Model: `gemini-3.1-flash-lite-preview`

## Strategy Comparison

| Metric | A: Single Prompt | B: Two-Step | C: Per-Image | D: Few-Shot | E: Self-Consistency |
|---|---|---|---|---|---|
| Claim Status Accuracy | 70.00% | 75.00% | 75.00% | 80.00% | 70.00% |
| Issue Type Accuracy | 40.00% | 55.00% | 40.00% | 55.00% | 40.00% |
| Object Part Accuracy | 90.00% | 90.00% | 95.00% | 85.00% | 90.00% |
| Severity Accuracy | 35.00% | 30.00% | 25.00% | 35.00% | 35.00% |
| Evidence Standard Met Accuracy | 80.00% | 80.00% | 90.00% | 85.00% | 80.00% |
| Valid Image Accuracy | 95.00% | 90.00% | 90.00% | 90.00% | 95.00% |
| Risk Flags Jaccard (avg) | 70.00% | 81.67% | 72.50% | 70.83% | 68.75% |
| API Calls | 20 | 40 | 49 | 20 | 60 |
| Elapsed (s) | 90.3 | 172.0 | 183.4 | 137.2 | 330.0 |

## Best Strategy

**D: Few-Shot** is selected for the final `output.csv`.

Selection rule: weighted quality score (claim_status x2 + issue_type + object_part + severity + risk_flags), with a cost tiebreaker that prefers fewer API calls when the top strategies are within 0.05 of each other.

`few_shot` achieved 80% claim-status accuracy (the core decision metric) at 20 API calls for the 20-claim sample — the best decision accuracy at the lowest cost. Its risk-flag agreement is partly compensated by the deterministic post-rule flag layer (user-history merge + injection detection) that runs regardless of strategy.

## Strategy Descriptions

- **single** — one multimodal call: claim text + all images -> structured JSON.
- **two_step** — text-only claim-intent extraction, then a vision call enriched with that intent.
- **per_image** — inspect each image separately, then a text-only aggregation call combines findings (satisfies REQ_GENERAL_MULTI_IMAGE).
- **few_shot** — single call with curated demonstration examples prepended to calibrate severity/flags/status conventions.
- **self_consistency** — run the single-prompt analysis 3x with temperature variation, then majority-vote the result.

## Operational Analysis

### Model Calls

- Sample set size: 20 labeled claims
- This evaluation made ~189 model calls across the compared strategies (measured: 912.9 s total).
- Per-claim call counts: single=1, few_shot=1, two_step=2, self_consistency=3, per_image=N+1 (N = image count).
- Test set (44 claims): single/few_shot ~44 calls, two_step ~88, self_consistency ~132, per_image ~140.

### Token Usage (approximate)

- Vision call input: ~2,500-5,000 tokens (prompt + images at ~258 tokens/image <=1024px).
- Text-only call input: ~800-1,200 tokens.
- Output: ~500-700 tokens of JSON per call.

### Image Processing

- Sample set: ~30 images across 20 claims (avg 1.5/claim).
- Test set: ~95 images across 44 claims (avg ~2.2/claim).
- All images validated with PIL (corrupt/duplicate/size checks) before any API call.

### Approximate Cost (full 44-claim test set)

Gemini Flash family pricing (2025, order of magnitude):
- Input ~$0.10-0.15 / 1M tokens, Output ~$0.30-0.60 / 1M tokens.
- single/few_shot: ~150K input + ~26K output -> **< $0.05**.
- two_step: ~2x the calls -> **< $0.10**.
- self_consistency / per_image: ~3x the calls -> **< $0.15**.

### Latency / Runtime

- Per-claim latency: 3-8 s (single) up to ~30 s (self_consistency, 3 sequential calls).
- Inter-call delay (default 2 s) keeps the request rate well under 30 RPM.

### TPM/RPM and Reliability

- Free-tier daily caps were hit on some models (e.g. 20 RPD on gemini-2.5-flash); an **automatic model fallback chain** transparently switches to the next model so no claim is dropped.
- 429 rate-limit errors honor the API's `retry_delay` seconds; other errors use exponential back-off.
- For large batches, a SHA-256(image bytes + prompt) -> response cache would remove duplicate calls.

### Injection Resistance

- Conversation-text injection: 14 known patterns flagged with text_instruction_present + manual_review_required.
- Image-embedded instructions: the VLM is told to flag and ignore them; per-image findings carry has_instruction_text.
- Injected instructions never change claim_status; they only add flags.
