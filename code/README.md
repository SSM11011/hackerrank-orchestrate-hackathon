# Damage Claim Verification System

Automated multi-modal evidence review for insurance damage claims using Google Gemini Vision.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=<your_key>
```

## Run main pipeline

```bash
cd code/
python main.py
```

Writes `output.csv` in the repository root.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--api-key KEY` | `$GEMINI_API_KEY` | Gemini API key |
| `--model MODEL` | `gemini-2.5-flash` | Gemini model name |
| `--strategy STRAT` | `single` | Inference strategy (see below) |
| `--input PATH` | `dataset/claims.csv` | Input CSV |
| `--output PATH` | `output.csv` | Output CSV |
| `--delay SECS` | `2.0` | Delay between API calls |

### Strategies

| Strategy | Calls/claim | Description |
|----------|-------------|-------------|
| `single` | 1 | One multimodal call: claim text + all images → structured JSON |
| `two_step` | 2 | Text-only claim-intent extraction, then a vision call enriched with the intent |
| `per_image` | N+1 | Inspect each image separately, then aggregate findings (satisfies `REQ_GENERAL_MULTI_IMAGE`) |
| `few_shot` | 1 | Single call with curated demonstration examples prepended to calibrate conventions |
| `self_consistency` | 3 | Run the single-prompt analysis 3× with temperature variation, then majority-vote |

## Run evaluation

Compare any set of strategies on `dataset/sample_claims.csv`:

```bash
cd code/
# Compare all five strategies on the full sample set
python evaluation/main.py --strategies single,two_step,per_image,few_shot,self_consistency

# Cheap verification run on just the first 3 rows
python evaluation/main.py --strategies single,few_shot --limit 3

# Legacy A/B comparison (single vs two_step)
python evaluation/main.py
```

Writes:
- `evaluation/evaluation_report.md` — the comparison report
- `evaluation/predictions_<strategy>.csv` — per-strategy predictions

| Flag | Description |
|------|-------------|
| `--strategies LIST` | Comma-separated strategies to compare |
| `--limit N` | Only evaluate the first N sample rows (saves API calls) |
| `--delay SECS` | Delay between API calls |
| `--skip-b` | (legacy) Only run Strategy A |

## Architecture

```
code/
├── config.py              # Allowed values, prompts, constants
├── main.py                # Pipeline entry point
├── requirements.txt
├── utils/
│   ├── data_loader.py     # CSV + image path loading
│   └── image_validator.py # Rule-based image sanity checks
├── agents/
│   └── vlm_reasoner.py    # Gemini multimodal API calls
├── engine/
│   ├── decision_rules.py  # Post-VLM deterministic overrides
│   └── severity_assigner.py # Risk flag merging + severity
└── evaluation/
    ├── main.py            # Evaluation entry point
    └── evaluator.py       # Metrics, strategy comparison, report
```

## Key Design Decisions

1. **Gemini as the sole VLM** — `gemini-2.5-flash` (with automatic fallback chain) handles both text and images.
2. **JSON mode** — uses `response_mime_type="application/json"` for reliable structured output.
3. **Post-VLM rule layer** — deterministic overrides for missing images, injection detection, and flag merging.
4. **Injection resistance** — both conversation text and image-embedded instructions are detected and flagged; the system decision is never changed by injected text.
5. **Five strategies** — single, two_step, per_image, few_shot, and self_consistency are all implemented and compared in evaluation.
6. **Automatic model fallback** — when a model's daily free-tier quota is exhausted, the system transparently switches to the next model in the chain so no claim is dropped.

### Final strategy choice

On the 20-claim sample set, **`few_shot`** gave the best `claim_status` accuracy (80%, the core
decision metric) at the lowest cost (1 call/claim), so it is used to produce the final `output.csv`.
`two_step` is a close runner-up with stronger risk-flag agreement; see
`evaluation/evaluation_report.md` for the full comparison.

Reproduce the final predictions with:

```bash
python main.py --strategy few_shot
```

## Environment Variables

- `GEMINI_API_KEY` — required, your Google AI Studio or Google Cloud API key

Never commit your API key. Use `.env` or shell environment only.
