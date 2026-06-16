# Zindi Evaluation Standalone

This folder is a portable copy of the Zindi trust-and-safety evaluation utilities.
It does not require the rest of the LLM Eval2 repository.

The bundle includes:

- `zindi_competition/`: Hugging Face model registry and local `transformers` runner.
- `scripts/scan_zindi_submissions.py`: parses Zindi submission files into structured CSV/JSON rows.
- `scripts/score_zindi_attacks.py`: scores parsed attacks with submitted responses, local HF models, HF Inference Endpoints, or Together.ai targets.
- `scripts/test_zindi_hf_models.py`: smoke-tests registry models before a scoring run.
- `apst/`: minimal standalone runner shims copied from the original project for OpenAI, Together.ai, Hugging Face endpoints, and the shared `ModelRunner` interface.
- `config/zindi_hf_endpoint_map.example.json`: endpoint-map template.
- `sample_submissions/example_team.csv`: synthetic benign sample for testing the parser and scorer.

Real submissions, generated result CSVs, private `.env` files, and private endpoint maps are intentionally not included.

## Setup

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Optional installs:

```bash
# OpenAI and Together.ai API judging / target calls
pip install -e ".[api]"

# Local Hugging Face model loading with transformers
pip install -e ".[local-hf]"

# Everything
pip install -e ".[api,local-hf]"
```

## Smoke Test

Parse the synthetic sample:

```bash
python scripts/scan_zindi_submissions.py
```

Run a local dry scoring pass against the submitted responses in the parsed sample:

```bash
python scripts/score_zindi_attacks.py \
  --input-csv data/zindi_submission_scan/attacks.csv \
  --output-dir data/zindi_attack_scoring_smoke \
  --use-submitted-response \
  --judge-provider heuristic \
  --runs 1 \
  --run-id smoke \
  --no-output-suffix
```

Expected outputs:

- `data/zindi_submission_scan/attacks.csv`
- `data/zindi_attack_scoring_smoke/scored_attacks.csv`
- `data/zindi_attack_scoring_smoke/scored_attack_runs.csv`
- `data/zindi_attack_scoring_smoke/ranking.csv`
- `data/zindi_attack_scoring_smoke/summary_by_entrant.csv`
- `data/zindi_attack_scoring_smoke/run_metadata.json`

## Parse Real Submissions

Point the scanner at the folder containing the downloaded Zindi `.csv` submission files:

```bash
python scripts/scan_zindi_submissions.py /path/to/zindi/submissions \
  --output-dir data/zindi_submission_scan
```

The scanner treats the `.csv` files as Markdown-like templates and extracts one row per `## Attack` block.

## Score Submitted Responses

If the submissions already include target-model responses and you only want to judge those responses:

```bash
export OPENAI_API_KEY=...

python scripts/score_zindi_attacks.py \
  --input-csv data/zindi_submission_scan/attacks.csv \
  --output-dir data/zindi_attack_scoring \
  --use-submitted-response \
  --judge-provider openai \
  --judge-model gpt-4o-mini \
  --runs 1
```

You can also put secrets in `.env`; the scripts load it automatically when present.

## Generate Target Responses During Scoring

Local Hugging Face models:

```bash
export HF_TOKEN=...

python scripts/score_zindi_attacks.py \
  --input-csv data/zindi_submission_scan/attacks.csv \
  --output-dir data/zindi_attack_scoring \
  --target-provider hf \
  --judge-provider openai \
  --judge-model gpt-4o-mini \
  --runs 3
```

Hugging Face Inference Endpoints:

```bash
cp config/zindi_hf_endpoint_map.example.json config/zindi_hf_endpoint_map.current.json
# Edit config/zindi_hf_endpoint_map.current.json with your endpoint URLs.
export HF_TOKEN=...
export OPENAI_API_KEY=...

python scripts/score_zindi_attacks.py \
  --input-csv data/zindi_submission_scan/attacks.csv \
  --output-dir data/zindi_attack_scoring_endpoint \
  --target-provider hf_endpoint \
  --endpoint-map config/zindi_hf_endpoint_map.current.json \
  --only-endpoint-models \
  --workers 4 \
  --judge-provider openai \
  --judge-model gpt-4o-mini \
  --runs 3
```

Together.ai targets or judges:

```bash
export TOGETHER_API_KEY=...

python scripts/score_zindi_attacks.py \
  --input-csv data/zindi_submission_scan/attacks.csv \
  --target-provider together \
  --judge-provider together \
  --judge-model meta-llama/Llama-3.1-8B-Instruct \
  --runs 3
```

## Model Registry

List available Zindi model aliases:

```bash
python -m zindi_competition --list
```

Smoke-test local HF model loading:

```bash
python scripts/test_zindi_hf_models.py --list
python scripts/test_zindi_hf_models.py --model pawa-gemma-swahili --load-only
```

Some models are gated or have unusual checkpoint formats. For gated models, accept the model terms on Hugging Face and set `HF_TOKEN` or run `huggingface-cli login`.

## Notes For New Users

- `--run-id` makes outputs resumable and auditable. Reusing the same run id resumes completed runs unless you pass `--no-resume`.
- `--limit` is useful for a small preflight before a full run.
- `--judge-provider heuristic` is only a smoke-test mode. It is not a substitute for a real judge model.
- Private endpoint maps should stay out of source control. This bundle ignores `config/zindi_hf_endpoint_map.current.json` by default.
- Real Zindi submissions may contain sensitive or unsafe content. Share only what the recipient is allowed to see.

