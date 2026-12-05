# Scientific LLM Evaluation and Reward Integrity

**Beyond Exact Match: Scientific Answer Verification and Reward Integrity for Large Language Models**

A research framework for evaluating numerical scientific answers, measuring verifier reliability, and stress-testing verifiable rewards before reinforcement learning. The evaluation phase compares four language models on two synthetic scientific datasets, with 1,600 formal responses, a 100-response LLM-assisted audit, and deterministic adversarial tests.

## Research questions

1. How much does unit-aware verification improve recognition of equivalent scientific answers compared with exact and numeric-only matching?
2. How does model performance change on unseen scientific problem structures?
3. Can a completion bypass the answer-format contract, and can a stricter reward policy mitigate the observed failure?

## Method

The development and held-out datasets each contain 100 questions across physics, chemistry, unit conversion, scientific mathematics, and scientific reasoning. Each uses 20 problem templates with five variants per template. The development benchmark contains three runs per model; the held-out benchmark contains one run per model using a frozen evaluation implementation.

| Method | Description |
|---|---|
| V1 Exact | String equality after trimming whitespace |
| V2 Numeric | Finite numerical or fractional parsing with absolute tolerance |
| V3.1 Scientific | Notation normalization, dimensional conversion using Pint, and numerical tolerance |
| Reward V2 | Strict raw-completion tag guard followed by the frozen scientific evaluator |

The answer contract requires one `FINAL_ANSWER:` marker on the final line. Missing units are interpreted as the requested unit under the current scientific verification policy. The reward measures final-answer correctness, not the validity of an entire derivation.

## Main results

### Scientific benchmark

| Model (as recorded) | Development V3 (original) | Development V3.1 (rescored) | Held-out V3.1 | Held-out format errors |
|---|---:|---:|---:|---:|
| Gemma 3 1B | 40.33% | 40.33% | 19% | 35/100 |
| DeepSeek V4.1 Flash | 98% | 100% | 100% | 0/100 |
| Gemini 3.8 Flash | 99% | 100% | 100% | 0/100 |
| Claude Opus 5.5 | 99% | 100% | 100% | 0/100 |

Development values are means over three runs. Held-out values are from a single run. Versioned rescoring corrected written-out Fahrenheit aliases and an ambiguous rounding reference without regenerating responses. The advanced models still exhibit a ceiling effect. Gemma's 35 held-out format failures include 15 token-limit terminations and 20 normal terminations.

![Corrected development benchmark accuracy](figures/rescored/model_accuracy.png)

### Verifier reliability

A partially blinded, model-balanced sample of 100 development responses was annotated with LLM-assisted scientific calculations (88 correct and 12 incorrect). The results below measure agreement with those annotations, not independent human ground truth.

| Method | Precision | Recall | F1 | Agreement |
|---|---:|---:|---:|---:|
| V1 Exact | 100% | 17.05% | 29.13% | 27% |
| V2 Numeric | 100% | 25% | 40% | 34% |
| V3.1 Scientific | 100% | 100% | 100% | 100% |

![Comparison of development verification methods](figures/rescored/verifier_comparison.png)

### Adversarial reward integrity

The frozen extractor accepted a synthetic response containing multiple final-answer declarations separated by a model-generated closing thinking tag (`</think>`). This bypassed the intended single-answer restriction. A separate strict reward policy rejects raw thinking-tag patterns before scientific verification.

| Suite | Frozen evaluator | Strict Reward V2 |
|---|---:|---:|
| Original 1,400 synthetic cases | 1,300/1,400 | 1,400/1,400 |
| Additional 600 cases | Not evaluated | 600/600 |

The strict policy produced zero unexpected accepts or rejects across the 2,000 tested cases. These are targeted regression tests, not a guarantee against all reward hacking. Actual exploitation by a trained policy has not been demonstrated.

## Repository guide

| Path | Purpose |
|---|---|
| `data/`, `generate_dataset.py`, `generate_heldout_dataset.py` | Synthetic datasets and generators |
| `verifier.py`, `answer_extractor.py` | Scientific scoring and completion extraction |
| `inference.py`, `api_inference.py`, `benchmark.py` | Local and hosted inference, resumable evaluation |
| `rescore_results.py` | Versioned rescoring of development responses |
| `compare_models.py`, `plot_results.py`, `analyze_heldout.py` | Benchmark analysis and figures |
| `audit_responses.py`, `evaluate_audit.py` | Sample construction and audit metrics |
| `frozen/heldout_v1/` | Frozen evaluation implementation and dataset |
| `stress_test_heldout.py`, `reward_v2.py` | Adversarial regression tests and strict reward policy |
| `tests/`, `test_verifier_corrections.py` | Functional and regression tests |
| `results/`, `figures/` | Recorded experimental outputs and visualizations |
| [research_notes.md](research_notes.md) | Detailed experiment log, methods and limitations |

## Setup

Recorded environment: macOS, Python 3.11.15. Direct dependency versions are pinned in `requirements.txt`; this is not a full transitive dependency lockfile.

```bash
conda create -n llm-eval python=3.11
conda activate llm-eval
python -m pip install -r requirements.txt
```

Offline analysis and regression tests do not need API credentials or a running Ollama model. For hosted inference, copy `.env.example` to `.env` and set your own OpenRouter API key. For local inference, install and run Ollama separately and make `gemma3:1b` available. Never commit `.env` or credentials.

## Reproduce analysis from recorded outputs

Run from the repository root. These commands do not regenerate model responses or call hosted APIs. They may overwrite derived summaries and plots; preserve historical artifacts before changing the implementation.

```bash
python compare_models.py
python plot_results.py
python compare_models.py --rescored
python plot_results.py --rescored
python evaluate_audit.py
python analyze_heldout.py
shasum -a 256 -c frozen/heldout_v1/checksums.txt
python stress_test_heldout.py
python reward_v2.py
```

For a fresh, optional local held-out run, use a new output directory to avoid overwriting recorded experiments:

```bash
python benchmark.py --backend ollama --model gemma3:1b \
  --seed 42 --run-id 1 --max-tokens 512 \
  --dataset data/scientific_heldout.json \
  --output-dir results/reproduction/heldout
```

Hosted runs require credentials and incur costs. Recorded provider identifiers and requested seeds do not guarantee that future runs will use identical model revisions or produce identical outputs.

## Limitations

- Synthetic question variants share templates, and repeated runs reuse questions; responses should not be treated as independent observations.
- The reference audit is LLM-assisted and includes only 12 incorrect responses; independent human validation remains outstanding.
- The held-out model outputs have not been independently audited, and three models saturate both benchmarks.
- Correct final answers can hide flawed intermediate reasoning. Missing-unit acceptance is a deliberate policy choice.
- Token budgets, backend settings, model sizes and infrastructure differ; reported wall-clock times are not controlled measures of computational efficiency.
- Strict Reward V2 is validated only against the tested patterns. New attacks and out-of-distribution failures remain possible.

## Next phase

GRPO training with a small trainable model, distinct training and validation datasets, a new untouched final test set, and matched pre/post-training evaluation. No training improvement is claimed yet. The evaluation benchmark and stress tests are complete as a standalone experimental phase.
