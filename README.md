# Scientific LLM Evaluation and Reward Engineering

**Beyond Exact Match: Scientific Reward Verification, Reward Sparsity and Generalization in Large Language Models**

Christine Nyaga · PhD Candidate, Cornell University · Independent research project

[Read the research preprint (PDF)](research_report.pdf) | [LaTeX source](paper/) | [Research log](research_notes.md)

This project investigates scientific final-answer verification, reward integrity and reinforcement learning with verifiable rewards (RLVR). It develops a unit-aware evaluator, stress-tests its completion contract, and compares binary and graded rewards in matched Group Relative Policy Optimization (GRPO) experiments with Gemma 3 1B IT.

**Main finding:** graded rewards increased finite nonzero gradient steps from 31.5% to 57.5% and familiar-template accuracy from 41% to 51%, but the primary unseen-template comparison (16% vs. 19%) did not establish a generalization benefit.

![Controlled evaluation results](figures/controlled_grpo/figure_01_final_accuracy.png)

## Research contributions

- Deterministic numerical and dimensional answer verification using Pint, including tolerance-based comparison and explicit completion-boundary checks.
- 1,600 formal benchmark responses from four recorded model configurations, with a 100-response LLM-assisted reliability audit.
- Discovery of a synthetic closing-thinking-tag format bypass and a strict reward guard passing 2,000 targeted regression cases.
- Exploratory GRPO, magnitude-only reward and group-size diagnostics, followed by a matched binary-versus-graded reward study.
- 1,600 controlled training completions and 600 greedy evaluation responses, with all 2,200 scores reproduced from the frozen verifier and identical training-question sequences confirmed.
- Recoverable, remotely backed-up training checkpoints and portable figure-generation inputs.

## Results

### Scientific verification and reward integrity

The development and held-out evaluation datasets each contain 100 synthetic questions spanning 20 templates and five scientific domains. Development results are means of three runs; held-out results are one run per model. The historical benchmark is distinct from the later GRPO evaluation.

| Recorded model | Development V3 | Development V3.1 | Held-out V3.1 |
|---|---:|---:|---:|
| Gemma 3 1B (Ollama) | 40.33% | 40.33% | 19% |
| DeepSeek V4.1 Flash | 98% | 100% | 100% |
| Gemini 3.8 Flash | 99% | 100% | 100% |
| Claude Opus 5.5 | 99% | 100% | 100% |

V3.1 corrected written-out temperature aliases and a rounding-reference boundary without regenerating outputs. The hosted models saturate the benchmark; their recorded identifiers are not independently authenticated vendor revisions.

| Scoring method | Recall | Agreement with audit annotations |
|---|---:|---:|
| Exact match | 17.05% | 27% |
| Bare-number match | 25% | 34% |
| Scientific verifier | 100% | 100% |

The partially blinded audit contained 88 correct and 12 incorrect reference labels, generated with LLM assistance rather than independent human adjudication. A correct final answer does not certify the derivation. The strict guard corrected 100 unexpected accepts in the original 1,400-case adversarial suite and passed a further 600 cases. These results establish targeted regression behavior, not universal reward security.

### Controlled GRPO

| Metric | Base | Binary | Graded |
|---|---:|---:|---:|
| Validation accuracy (100 items) | 39% | 41% | 51% |
| Fresh-test accuracy (100 items) | 17% | 16% | 19% |
| Validation format errors | 3 | 5 | 5 |
| Fresh-test format errors | 4 | 8 | 6 |
| Training completions | N/A | 800 | 800 |
| Recorded training steps | N/A | 200 | 200 |
| Finite nonzero gradient steps | N/A | 63 | 115 |
| Mixed reward groups | N/A | 31.5% | 58% |
| Nonfinite gradient events | N/A | 0 | 1 |

Both arms used the same initial model revision, training seed, 200 distinct questions in identical order, four completions per question, LoRA rank 8, learning rate 2e-5 and strict evaluation policy. The training pool contained 1,000 items; only 200 were sampled in each controlled run. The graded reward awarded 0.50, 0.25 or 0.10 for numerically close, scientifically valid answers outside strict tolerance, using 1%, 5% and 10% relative-error thresholds with the original tolerance as a floor. Zero-reference answers receive no partial credit.

![Gradient availability](figures/controlled_grpo/figure_02_gradient_availability.png)

![Training dynamics](figures/controlled_grpo/figure_04_training_dynamics.png)

The primary comparison was graded versus binary on the fresh test: +3 percentage points, exact question-level McNemar p = 0.375 and template-level sign-flip p = 0.500. On validation the corresponding difference was +10 points (p = 0.012939 and 0.074219, respectively). The question-level nominal significance does not survive the template-level sensitivity analysis. These tests are exploratory and do not establish a reproducible training effect across seeds. One graded step had a NaN gradient; final weights and optimizer values were finite, and the scheduler state is consistent with a skipped update. The original stability criterion failed and this deviation is reported, not hidden.

## Repository guide

| Path | Purpose |
|---|---|
| `verifier.py`, `answer_extractor.py`, `reward_v2.py` | Scientific scoring, extraction and strict reward guard |
| `benchmark.py`, `inference.py`, `api_inference.py` | Local and hosted inference |
| `generate_dataset.py`, `generate_heldout_dataset.py`, `generate_grpo_dataset.py` | Deterministic synthetic dataset generation |
| `frozen/heldout_v1/` | Historical frozen evaluation implementation |
| `grpo_reproduction/` | Exact archived training/evaluation implementation and frozen protocol |
| `data/plot_inputs/controlled_grpo/` | Numerical figure inputs, including statistical summaries and anonymous reward sequences |
| `plot_controlled_grpo.py` | Recreate all five controlled-study figures |
| `export_grpo_plot_data.py` | Export plot inputs from the private evidence archive |
| `figures/controlled_grpo/` | PNG and vector PDF figures |
| `paper/` | Editable LaTeX preprint and compilation instructions |
| `research_notes.md` | Chronological experimental provenance |

## Reproduce the figures without a GPU

From the repository root, with Python 3.11 available:

```bash
conda create -n llm-eval python=3.11
conda activate llm-eval
python -m pip install -r requirements.txt
python plot_controlled_grpo.py
```

The controlled-study plotting script consumes the included numerical inputs and writes five PNG/PDF pairs. It requires no API credentials, model weights, GPU, or private checkpoints. It reproduces the plotted numerical results, not necessarily byte-identical PDF metadata across environments. The private evidence exporter is optional and requires the original archive; it is not needed to reproduce the plots.

## Historical evaluation and GRPO reproduction

For the original verifier regression checks, use the frozen implementation and the scripts documented in the research log. Original benchmark-analysis scripts require recorded response files under `results/`; these are not bundled in the new portable plotting inputs.

The GRPO archive preserves the executed source rather than pretending that a local CPU run reproduces training. The original scripts expect a `Scientific_GRPO_Research` directory under their Colab or Kaggle runtime paths. See [GRPO reproduction notes](grpo_reproduction/README.md) for the runtime layout, dependencies, secrets and checkpoint requirements. No training is necessary to regenerate the figures.

## Limitations and data availability

- Synthetic variants are correlated; one training seed per arm limits generalization of the experimental comparison. The fresh split has 10 unseen topic names, not proof of complete conceptual independence.
- Automated score reproducibility is not independent reference correctness or human validation. Missing units are interpreted as requested units under the declared policy.
- One nonfinite graded gradient, checkpoint interruptions and unverified bit-for-bit resume equivalence qualify the matched design.
- Graded numerical proximity is an outcome reward, not process supervision. Higher gradient availability alone does not establish improved reasoning.
- Raw model completions, full model checkpoints and credentials are not part of the intended release. Redistribution permissions and historical Git contents should be reviewed before making the repository public.

## Author and citation

Christine Nyaga. *Beyond Exact Match: Scientific Reward Verification, Reward Sparsity and Generalization in Large Language Models*. Independent research preprint, December 2026. Not peer reviewed.

The research is an independent project; the findings and conclusions do not represent an official position of Cornell University. No university endorsement is implied.
