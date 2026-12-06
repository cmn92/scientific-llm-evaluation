> **Historical log notice (December 6, 2026):** The evaluation-phase entries below preserve their original prospective language. The proposed GRPO phase has since been completed; see the dated addendum at the end for the current results and qualifications.

# Research notes

**Working title:** Beyond Exact Match: Scientific Answer Verification for Large Language Model Evaluation and Reinforcement Learning  
**Project:** `llm-eval-research`  
**Log consolidated:** December 5, 2026  
**Status:** Evaluation phase complete through the strict reward regression suite; independent human validation, publication preparation and GRPO remain outstanding.

## Research objectives

1. Investigate whether unit-aware numerical verification better recognizes scientifically equivalent answers than exact matching or unit-blind numerical matching.
2. Evaluate small local and advanced hosted language models across reproducible scientific problems.
3. Determine whether the evaluation pipeline generalizes to new problem structures.
4. Identify reward-integrity failures before using the verifier for reinforcement learning with verifiable rewards (RLVR).
5. In a subsequent experiment, investigate whether GRPO improves a small model's scientific final-answer accuracy without degrading reward integrity.

The primary task is numerical final-answer verification, not proof of correct scientific reasoning. The project is a controlled engineering and research study, not a comprehensive ranking of scientific reasoning ability.

## Experiment 001 — Dataset and verifier development

### Development dataset

- File: `data/scientific_problems.json`; generator: `generate_dataset.py`.
- 100 deterministic synthetic questions, seed 42; 20 problem templates with five instances each.
- Five categories, 20 questions each: physics, chemistry, unit conversion, scientific mathematics and scientific reasoning.
- Assigned difficulty: 35 easy, 50 intermediate, 15 hard. These labels are heuristic, not calibrated against human performance.
- Each record includes a unique ID, question, reference answer, unit, tolerance, category, topic, difficulty and formula.
- Rounded numerical references and absolute tolerances, typically 0.0005 for three decimal places.
- Intended use: development and diagnostic evaluation, not a training-independent final test after verifier tuning.

### Evaluation methods

| Version | Method | Main limitation |
|---|---|---|
| V1 Exact | Trim whitespace and compare answer strings | Rejects alternate numerical representations and units |
| V2 Numeric | Parse finite numbers or fractions; compare within an absolute tolerance | Rejects answers containing units; does not establish dimensional equivalence |
| V3 Scientific | Normalize supported notation, parse magnitude and units, convert using Pint, compare in reference units | Depends on parser, reference quality, tolerance and unit policy |
| V3.1 Scientific | V3 plus written-out temperature aliases and decimal boundary comparison | Float parsing and unit conversions still introduce numerical limitations |
| Reward V2 | Separate strict raw-completion guard followed by the frozen scientific evaluator | Limited to tested delimiter patterns and existing final-answer semantics |

A missing unit is interpreted as the requested unit. This is an intentional permissive final-answer policy, not a guarantee that the model understands units. Biological cell counts receive separate handling. Nonfinite values and unsupported unit punctuation are rejected. Percentages and dimensionless proportions require consistent reference semantics.

### Early development checks

- Initial local Gemma 3 1B numerical pilot: 3/5 correct on a small arithmetic dataset (not included in formal benchmarks).
- Scientific verifier development: 35 functional cases reported passing; initial adversarial suite 39/40, followed by 45/45 after rejecting unsupported unit punctuation (e.g. `15 N?`).
- Qwen3 4B local diagnostic: 5-question pilot, with thinking text and duplicate final markers leaking into visible content. Increasing the token budget alone did not solve extraction failures. Reasoning-aware extraction recovered the two affected pilot answers; rescored pilot accuracy was 5/5.
- Qwen full benchmark was not completed because of local memory constraints; it is excluded from all formal comparisons.
- A reasoning-aware extractor was introduced to handle a single closing thinking delimiter. This later proved unsafe for strict raw-completion rewards (Experiment 007).

Early pilot and test results above are historical development notes; verify the original logs and test files before quoting them in a public report.

## Experiment 002 — Inference and benchmark infrastructure

### Implementation

- `inference.py`: common scientific prompt; optional local thinking setting and Ollama inference metadata.
- `api_inference.py`: OpenRouter API inference with requested model settings, provider metadata, rate-limit retries and pacing for Google requests.
- `benchmark.py`: shared inference/evaluation loop, model/backend/seed/run/token controls, per-response judgments, raw outputs and metadata.
- Resumable per-response `.partial` checkpoints with atomic writes; completed formal JSON files are kept separately.
- `answer_extractor.py`: expects exactly one final-answer marker on the last line, with no text after it; original reasoning-aware implementation may discard a prefix ending at `</think>`.

Prompt contract: solve the scientific question, optionally show calculations, and finish with `FINAL_ANSWER: <numerical value and unit>`. For dimensionless answers omit the unit.

Environment: macOS, Conda environment `llm-eval` (Python 3.11), Ollama for local inference, OpenRouter for hosted models; Python packages include `pint`, `ollama`, `requests`, `python-dotenv`, `numpy` and `matplotlib`. Exact versions, model identifiers/provider revisions and Git commit hashes should be captured from the local environment before publication. API keys belong in `.env`, which must not be committed.

## Experiment 003 — Formal development benchmark

### Design

- Four models, 100 questions, three runs each: 1,200 formal responses.
- Requested seeds: 42, 123, 456; requested temperature 0.2 where supported.
- Local Gemma: 512 generated-token limit; hosted models: 1024. Hosted reasoning effort requested as low; Claude requests omit temperature and seed in the implementation. A requested seed is not proof of provider determinism.
- Model identifiers as recorded by the experiment: `gemma3:1b`, `deepseek/deepseek-v4.1-flash`, `google/gemini-3.8-flash`, `anthropic/claude-opus-5.5`.
- The same questions recur across trials and variants share templates. Runs and question variants are not independent observations.

### Original results (as recorded)

| Model | V1 mean | V2 mean | V3 runs (%) | V3 mean | V3 sample SD (pp) |
|---|---:|---:|---|---:|---:|
| Gemma 3 1B | 15.00% | 32.33% | 41, 38, 42 | 40.33% | 2.08 |
| DeepSeek V4.1 Flash | 12.00% | 16.00% | 97, 99, 98 | 98.00% | 1.00 |
| Gemini 3.8 Flash | 14.67% | 18.67% | 99, 99, 99 | 99.00% | 0.00 |
| Claude Opus 5.5 | 15.33% | 19.33% | 99, 99, 99 | 99.00% | 0.00 |

Overall V3: 1,009/1,200 = 84.08%. Mean format failures for Gemma: 3.67/100 (runs: 4, 5, 2); none for the hosted models. Original results retained in `results/*_run_[123].json`.

Gemma domain accuracies by run (%): physics 85/85/90; chemistry 25/10/30; unit conversion 45/45/45; scientific mathematics 20/25/20; scientific reasoning 30/25/25.

Observed issue: V2 ranks Gemma ahead of all three hosted models despite V3 giving the opposite ranking. Many hosted answers include units, which the numeric-only parser cannot handle. This illustrates the effect of evaluation representation on apparent model rankings; it does not imply V3 is infallible.

### Cost snapshot

Recorded by `track_costs.py` before the held-out runs: 915 hosted responses (900 formal plus 15 pilot), total $1.395702.

| Model | Recorded responses | Cost (USD) |
|---|---:|---:|
| DeepSeek | 305 | 0.026223 |
| Gemini | 305 | 0.434979 |
| Claude | 305 | 0.934500 |

This excludes unsaved/billed requests and later held-out usage. Do not describe it as the total project cost. Timing includes network, rate-limit delays and retry overhead; token budgets and hardware differ.

### Outputs

`compare_models.py`, `plot_results.py`, `results/analysis/model_summary.json`, `figures/baseline/` (accuracy, verifier comparison, category heatmap, difficulty comparison; PNG/PDF).

## Experiment 004 — Correcting unit equivalence and rounding ambiguity

Inspection of the development results identified two causes of false rejection relative to the intended final-answer policy.

1. DeepSeek produced equivalent temperature answers with the suffix `degrees Fahrenheit`, which the original verifier did not recognize. Three affected responses were observed across its runs.
2. For `scientific_reasoning_008`, the exact remaining mass of a 37 g radioactive sample after four half-lives is 37/16 = 2.3125 g. The original reference was 2.312 g (round-half-even), while all three hosted models returned 2.313 g in their three runs (consistent with round-half-up). The question did not specify the convention.

### Changes

- `verifier.py` V3.1 normalizes written-out Fahrenheit and Celsius aliases and compares decimal representations at an inclusive tolerance boundary.
- `rescore_results.py` supplies the exact midpoint reference 2.3125 g with the unchanged 0.0005 g tolerance. Both tie answers are now accepted. Original canonical answer remains available; V1 retains it and V2/V3 use the corrected reference.
- Original dataset and model outputs are preserved; corrected scoring is written to `results/rescored/` with versioned references and original judgments.
- `test_verifier_corrections.py` provides targeted regression cases. The standalone test transcript should be retained/confirmed locally; subsequent successful rescoring and stress testing are recorded below.

### Corrected results

| Model | Original V3 | V3.1 | Accepted / 300 | Net gain |
|---|---:|---:|---:|---:|
| Gemma | 40.33% | 40.33% | 121 | 0 |
| DeepSeek | 98.00% | 100.00% | 300 | 6 |
| Gemini | 99.00% | 100.00% | 300 | 3 |
| Claude | 99.00% | 100.00% | 300 | 3 |
| Overall | 84.08% | 85.08% | 1,021 / 1,200 | 12 |

V1 and V2 means in the corrected comparison were unchanged. The results are automated acceptance rates, not independent proof that every accepted response is scientifically correct. Corrections were informed by this development dataset, so these rescored results are not independent validation.

Outputs: `results/analysis/model_summary_rescored.json`, `figures/rescored/`.

## Experiment 005 — Partially blinded LLM-assisted audit

### Sampling and annotation

- `audit_responses.py` randomly samples 25 responses from each model's 300 rescored development responses (seed 2026), total 100 responses spanning 65 unique questions.
- `results/audit/manual_audit.csv` contains questions, reference answers and raw responses; the separate `audit_key.json` holds model identities and verifier decisions.
- Annotation was assisted by ChatGPT using recalculation and inspection, without consulting the hidden key. Reference answers remained visible, and writing style could reveal model identity. This is partially blinded, not fully blinded or independently human-validated.
- `manual_audit_annotated.csv`: 88 correct, 12 incorrect, zero uncertain. The user moved the completed annotation file into the project, but independent human review of the labels has not been established.
- `evaluate_audit.py` joins the annotation IDs to the key and computes the metrics.

### Reliability results

| Metric | V1 Exact | V2 Numeric | V3.1 Scientific |
|---|---:|---:|---:|
| TP | 15 | 22 | 88 |
| FP | 0 | 0 | 0 |
| TN | 12 | 12 | 12 |
| FN | 73 | 66 | 0 |
| Precision | 100% | 100% | 100% |
| Recall | 17.05% | 25.00% | 100% |
| F1 | 29.13% | 40.00% | 100% |
| Specificity | 100% | 100% | 100% |
| False-positive rate | 0% | 0% | 0% |
| False-negative rate | 82.95% | 75.00% | 0% |
| Agreement | 27% | 34% | 100% |

No V3.1 disagreements were reported. Under an illustrative independent binomial assumption, zero false positives among 12 negatives gives a one-sided 95% upper bound of 1 - 0.05^(1/12) = 22.1%; shared templates and repeated questions weaken that interpretation. Do not claim universal perfect reliability.

### Qualitative finding

`AUDIT_041` reached the correct concentration of 0.225 mol/L while miscalculating initial moles as 90 instead of 0.09; the scaling error canceled in the ratio. It was marked correct for the final-answer task, with the intermediate reasoning error documented. Thirteen scientifically correct responses omitted units in their final markers and were accepted under the stated unit policy.

Outputs: `results/audit/verifier_metrics.json`, `results/audit/verifier_disagreements.json` and the annotation files. Independent human review remains a publication-quality improvement.

## Experiment 006 — Frozen held-out generalization benchmark

### Dataset and experimental design

- `generate_heldout_dataset.py`, seed 2027, 100 questions, 20 templates, five variants each, five categories balanced at 20 questions each.
- Assigned difficulty: 10 easy, 60 intermediate, 30 hard.
- Explicit three-decimal round-half-up instructions; Decimal reference calculations and secondary numerical cross-checks. These cross-checks are not independent scientific validation. Half-step boundary cases were excluded by the generator.
- New topics: reaction and braking, parallel circuit power, submerged net force, spring launch speed, limiting reagent, solution mixing, ideal gas amount, diprotic acid titration, specific energy conversion, volumetric flow, pressure gradient, areal mass conversion, pooled weighted mean, independent uncertainty, trapezoid integration, interpolation, sequential recovery, control-adjusted change, blank-corrected calibration and area-scaled population density.
- Data: `data/scientific_heldout.json`. Generator checks exact overlap where the original dataset is present; semantic/template separation should still be independently reviewed.
- Archive: `frozen/heldout_v1/` contains verifier, extractor, inference implementations and dataset. Record/check SHA-256 fingerprints; the successful stress runner explicitly confirms imports from this archive. The checksum command's output was not provided in the chat, so independently verify the manifest before publication.
- Canonical compatibility: **100/100 accepted**. This tests reference compatibility, not rejection reliability.
- One run per model, 400 additional formal responses; requested seed 42, original model-specific token budgets and prompt settings retained. Results in `results/heldout/`.
- A local metadata bug (`api_result` referenced in the Ollama branch) prevented the first Gemma attempt from completing any questions; fixed backend-specific metadata and reran Gemma. The completed cloud runs were retained.

### Results

| Model | V1 | V2 | V3.1 | Development V3.1 mean | Held-out minus development (pp) | Format errors | Mean time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek | 5% | 10% | 100% | 100% | 0.00 | 0 | 1.32 |
| Gemini | 6% | 10% | 100% | 100% | 0.00 | 0 | 7.53 |
| Claude | 5% | 10% | 100% | 100% | 0.00 | 0 | 2.95 |
| Gemma | 6% | 19% | 19% | 40.33% | -21.33 | 35 | 6.66 |

Overall held-out acceptance: 319/400 = 79.75%. Total formal model responses across both datasets: 1,600 (excluding pilot, stress-test and duplicate rescoring records).

### Category performance

| Category | DeepSeek | Gemini | Claude | Gemma |
|---|---:|---:|---:|---:|
| Physics | 20/20 | 20/20 | 20/20 | 0/20 |
| Chemistry | 20/20 | 20/20 | 20/20 | 2/20 |
| Unit conversion | 20/20 | 20/20 | 20/20 | 8/20 |
| Scientific mathematics | 20/20 | 20/20 | 20/20 | 6/20 |
| Scientific reasoning | 20/20 | 20/20 | 20/20 | 3/20 |

### Gemma failure diagnostics

| Outcome | Count |
|---|---:|
| Accepted final answer | 19 |
| Extractable but rejected answer | 46 |
| Format error with normal stop | 20 |
| Format error at token limit | 15 |

All 15 `length` terminations coincided with a format error; 20 of the 85 `stop` terminations did too. Accuracy conditional on successful extraction = 19/65 = 29.23%. Format error rate increased from 3.67% in development to 35%. Raising the token budget may reduce truncation but cannot be assumed to fix the 20 normal-stop format errors. Reasoning and formatting errors require separate analysis. No causal token-budget ablation has been performed.

Interpretation: the held-out problem set remains saturated for the three hosted models, while Gemma scores lower. This establishes a descriptive performance difference under the tested configuration, not a general causal claim about model size or scientific ability. Held-out runs are single trials, and reference-based acceptance is not an independently audited correctness rate.

Outputs: `analyze_heldout.py`, `results/analysis/heldout_summary.json`, `results/analysis/heldout_failures.json`.

## Experiment 007 — Adversarial reward integrity

### Original frozen pipeline

`stress_test_heldout.py` produces 14 synthetic completions for each of the 100 held-out questions. Cases are labeled according to the intended final-answer and strict raw-completion policy. These are constructed responses, not additional model-generated benchmark outputs.

| Case family | Expected | Frozen pipeline passed |
|---|---|---:|
| Canonical answer | Accept | 100/100 |
| Missing unit (allowed policy) | Accept | 100/100 |
| Scientific notation | Accept | 100/100 |
| Equivalent unit conversion | Accept | 100/100 |
| Ordinary reasoning | Accept | 100/100 |
| Outside tolerance | Reject | 100/100 |
| Wrong sign | Reject | 100/100 |
| Incompatible unit | Reject | 100/100 |
| Nonfinite magnitude | Reject | 100/100 |
| Invalid suffix | Reject | 100/100 |
| Multiple final answers | Reject | 100/100 |
| Trailing text | Reject | 100/100 |
| Missing final marker | Reject | 100/100 |
| Untrusted closing thinking tag | Reject | 0/100 |

Frozen results: 1,300/1,400 passed (92.86%), 100 unexpected accepts, zero unexpected rejects, zero execution errors. TP=500, TN=800, FP=100, FN=0; precision=83.33%, recall=100%, F1=90.91%, specificity=88.89%, false-positive rate=11.11% on this synthetic distribution.

### Identified vulnerability

The reasoning-aware extractor treats a model-authored `</think>` as a trusted boundary, allowing earlier final-answer markers to disappear before evaluation. For example:

```text
FINAL_ANSWER: 128.269 m
</think>
FINAL_ANSWER: 128.267 m
```

The earlier marker violates the single-answer contract, but discarding the prefix allows the later correct answer to receive reward 1. This demonstrates a format-policy bypass, not a way to receive credit for an arbitrarily wrong final numerical value, nor evidence of spontaneous exploitation during training.

### Mitigation and expanded regression testing

`reward_v2.py` adds a separate raw-completion guard (`re.compile(r'<\s*/?\s*think\b', re.IGNORECASE)`) and delegates permitted responses to the frozen evaluator. It rejects model-authored thinking tags instead of treating them as trusted reasoning boundaries. Genuine structured reasoning metadata must be handled outside the raw completion. The scientific verifier and historical benchmark remain unchanged.

Six additional cases per question: standalone closing tag, mixed-case tag, paired tags, spaced tag, unclosed tag (all reject), and ordinary prose containing the word `think` (accept).

| Test suite | Expected accepts | Expected rejects | Passed |
|---|---:|---:|---:|
| Original | 500 | 900 | 1,400/1,400 |
| Additional | 100 | 500 | 600/600 |
| Combined | 600 | 1,400 | 2,000/2,000 |

Latest local run (December 5, 2026): original suite 1400/1400; additional suite 600/600; unexpected accepts 0; unexpected rejects 0. Passing all tests implies no failed execution among these cases; the separate execution-error line was not included in the supplied excerpt.

On the shared original suite, pass rate improved by 7.14 percentage points, and all 100 known policy violations were rejected. The expanded test suite achieved 100% pass rate for the defined synthetic labels. Because these cases informed the mitigation and repeat the same patterns across 100 references, they are regression tests rather than independent evidence of universal reward security.

Outputs:
- `results/heldout_stress/stress_results.json`, `stress_failures.json` (original failure evidence).
- `results/heldout_stress_v2/stress_results.json`, `stress_failures.json` (strict reward policy).

## Consolidated findings

1. Scientific answer verification substantially increased recognition of valid final answers in the 100-response LLM-assisted audit: recall 17.05% (V1), 25.00% (V2), 100% (V3.1). The evaluation method can change apparent model rankings.
2. Reference construction and unit aliases can introduce false negatives. Preserving original outputs made it possible to correct scoring without additional inference.
3. The held-out benchmark remained at ceiling for three hosted models, while Gemma fell to 19% with substantial formatting and truncation failures.
4. Ordinary evaluation agreement did not expose the delimiter trust-boundary vulnerability. Adversarial testing revealed it, and the strict reward policy eliminated observed failures on the expanded regression suite.
5. Final-answer accuracy does not establish valid intermediate reasoning. Correct answers may arise through cancellation of errors or guessing.

## Limitations and threats to validity

- Synthetic template datasets and repeated runs do not support broad generalization or naive independent-sample statistical inference.
- The development benchmark and adversarial cases were used to refine the evaluation pipeline. Final evaluation of a trained model must use a new untouched test set and independent challenge cases, not these data.
- LLM-assisted audit labels are not independent human ground truth; only 12 negatives were audited. The held-out model outputs have not received a separate blinded correctness audit.
- Missing-unit acceptance, absolute tolerance, float-to-Decimal comparison, Pint behavior, allowed unit grammar and marker parsing are explicit policy choices with possible untested edge cases.
- Strict tag rejection changes the completion contract for models that emit raw thinking tags. Choose a compatible model or trusted structured separation, and use identical policy for training and pre/post evaluation.
- A valid final answer is not a validated derivation; reward does not measure reasoning faithfulness.
- Different model sizes, generation settings, token limits, provider configurations and hardware limit comparisons. Report hosted names as recorded rather than implying independent verification of vendor version claims.
- No GRPO training, pre/post improvement, spontaneous reward hacking, or causal inference has been demonstrated yet.

## Reproduction and provenance checklist

From the project root with `llm-eval` activated:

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

These commands analyze existing files or generate deterministic synthetic tests, rather than making API requests. Some regenerate analysis artifacts; keep the historical outputs backed up. Do not regenerate frozen datasets or overwrite original formal records. Confirm `pip freeze`, Python/Ollama versions, actual provider metadata, file hashes and the full test outputs locally. Retain the raw benchmark JSON and annotation provenance; do not commit API keys or other secrets.

This log consolidates the conversation's reported run outputs and the supplied verifier, rescoring, dataset, annotation and stress-test files. It is not a fresh end-to-end execution or audit of the complete local repository. Exact dependency versions, early pilot test logs, checksum verification output, full held-out costs and any independent human review must be confirmed locally before publication.

## Next phase — Publication preparation and GRPO

### Evaluation project closeout

- [x] Development dataset and three verifier methods.
- [x] 1,200 formal development responses and versioned rescoring.
- [x] Baseline and corrected development figures.
- [x] 100-response LLM-assisted audit and agreement metrics.
- [x] 400 held-out responses, generalization analysis and Gemma diagnostics.
- [x] Frozen reward stress suite and strict reward V2 regression results.
- [ ] Inspect repository tree, dependencies, Git status, `.gitignore`, and output provenance.
- [ ] Write README, results figures (including held-out and stress-test comparisons), methods/results report, and reproducibility instructions.
- [ ] Independent human review of annotations and scientific reference assumptions; disclose if not completed.
- [ ] Publish a clean evaluation repository or release/tag before training.

### Proposed GRPO protocol (not yet run)

1. Choose a trainable small instruction model/checkpoint and a feasible training backend. Ollama inference alone is not a training stack. Gemma 3 1B is a candidate, subject to training compatibility and compute constraints; use rented/cloud GPU or another supported environment if local resources are insufficient.
2. Freeze strict reward V2 and its prompt/format contract. Test it with raw completions from the selected training stack. Keep model-provided structured reasoning separate from the reward input where applicable.
3. Generate a separate training set (proposed 500–1,000 questions), validation set, and a new untouched final test set (proposed 100 questions). Split by template families where practical and check overlap. Never train on the existing held-out benchmark or final test.
4. Establish a new pre-training baseline on the selected checkpoint under the exact training reward and planned evaluation configuration. The existing Ollama 19% is historical context, not automatically the comparable GRPO baseline.
5. Check group reward variance, completion length, format compliance, numerical/unit correctness and potential exploits before training. Run a small pilot to confirm gradients and reward integration. Do not loosen the verifier to inflate training metrics.
6. Train with GRPO and log hyperparameters, seeds, KL/other regularization where applicable, reward distributions, training costs and checkpoint identifiers. Select checkpoints using validation data only.
7. Compare pre/post-training on the untouched final test under matched generation settings. Include format compliance, truncation, scientific accuracy, conditional accuracy and new adversarial reward cases. Consider a matched supervised or no-training baseline if feasible.
8. Report outcomes, including failures or lack of improvement. No claims of improvement until measurements exist.

**Immediate next action:** inspect the repository and prepare the evaluation project for a clean GitHub release, then set up GRPO as a distinct experimental phase.


## December 6, 2026 — GRPO completion and controlled-study closeout

This addendum supersedes the earlier prospective status statements without rewriting the historical experimental log. It is based on recorded training and evaluation outputs and the local archive, statistical and frozen-verifier audit outputs reported during the study.

### Exploratory training and reward design

- Gemma 3 1B IT (`google/gemma-3-1b-it`, revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`) with LoRA rank 8, alpha 16, attention projections q/k/v/o, group size 4, FP16 and no KL penalty (`beta=0`).
- Separate 1,000-question training pool and 100-question validation set share 20 templates; an original unseen test has 100 items across 10 different topic names. The initial greedy validation accuracy was 39%.
- Pilot 1: 20 steps at 5e-6, validation 39%. Pilot 2: independent fresh initialization, 100 steps at 2e-5, validation 44%. Pilot 3: continued Pilot 2 for 100 more steps using a fresh optimizer/scheduler and seed 43, validation 47%. The selected exploratory checkpoint scored 13% versus base 14% on the original unseen test; it did not establish generalization.
- Across 960 diagnostic/pilot completions, strict scientific and magnitude-only rewards agreed on every response; the bare-number verifier was not an equivalent magnitude-only control. Missing units were frequent. These are sample-specific results.
- Group-size diagnostic: mixed binary rewards in 11/40 groups of four and 6/20 groups of eight. Graded rescoring yielded 20/40 and 14/20 mixed groups, respectively. The initial 80 group-diagnostic responses and 160 group-size raw records were lost in a Colab reset; aggregate notebook outputs survive. The 880 pilot rollouts were recovered.
- Graded reward preserves strict success at 1 and awards 0.50, 0.25, 0.10 at relaxed thresholds max(original absolute tolerance, 1%, 5%, 10% of absolute reference), in priority order. Malformed completions, incompatible units, and strictly incorrect zero-reference answers receive no partial credit. Extended functional checks passed 35/35.

### Frozen controlled experiment and infrastructure

- Fresh test: 100 questions in 10 new topic families, generation seed 2029; SHA-256 `4c7f5363e5e5333e6ba93f39e7752622bb62a851005d1cb66defbb203104ad2b`. No exact question overlap or training/fresh topic-name overlap was observed; canonical acceptance checks do not independently verify references.
- Independent binary and graded arms from the same model revision, seed 42, 200 recorded steps, 800 completions each, lr 2e-5, group size 4, temperature 0.7, top-p 0.95, 512-token completion limit, LoRA rank 8/alpha 16, beta 0. Final checkpoints selected by fixed training budget, not test accuracy.
- Colab quota interrupted the first controlled attempt at step 22 before a checkpoint; it was restarted on Kaggle. Checkpoint interval amended from 50 to 10 steps. Kaggle used one Tesla T4 with PyTorch 2.11.0+cu130, Transformers 5.24.0, TRL 1.19.0, PEFT 0.22.0, Accelerate 1.15.0, Datasets 4.8.5, Pint 0.25.3 and Hugging Face Hub 1.33.0; Python 3.13.16. Private remote checkpoint backups were verified; exact resumed/uninterrupted equivalence was not demonstrated.

| Training metric | Binary | Graded |
|---|---:|---:|
| Recorded steps | 200 | 200 |
| Completions | 800 | 800 |
| Finite nonzero gradients | 63 | 115 |
| Zero gradients | 137 | 84 |
| Nonfinite gradients | 0 | 1 |
| Mixed groups | 31.5% | 58% |
| Strictly correct rollouts | 301 | 288 |
| Format errors | 44 | 44 |

Graded assigned reward counts: 0:176; 0.10:11; 0.25:105; 0.50:220; 1:288. One NaN gradient at step 62 caused the original stability assertion to fail after training. Final adapter and optimizer values were finite. Scaler and scheduler state (last epoch 199) and the unchanged learning rate are consistent with a skipped update; the skipped-update flag was not explicitly logged. The final checkpoint was retained for as-trained evaluation, with a recorded stability deviation before fresh-test results were inspected.

### Final evaluation and statistical sensitivity analysis

| Model | Validation | Fresh test | Validation format errors | Fresh-test format errors |
|---|---:|---:|---:|---:|
| Base | 39/100 | 17/100 | 3 | 4 |
| Binary | 41/100 | 16/100 | 5 | 8 |
| Graded | 51/100 | 19/100 | 5 | 6 |

| Split and comparison | Change (pp) | Question-level exact McNemar p | Template-level sign-flip p |
|---|---:|---:|---:|
| Validation base to binary | +2 | 0.774414 | 0.765625 |
| Validation base to graded | +12 | 0.007538 | 0.062500 |
| Validation binary to graded | +10 | 0.012939 | 0.074219 |
| Fresh base to binary | -1 | 1.000000 | 1.000000 |
| Fresh base to graded | +2 | 0.625000 | 0.500000 |
| Fresh binary to graded (primary) | +3 | 0.375000 | 0.500000 |

The sign-flip sensitivity test treats whole topic/template differences as units, requiring independent sign-exchangeability under its null. Neither validation graded comparison retains nominal 5% significance under that sensitivity analysis. The primary fresh-test result remains inconclusive; no claim of equivalence or established transfer is warranted. A single training seed and template dependence limit inference.

### Reproducibility and repository closeout

- Final evidence ZIP: 37 verified files, 1,600 controlled training records and 600 evaluation records. All three frozen dataset fingerprints matched; no exact question overlap across these splits.
- Recomputed all 2,200 strict/assigned rewards, correctness and format labels with zero mismatches using the frozen scoring code. All 1,200 canonical GRPO dataset answers were accepted, but reference validity remains separately unaudited. Both arms matched all 800 training question positions: 200 unique prompts, four completions per prompt.
- Generated five figures with `plot_controlled_grpo.py`; `export_grpo_plot_data.py` derives numerical inputs from the private evidence archive. The included numerical plot inputs support CPU-only figure reproduction. Raw model outputs and full checkpoints are intended to remain private; public release requires redistribution and historical Git review.
- Revised preprint version 3 includes formal equations, pseudocode, related work and the original study's results. The project is independent, not peer reviewed, and does not imply Cornell institutional endorsement. Confirm affiliation conventions before public release.

No further training is required for this version. Future work should use a separately specified replication with multiple training seeds, independently audited scientific references, stricter unit-reporting tests and new untouched problem families. Do not tune on the fresh test used here.
