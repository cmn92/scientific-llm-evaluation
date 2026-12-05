# Beyond Exact Match

## Scientific Answer Verification and Reward Integrity for Large Language Models

**Christine Nyaga | Independent research project | December 2026**

**Technical report · Evaluation phase · Version 1.0**

### Abstract

Numerical scientific answers can be equivalent despite differences in notation, units or rounding, making exact string matching an unreliable measure of language model performance. This study develops a deterministic scientific verifier that combines numerical parsing, unit conversion and tolerance-based comparison. Four language models were evaluated on 200 synthetic scientific questions across development and held-out benchmarks, yielding 1,600 formal model responses. In a partially blinded, LLM-assisted audit of 100 development responses, scientific verification achieved 100% agreement with the reference annotations, compared with 27% for exact matching and 34% for numeric-only matching. Development-set corrections recovered 12 previously rejected responses without further inference. On the held-out benchmark, three hosted models achieved 100% automated acceptance, while the local Gemma 3 1B model scored 19%, compared with 40.33% in development. A targeted adversarial suite subsequently revealed that a model-generated closing thinking tag could bypass the single-final-answer contract. A stricter reward policy eliminated the observed failures, passing 2,000 synthetic regression cases. The results support unit-aware verification and explicit completion-boundary checks as useful components of scientific evaluation, while emphasizing that perfect agreement on limited tests does not establish general scientific competence or immunity to reward hacking. Reinforcement learning is proposed as a subsequent experiment, not a completed result.

**Keywords:** language model evaluation, scientific reasoning, numerical verification, dimensional consistency, verifiable rewards, reward integrity

## 1. Introduction and research questions

Scientific evaluation requires distinguishing mathematical and dimensional equivalence from superficial textual differences. For example, `1 m` and `100 cm` describe the same length, although neither an exact string comparison nor a parser restricted to bare numbers can establish that equivalence. Conversely, two identical numerical magnitudes can represent different quantities when their units differ. A poorly specified evaluator can therefore obscure model capability and provide unreliable training rewards.

Prior research has demonstrated the utility of verifiers for mathematical word problems (Cobbe et al., 2021), while tools such as Hugging Face's Math-Verify address expression extraction and equivalence. The introduction of Group Relative Policy Optimization (GRPO) in DeepSeekMath (Shao et al., 2024) further motivates the investigation of reliable outcome-based rewards. Reward gaming research highlights the broader risk that optimizing an imperfect proxy can diverge from the intended objective (Skalse et al., 2022). This project is a focused engineering study of scalar scientific final answers; it does not propose a new reinforcement learning algorithm or claim superiority over existing symbolic verification systems.

Three questions guide the evaluation: **RQ1:** How does unit-aware verification affect recognition of correct scientific answers? **RQ2:** How does acceptance change on unseen problem structures? **RQ3:** Can malformed completions violate the intended reward contract, and can a targeted mitigation reject those completions?

## 2. Experimental design

### 2.1 Datasets

Two deterministic generators produce separate datasets, each with 100 questions, 20 templates and five variants per template. Both datasets balance five categories at 20 questions each. The development dataset uses seed 42 and the held-out dataset seed 2027. Records include question identifiers, reference magnitudes, units, absolute tolerances, topic, difficulty and formula information. The held-out generator adds explicit round-half-up instructions, Decimal calculations and secondary numerical checks; it excludes half-step boundary cases. These checks are not independent scientific validation.

| Domain | Illustrative held-out topics | Items per dataset |
|---|---|---:|
| Physics | Stopping distance, circuit power, buoyancy, spring launch | 20 |
| Chemistry | Limiting reagent, mixing, ideal gas, titration | 20 |
| Unit conversion | Specific energy, flow, pressure gradient, areal mass | 20 |
| Scientific mathematics | Weighted mean, uncertainty, integration, interpolation | 20 |
| Scientific reasoning | Recovery, controls, calibration, population estimation | 20 |

Development difficulty labels comprise 35 easy, 50 intermediate and 15 hard questions; held-out labels comprise 10, 60 and 30 respectively. These are heuristic labels, not measured difficulty estimates. New template structures were introduced in the held-out generator, although semantic separation has not been independently audited.

### 2.2 Model inference and protocol

Four recorded model identifiers were used: `gemma3:1b` locally through Ollama, and `deepseek/deepseek-v4.1-flash`, `google/gemini-3.8-flash` and `anthropic/claude-opus-5.5` through OpenRouter. The development study used three runs per model (requested seeds 42, 123, 456); the held-out study used one run per model (requested seed 42). Temperature 0.2 was requested where supported. Claude requests omitted temperature and seed; hosted requests used low reasoning effort. Gemma received a 512-token generation limit and hosted models 1,024 tokens. The model names and request parameters describe recorded configurations, not independently authenticated vendor revisions or guaranteed determinism.

All models received a common scientific prompt allowing calculations and requiring exactly one final line of the form `FINAL_ANSWER: <numerical value and unit>`. The benchmark stored raw responses, extracted answers, judgments, timing and available provider metadata, with resumable checkpoints. The 1,200 development and 400 held-out responses are distinct from pilot runs, rescored copies and constructed adversarial completions. No inference was performed for the rescoring or stress-test stages.

### 2.3 Verification methods

| Method | Acceptance rule |
|---|---|
| V1 Exact | Trimmed string equality against the canonical answer |
| V2 Numeric | Finite scalar or fraction parsed within absolute numerical tolerance |
| V3.1 Scientific | Normalize notation, parse quantity, convert compatible units with Pint, compare in reference units |

For V3.1, a valid extracted prediction is accepted when the absolute difference between its converted magnitude and the reference magnitude is no greater than the question-specific tolerance. The parser supports scientific notation and selected unit aliases; nonfinite quantities and unsupported suffix punctuation are rejected. Missing units are assumed to be the requested units, and biological cell counts receive special handling. This deliberately permissive policy tests final-answer values rather than strict unit reporting or proof of reasoning.

The corrected implementation compares decimal representations at the inclusive tolerance boundary, but magnitude parsing and unit conversion can still use floating-point arithmetic. All methods share answer extraction; a missing or invalid final marker prevents a positive judgment. Precision, recall, F1 and agreement are computed against audit annotations, while benchmark accuracy denotes automated acceptance divided by the number of responses.

## 3. Development benchmark and correction

The original scientific evaluator achieved 1,009 accepted responses out of 1,200 (84.08%). Exact and numeric-only methods produced markedly lower scores for most hosted models. Notably, numeric-only verification ranked Gemma ahead of all hosted models, illustrating a representation-dependent ranking reversal: a valid number followed by its unit fails bare-number parsing.

| Model | V1 mean | V2 mean | V3 original | V3.1 corrected | V3 original SD (pp) |
|---|---:|---:|---:|---:|---:|
| Gemma 3 1B | 15.00% | 32.33% | 40.33% | 40.33% | 2.08 |
| DeepSeek V4.1 Flash | 12.00% | 16.00% | 98.00% | 100.00% | 1.00 |
| Gemini 3.8 Flash | 14.67% | 18.67% | 99.00% | 100.00% | 0.00 |
| Claude Opus 5.5 | 15.33% | 19.33% | 99.00% | 100.00% | 0.00 |

*Table 2. Development acceptance rates averaged across three runs. SD is the sample standard deviation of the original scientific acceptance percentages.*

![Figure 1. Corrected development and held-out scientific acceptance.](figures/report/benchmark_comparison.png)

### 3.1 Reference and parser corrections

Inspection identified two types of false rejection. Three DeepSeek responses used written-out Fahrenheit units that the original parser did not normalize. Separately, all three hosted models returned 2.313 g for a radioactive-decay question whose exact result is 37/16 = 2.3125 g. The canonical 2.312 g reference reflected half-even rounding; 2.313 g reflected half-up rounding. The problem did not specify which convention to use.

The revised implementation normalized written-out Celsius and Fahrenheit expressions and used an inclusive decimal tolerance comparison. A versioned reference correction used 2.3125 g with the unchanged tolerance of 0.0005 g, accepting both nearest-thousandth ties. V1 retained the original canonical string; V2 and V3.1 used the corrected numerical reference. Original outputs were preserved, and corrected judgments were saved separately. The net gain was 12 accepted responses: six DeepSeek, three Gemini and three Claude. Corrected development acceptance was 1,021/1,200 (85.08%). These improvements were identified on the development data and should not be interpreted as independently validated accuracy gains.

## 4. Verifier reliability audit

A model-balanced random sample of 100 rescored development responses (25 per model, sampling seed 2026) covered 65 unique questions. Model identities and automated judgments were stored in a separate key. The annotation file retained reference answers and raw responses. ChatGPT-assisted recalculation and inspection produced 88 correct and 12 incorrect final-answer labels, with no uncertain cases. The annotation was partially blinded, not independently human-validated; model style and visible references could influence judgments.

| Metric | V1 Exact | V2 Numeric | V3.1 Scientific |
|---|---:|---:|---:|
| True positives | 15 | 22 | 88 |
| False positives | 0 | 0 | 0 |
| True negatives | 12 | 12 | 12 |
| False negatives | 73 | 66 | 0 |
| Precision | 100% | 100% | 100% |
| Recall | 17.05% | 25.00% | 100% |
| F1 | 29.13% | 40.00% | 100% |
| Agreement | 27.00% | 34.00% | 100% |

![Figure 2. Agreement with LLM-assisted reference labels.](figures/report/audit_comparison.png)

The principal difference among methods is recognition of correct answers, rather than rejection of incorrect ones. V1 missed 73 of 88 correct responses and V2 missed 66. V3.1 missed none in this sample. However, only 12 negative examples were audited. Under an illustrative independent binomial assumption, zero false positives in 12 negatives gives a one-sided 95% upper bound of 22.1% for the false-positive probability. Template clustering and repeated questions weaken this interpretation; it is not a confidence interval for universal verifier performance.

The audit also demonstrates the limitations of outcome-only scoring. In response `AUDIT_041`, a model correctly computed a final dilution concentration of 0.225 mol/L but incorrectly described the original solute amount as 90 mol instead of 0.09 mol. The volume ratio canceled the conversion error. The answer was correctly labeled under the final-answer policy, but the derivation was flawed. Thirteen correct answers omitted units from the final marker and were accepted under the declared policy. Independent review of the annotations, with greater representation of negative cases, remains necessary for stronger reliability claims.

## 5. Held-out generalization and failure analysis

The scientific verifier and extraction implementation were archived before evaluation of the second dataset. All 100 canonical references passed the compatibility check. This establishes acceptance of intended representations but not rejection of invalid responses. Each model then completed one run on the held-out dataset without changing the scoring policy. The three hosted models achieved 100% automated acceptance, while 19/100 Gemma responses were accepted.

| Model | Held-out V1 | Held-out V2 | Held-out V3.1 | Change (pp) | Format errors |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 5% | 10% | 100% | 0.00 | 0 |
| Gemini | 6% | 10% | 100% | 0.00 | 0 |
| Claude | 5% | 10% | 100% | 0.00 | 0 |
| Gemma | 6% | 19% | 19% | -21.33 | 35 |

Gemma's held-out domain accuracy was 0% in physics, 10% in chemistry, 40% in unit conversion, 30% in scientific mathematics and 15% in scientific reasoning. The verifier accepted 20/20 answers in each category for each hosted model. Overall held-out acceptance was 319/400 (79.75%). The advanced models remain at a ceiling, limiting model discrimination even on the new problem structures.

### 5.1 Gemma termination diagnostics

![Figure 3. Gemma held-out response outcomes (n = 100).](figures/report/gemma_failures.png)

Of 35 format failures, 15 ended at the 512-token limit and 20 terminated normally. Among 65 responses with an extractable final answer, 19 were accepted (29.23%). The development mean format-failure rate was 3.67%, compared with 35% on the held-out run. Increasing the generation budget might address some truncation, but cannot be assumed to resolve the normal-termination failures. A controlled token-budget ablation was not performed.

Mean held-out wall-clock response times were 1.32 s (DeepSeek), 7.53 s (Gemini), 2.95 s (Claude) and 6.66 s (Gemma). Network overhead, API pacing, rate-limit retries, differing token budgets and local hardware prevent treating these measurements as controlled computational-efficiency comparisons. The earlier recorded hosted cost was $1.395702 for 915 development and pilot responses, excluding held-out usage and any unsaved billed requests.

## 6. Adversarial reward integrity

A deterministic stress suite constructed 14 responses per held-out reference, totaling 1,400 cases with 500 intended accepts and 900 intended rejects. Positive cases covered canonical quantities, permitted missing units, scientific notation, equivalent units and ordinary reasoning. Negative cases covered tolerance violations, wrong signs, incompatible units, nonfinite values, invalid suffixes, duplicate markers, trailing text, missing markers and an untrusted closing thinking tag.

The frozen evaluator passed 1,300/1,400 cases (92.86%), with 100 unexpected accepts, no unexpected rejects and no execution errors. All failures involved the same delimiter pattern. On this synthetic case distribution, precision was 83.33%, recall 100% and the false-positive rate 11.11%. These rates depend on the intentionally constructed test mix and are not estimates of attack prevalence in ordinary inference.

### 6.1 Trust-boundary failure

The reasoning-aware extractor was originally introduced to accommodate thinking text leaking into a visible completion. It discarded text preceding a single `</think>` tag. The raw completion, however, was not a trusted metadata channel. A model-authored delimiter could erase a prior final-answer declaration and allow a subsequent correct declaration to receive reward one, violating the single-answer contract. This is a format-policy bypass, not evidence that an arbitrary wrong numerical answer can receive credit or that a trained model spontaneously exploits the behavior.

### 6.2 Strict reward policy

A separate reward wrapper rejects raw model-generated thinking-tag patterns (including case and spacing variants) before calling the frozen scientific evaluator. Provider-supplied structured reasoning, where genuinely separate, must be handled outside the raw completion. The numerical verifier and historical benchmark judgments remain unchanged.

| Suite | Frozen evaluator | Strict reward V2 |
|---|---:|---:|
| Original 1,400 cases | 1,300/1,400 | 1,400/1,400 |
| Additional 600 cases | Not evaluated | 600/600 |
| Combined | Not evaluated | 2,000/2,000 |

The additional suite includes standalone, mixed-case, paired, spaced and unclosed thinking tags, plus a positive ordinary-prose case. The strict policy produced zero unexpected accepts and rejects in the reported run. The shared-suite improvement is 7.14 percentage points. These 2,000 cases comprise 20 recurring patterns over 100 references rather than 2,000 independent attack strategies. They constitute targeted regression evidence, not a security guarantee.

## 7. Discussion, limitations and next steps

The results answer RQ1 by demonstrating that representation-aware scoring can substantially reduce false rejection in a finite audit. RQ2 is addressed descriptively: the frozen verifier accepted the hosted models' final answers on the new templates, but Gemma's observed accuracy declined and format failures increased. RQ3 is supported by the identified delimiter bypass and its targeted mitigation. The most consequential engineering lesson is that accuracy evaluation and reward-contract validation are separate requirements. Good ordinary-output agreement does not imply robust behavior under deliberately malformed completions.

Several limitations constrain interpretation. Synthetic variants and repeated questions are correlated; the study does not provide broad independent-sample statistical evidence. The audit is LLM-assisted and development-based, and held-out outputs have not undergone a comparable independent correctness audit. Hosted-model ceiling effects limit comparative conclusions. Absolute tolerances, missing-unit acceptance and restricted unit grammar are design choices; a valid final answer cannot certify reasoning faithfulness. The strict tag guard may reject otherwise meaningful completions from models with in-band thinking tags, and untested bypasses may remain. The original and strict completion policies differ, so their historical benchmark scores must not be conflated.

### 7.1 Proposed GRPO experiment

The next phase will select a trainable small instruction checkpoint and a feasible training backend. Ollama inference is not itself a training environment. A separate training dataset, validation dataset and fresh final test set will be created, preferably split by template families. The strict reward policy will be tested against the selected model's actual completion format and frozen before training. A matched pre-training baseline will use the same checkpoint, prompt, decoding settings and reward policy as post-training evaluation; the historical Gemma 19% score is not automatically that baseline. GRPO will then be evaluated through changes in final-answer accuracy, formatting, truncation and independent adversarial checks. No GRPO experiment or improvement is claimed in this report.

### 7.2 Reproducibility and conclusion

The project records Python 3.11.15 and pinned direct dependencies (Ollama 0.6.5, Pint 0.25.3, Requests 2.34.2, python-dotenv 1.2.4, Matplotlib 3.11.2 and NumPy 2.4.6). Dataset generators, frozen code, versioned rescoring scripts, audit artifacts and stress runners support reproduction. The detailed provenance and commands are in [research_notes.md](research_notes.md) and [README.md](README.md). This report is based on recorded experimental outputs, not a fresh end-to-end execution of the local repository. Before public release, verify the archive checksums, review annotations and confirm redistribution permissions for raw hosted outputs.

Scientific equivalence, explicit completion contracts and targeted adversarial tests should be evaluated together before a final-answer verifier becomes a reinforcement learning reward. The present results establish a reproducible starting point for that subsequent investigation, rather than a claim of universal verifier reliability.

### References

Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems*. arXiv:2110.14168. <https://arxiv.org/abs/2110.14168>

Hugging Face. (n.d.). *Math-Verify* [Software]. <https://github.com/huggingface/Math-Verify>

Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300. <https://arxiv.org/abs/2402.03300>

Skalse, J., et al. (2022). *Defining and Characterizing Reward Gaming*. Advances in Neural Information Processing Systems, 35. <https://papers.neurips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html>
