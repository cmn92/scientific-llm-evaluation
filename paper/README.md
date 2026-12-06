# Beyond Exact Match — Version 3.0

Christine Nyaga | December 2026 | Independent research preprint

This source package contains the revised manuscript (`preprint.tex`, `body.tex`), four vector summary figures reconstructed from the verified aggregate results, and the reconstruction script. The manuscript includes 23 linked references, 17 numbered equations and three pseudocode algorithms. The author identification is a factual student affiliation, not a representation of institutional sponsorship. Confirm your graduate program's author-affiliation convention before public release.

## Compile the included version

Install a TeX distribution (e.g. MacTeX on macOS, or TeX Live with newtx, algorithms, algorithmicx, and the packages listed in `preprint.tex`). From this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
```

The second pass resolves citations and cross-references. No model weights or GPU are needed.

## Include all five original figures

Your actual plots are in `~/llm-eval-research/figures/controlled_grpo/`. If necessary, regenerate them using the repository plotting script and its exported numerical inputs:

```bash
cd ~/llm-eval-research
conda activate llm-eval
python plot_controlled_grpo.py
```

Return to the extracted LaTeX source directory, then run:

```bash
cp ~/llm-eval-research/figures/controlled_grpo/figure_*.pdf figures/controlled_grpo/
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
pdflatex -interaction=nonstopmode -halt-on-error preprint.tex
```

The conditional figure block automatically includes `figure_04_training_dynamics.pdf` when present and removes the omission notice. Check the resulting page layout before release. The rolling curve is not fabricated in this package. The four supplied plots are aggregate reconstructions, not byte-identical copies of your local originals.

## Scientific provenance

The experimental counts and scores are unchanged from the archived research and local audits. The expanded related work distinguishes outcome reward from process reward, uses the documented TRL 1.19.0 GRPO formulation, and gives the statistical assumptions of the template-level sign-flip sensitivity analysis. The group-sparsity derivation is an illustrative conditional-i.i.d. model, not an additional experiment. The paper remains a non-peer-reviewed preprint and does not claim institutional endorsement, general verifier validity, or a statistically established fresh-test benefit.

Keep raw hosted completions, credentials and full training checkpoints out of the public source bundle until redistribution permissions are reviewed. The plot inputs, training and evaluation source scripts, and environment lock are maintained separately in the research repository/evidence archive.
