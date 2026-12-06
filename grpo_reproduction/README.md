# Controlled GRPO source archive

The source files in this directory preserve the experimental implementation and frozen datasets/protocol. They are not a portable local-CPU training package. The root-level plotting script is the supported CPU-only reproduction path for the figures.

## Layout and runtime

The scripts expect the contents of this directory under `/kaggle/working/Scientific_GRPO_Research` (Kaggle) or `/content/drive/MyDrive/Scientific_GRPO_Research` (Colab). Preserve `source/project/`, `source/controlled_scripts/` and `experiments/controlled_grpo/` relative to that root. For Kaggle, attach a private input dataset containing this directory structure and copy it to the working root. Some archived Python files are notebook-derived fragments with external globals and are not standalone CLI programs.

The completed controlled study ran on Kaggle with one visible Tesla T4, Python 3.13.16 and PyTorch 2.11.0+cu130. Key packages:

```bash
python -m pip install transformers==5.24.0 trl==1.19.0 peft==0.22.0 \
    accelerate==1.15.0 datasets==4.8.5 pint==0.25.3 huggingface_hub==1.33.0
```

Retain a compatible CUDA-enabled PyTorch install. These are recorded direct versions, not a complete transitive environment lock. The original environment lock should be preserved from the private archive. Both arms must use the same environment. Do not overwrite an existing experiment or bypass an environment mismatch.

The gated Gemma model requires acceptance of its access conditions and a read token. Remote checkpoint storage uses a private Hugging Face model repository and a separate write token. In Kaggle Secrets use `HF_TOKEN` and `HF_BACKUP_TOKEN`; the launcher passes them as environment variables `GRPO_MODEL_TOKEN` and `GRPO_BACKUP_TOKEN`. Never put token values in source or notebook outputs. The original launcher also passes `GRPO_BACKUP_REPO`, `GRPO_STOP_AFTER_STEP`, and `CUDA_VISIBLE_DEVICES=0`. Use a dedicated private backup repository for any new replication.

## Archived workflow

The controlled training entry point is `source/controlled_scripts/train_controlled_grpo_kaggle.py`, with `--reward binary` or `--reward graded`. The original run used intentional checkpoints at steps 10 and 20, then continued to step 200, uploading checkpoints every 10 steps. It loads the frozen protocol and verifies dataset fingerprints and environment consistency. See the source for the exact flags. Each arm initializes independently from the same base model revision, not from the other adapter.

The evaluation entry point is `source/controlled_scripts/evaluate_controlled_grpo.py`. It expects the two final remote checkpoints and the original numerical-stability diagnostic JSON at the controlled experiment root. It is the archived evaluation implementation, including the documented step-62 deviation from this run; a fresh replication must use its own stability decision and evaluation artifacts. The original full checkpoints and raw records are not included here. Do not interpret this source snapshot as a claim that an unauthenticated clone can rerun the historical training automatically.

For reproducible plots, from the main repository root install `requirements.txt` and run `python plot_controlled_grpo.py`. For a new study, define a new protocol, storage destination, and untouched test split before training. No GPU or Hugging Face token is necessary for reproducing the included controlled-study figures.
