# WARP: Guaranteed Inner-Layer Repair of NLP Transformers

[![arXiv](https://img.shields.io/badge/arXiv-2604.00938-b31b1b.svg)](https://arxiv.org/abs/2604.00938)

Code for **[WARP: Guaranteed Inner-Layer Repair of NLP Transformers](https://arxiv.org/pdf/2604.00938)**.

**Authors:** Hsin-Ling Hsu, Min-Yu Chen, Nai-Chia Chen, Yan-Ru Chen, Yi-Ling Chang, Fang Yu

---

Transformer-based NLP models remain vulnerable to adversarial perturbations, yet existing repair methods face a fundamental trade-off: gradient-based approaches offer flexibility but lack verifiability and often overfit; methods that do provide repair guarantees are restricted to the final layer or small networks, significantly limiting the parameter search space available for repair. We present WARP (Weight-Adjusted Repair with Provability), a constraint-based repair framework that extends repair beyond the last layer of Transformer models. WARP formulates repair as a convex quadratic program derived from a first-order linearization of the logit gap, enabling tractable optimization over a high-dimensional parameter space. Under the condition that the first-order approximation holds, this formulation induces three per-sample guarantees: (i) a positive margin constraint ensuring correct classification on repaired inputs, (ii) preservation constraints over a designated remain set, and (iii) a certified robustness radius derived from Lipschitz continuity. To ensure feasibility across varying model architectures, we introduce a sensitivity-based preprocessing step that conditions the optimization landscape accordingly. We further show that the iterative optimization procedure converges to solutions satisfying all repair constraints under mild assumptions. Empirical evaluation on encoder-only Transformers with varying layer architectures validates that these guarantees hold in practice while improving robustness to adversarial inputs. Our results demonstrate that guaranteed, generalizable Transformer repair is achievable through principled constraint-based optimization.

---

- **Encoder-only** (DistilBERT / BERT, SST-2 / RTE): WARP + LoRA / Full FT baselines
- **Decoder-only** (GPT-2 / GPT-2-medium / Qwen2.5-0.5B, SST-2 / RTE): WARP + LoRA / Full FT baselines
- **PRoViT** comparison (six decoder-only settings, Supplementary G)
- **Generative repair** (GPT-2, toxicity and bias on HolisticBias): WARP vs. the output-head QP

## Structure

```
code/
├── data/
│   ├── dev_ann.json          # AdvGLUE repair set source
│   └── test_ann.json         # AdvGLUE attack-generalization set
├── encoder/
│   ├── encoder_sst2_experiments.ipynb   # DistilBERT / BERT on SST-2: WARP + LoRA / Full FT
│   ├── encoder_rte_experiments.ipynb    # DistilBERT / BERT on RTE
│   └── encoder_mnli_experiments.ipynb   # DistilBERT on three-class MNLI (Supplementary)
├── decoder/
│   ├── decoder_experiments.ipynb        # GPT-2 / GPT-2-medium / Qwen2.5-0.5B × SST-2 / RTE: WARP + LoRA / Full FT
│   └── provit_baseline.ipynb            # PRoViT comparison (Supplementary G)
└── generative/
    └── warp_generative_gpt2.ipynb       # GPT-2 toxicity / bias repair: WARP (r=16) vs. output-head QP (r=4, r=16)
```

## Reproducing the paper numbers

The paper numbers start from fixed starting weights $W^{(0)}$ (the model WARP repairs, after GSN-FT).
Everything after $W^{(0)}$ (set construction, QP repair, certificates) runs in NumPy float64 + OSQP and is deterministic.

### 1. $W^{(0)}$: compute it once, then reuse it

$W^{(0)}$ is not shipped with the repo. By default each notebook computes it on the first run and saves it, so later runs can load it instead of recomputing:

| Notebook | First run (default) | Saved to | Later runs |
|---|---|---|---|
| encoder | `USE_SAVED_W0 = False`, `SAVE_W0 = True`: runs GSN-FT and saves `{arch}_{task}_w0.pt` | `W0_DIR` = `OUT_ROOT/w0_encoder` | set `USE_SAVED_W0 = True` |
| decoder | `USE_PAPER_CKPT = False`: runs Stage-A task FT and GSN-FT into the local `CKPT_DIR` | copy `CKPT_DIR` to `PAPER_CKPT_DIR` = `OUT_ROOT/ckpt_decoder` (commented `shutil.copytree` line in the checkpoint cell) | set `USE_PAPER_CKPT = True` |

`W0_DIR` and `PAPER_CKPT_DIR` can point to any folder you keep (for example a folder in your Google Drive); the PRoViT notebook reads the decoder checkpoints from the same `PAPER_CKPT_DIR`.

The AdvGLUE files are read from the repo's `code/data` when the repo is checked out next to the notebook,
otherwise from your own Drive copy at `DATA_DRIVE_DIR` (`My Drive/WARP_data/advglue_data`). Either way their md5 is checked against the paper data.

### 2. Open a notebook in Colab and pick the GPU

To reproduce the paper, run the encoder notebooks on a Colab T4 and the decoder / PRoViT notebooks on a Colab L4.

| Notebook | Colab GPU | Why |
|---|---|---|
| `encoder/encoder_*_experiments.ipynb` | **T4** | the paper's encoder $W^{(0)}$ and all encoder numbers are from a T4 |
| `decoder/decoder_experiments.ipynb`, `decoder/provit_baseline.ipynb` | **L4** | all decoder numbers are from an L4 |

In Colab: *File → Open notebook → GitHub*, then check *Runtime → Change runtime type*; the notebooks already ask for the GPU above.

### 3. Run

1. Run the first cell (pinned installs), then *Runtime → Restart session*.
2. Run every cell from the second one down. The first Drive access asks you to allow it.
3. Outputs (caches, results, checkpoints written by the run) go to `OUT_ROOT`, by default `My Drive/WARP_runs`.
   Change `OUT_ROOT` in the paths cell to put them elsewhere, e.g. `/content/WARP_runs` to keep them off Drive.
   No notebook writes into the input folders.
4. Compare with the tables in the paper.

Encoder: Phase 1 computes or loads $W^{(0)}$ and builds the sets, Phase 2 runs the QP repair and the certificates, the Baselines section runs LoRA / Full FT.
Decoder: `run_warp_matrix()` (Stage 1) runs WARP for all six groups, `run_baseline_matrix()` (Stage 2) adds LoRA / Full FT, `print_summary()` prints the table.
A decoder run of all six groups takes several hours on an L4; set `RUN_MATRIX` in §1 to run fewer.

PRoViT: run `decoder_experiments.ipynb` first with the same `OUT_ROOT` (PRoViT reads its caches and results).
The `LP` and `FT+LP` variants need a Gurobi WLS license, read only from Colab secrets (see the notebook's *Before running*); `FT` runs without it.

Generative: `generative/warp_generative_gpt2.ipynb` runs top to bottom on a Colab T4 and needs no $W^{(0)}$ or Drive files.
It downloads GPT-2, HolisticBias, WikiText-2 and the Detoxify scorer, runs the three repairs and prints the table.

## Where $W^{(0)}$ is computed and loaded

| | Compute from the base model (default) | Load a saved $W^{(0)}$ |
|---|---|---|
| Encoder | §5 cell *W(0) source*: `USE_SAVED_W0 = False` runs the 30-step GSN-FT from the base checkpoint; `SAVE_W0 = True` saves it to `W0_DIR` | set `USE_SAVED_W0 = True`: loads `W0_DIR/{arch}_{task}_w0.pt` and checks `W0_HASH` |
| Decoder | §1 checkpoint cell: `USE_PAPER_CKPT = False` runs Stage-A task fine-tuning and GSN-FT from the base model (GPT-2 SST-2 starts from the public `PavanNeerudu/gpt2-finetuned-sst2`) | set `USE_PAPER_CKPT = True`: copies `{model}_{task}_taskft/` and `{model}_{task}_gsnft.pt` from `PAPER_CKPT_DIR` and checks `PAPER_W0_HASH` when each model loads |

Notes:

- The printed `W(0) hash` tells you whether you got the paper's $W^{(0)}$. If it differs, every later number can differ.
- On a different GPU, $W^{(0)}$ and every number after it can differ.
- `W0_HASH` and `PAPER_W0_HASH` hold the paper's hashes and are checked only when loading a saved $W^{(0)}$.
  If your saved $W^{(0)}$ has other hashes (for example, decoder checkpoints trained again are not guaranteed to match), set them to `{}`.

## Reproducibility

- Pinned environment (installed by each notebook's first cell): torch 2.11.0+cu128, transformers 5.13.1, datasets 4.0.0, osqp 1.1.3, scipy 1.16.3
  (verified with Colab's python 3.13 and numpy 2.4).
  The generative notebook installs only `detoxify` and `osqp` on top of Colab's environment and prints the versions it ran with.
- One seed (`SEED = 42`) for everything; deterministic cuDNN / cuBLAS settings, TF32 off.
  Change `SEED` for a different run.
- Set membership (repair / remain / general sets) and every reported accuracy use the same NumPy float64 forward pass of the classifier head.
- LoRA and Full FT baselines start from the same $W^{(0)}$ and sets as WARP and train under the math SDPA attention kernel,
  so repeated runs give identical numbers. Early stopping uses patience 5 and never stops before epoch 20, the same rule for every baseline;
  the decoder notebook records each baseline's per-epoch loss and stop epoch in the result file (`train_log`).
- Bit-identical results need the same GPU type and the pinned versions.
- Starting from the paper's $W^{(0)}$ on fresh Colab runtimes (T4 for the encoder, L4 for the decoder) gives exactly the same repair / remain / general / attack sets, curated $|\mathcal{S}|$ and QP settings as the runs behind the paper, for all 4 encoder and 6 decoder settings.

## Data

`data/dev_ann.json` and `data/test_ann.json` are the annotated dev and test
sets of [AdvGLUE](https://adversarialglue.github.io/) (Wang et al., 2021),
redistributed unmodified under the
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.
The original (benign) sentences come from the GLUE benchmark (SST-2, RTE, MNLI);
the MNLI notebook also draws its remain and general sets from the SNLI test split.
Please also respect the terms of the original GLUE and SNLI datasets.

If you use these files, please cite AdvGLUE:

```bibtex
@inproceedings{wang2021adversarial,
  title={Adversarial GLUE: A Multi-Task Benchmark for Robustness Evaluation of Language Models},
  author={Wang, Boxin and Xu, Chejian and Wang, Shuohang and Gan, Zhe and Cheng, Yu and Gao, Jianfeng and Awadallah, Ahmed Hassan and Li, Bo},
  booktitle={Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)},
  year={2021}
}
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{hsu2026warp,
  title={WARP: Guaranteed Inner-Layer Repair of NLP Transformers},
  author={Hsu, Hsin-Ling and Chen, Min-Yu and Chen, Nai-Chia and Chen, Yan-Ru and Chang, Yi-Ling and Yu, Fang},
  journal={arXiv preprint arXiv:2604.00938},
  year={2026}
}
```
