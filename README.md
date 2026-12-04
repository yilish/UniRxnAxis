<div align="center">

# UniRxnAxis

### Emergent Steering Beyond Endpoint Alignment in Chemical Reaction Models

*a directional audit of **how** an endpoint-supervised reaction model transforms molecules*

**Yili Shen** &nbsp;·&nbsp; **Kehan Guo** &nbsp;·&nbsp; **Haomin Zhuang** &nbsp;·&nbsp; **Xiangliang Zhang**<br>
University of Notre Dame

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-8b5cf6?style=for-the-badge)](https://openreview.net/forum?id=WBHIBbGMIQ)
[![arXiv](https://img.shields.io/badge/arXiv-2611.21423-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2611.21423)
[![weights](https://img.shields.io/badge/weights-v1.0.0-0969da?style=for-the-badge)](https://github.com/yilish/UniRxnAxis/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/license-MIT-3fb950?style=for-the-badge)](LICENSE)

<a href="assets/poster.png"><img src="assets/poster_preview.png" width="88%" alt="NeurIPS 2026 poster"></a>

<sub><b>NeurIPS 2026</b> &nbsp;·&nbsp; Sydney &nbsp;·&nbsp; Tue Dec 8 &nbsp;·&nbsp; Hall 1-4 &nbsp;&nbsp;|&nbsp;&nbsp; <a href="assets/poster.png">full-size poster</a></sub>

</div>

---

## The result in one picture

<table>
<tr>
<td width="42%"><img src="assets/key_figure.png" width="100%" alt="the directional decomposition"></td>
<td>

An endpoint-supervised model is trained to move its state **towards** the
encoded answer. Decompose the update it actually makes, `Δz = S1 − S0`, against
the direction of that answer, `g = z_target − S0`:

- `Δz∥` &mdash; the endpoint-parallel part, what the alignment loss asks for
- `Δz⊥` &mdash; the residual, **what no loss prescribes**

Then read every state with the same frozen decoder. The part the loss asks for
decodes at **9.97%**. The part it never asked for decodes at **63.03%**.

> The component that is *not* explained by endpoint alignment is the one that
> carries the reaction. We call it **emergent steering**.

</td>
</tr>
</table>

USPTO-50K retrosynthesis, top-1, every state read by the same frozen decoder:

| decoded state | | top-1 |
|---|---|---:|
| `S0` | the source alone | 4.05% |
| `S_mid = S0 + Δz∥` | source plus the endpoint-parallel part | 9.97% |
| `z_target` | the encoded target itself | 11.10% |
| `S0 + Δz⊥` | source plus the **residual** alone | **63.03%** |
| `S1` | the full update | 64.41% |

Every cell above is checked by `reproduce/compare_to_paper.py` against
`results/paper_tables.json`, which maps each published number to the file and
column that produce it.

<details>
<summary><b>How the model is put together</b></summary>

<br>

UniRxnAxis is one joint model for forward reaction prediction and
retrosynthesis. A shared encoder maps the source graph to a state `S0`, a
direction-conditioned transform produces an endpoint state `S1`, and a
source-conditioned residual decoder reads `[S0 ‖ S1 − S0]`:

```
G_source --> f_Enc --> S0 --> A_d o F_theta --> S1 --> phi([S0 || S1-S0]) --> G_target
```

During training `S1` is pulled towards the encoded target endpoint `z_target`
by an alignment loss; **at inference the target is never an input**. Putting
both directions in one shared latent space is what makes `S0`, `S1` and
`z_target` directly comparable, which is what the audit needs.

The decomposition above is an **audit-time** construction: it uses the ground
truth to build `g`, so it diagnoses a trained model rather than running at
inference.

</details>

## What this repository gives you

| | |
|---|---|
| `train_urf.py`, `models/`, `utils/`, `configs/` | the model and its training entry point |
| `analysis/readout/` | the audit scripts behind the paper's tables and figures |
| `experiments/rebuttal_444/` | the additional controls (decoder fine-tuning, Procrustes interface, matched-component swaps) |
| `reproduce/` | one-command reproduction of the audits |
| `results/paper_reference/` | 318 archived output files from the run the paper was written from |
| `results/paper_tables.json` | machine-checkable map from published table cells to the file and column that produce them |
| `training_snapshot/` | the exact code and resolved config that produced the released checkpoint |
| `assets/poster.png` | the NeurIPS 2026 poster |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | what reproduces, what does not, and the exact reason for each |

Model weights are **release assets**, not git objects (167-179 MB each, over
GitHub's 100 MB file limit); the `core` stage needs only `epoch_1809`, `full`
needs all three. Step 2 of the quick start downloads them.

## Quick start

**1. Environment**

```bash
conda env create -f environment.yml && conda activate unirxnaxis
```

**2. Weights** &mdash; release assets, not git objects (167-179 MB each)

```bash
mkdir -p checkpoints && cd checkpoints
B=https://github.com/yilish/UniRxnAxis/releases/download/v1.0.0
curl -LO $B/flow_nerf_baseline_epoch_1809.pt   # joint model; the core tables
curl -LO $B/flow_nerf_baseline_epoch_1539.pt   # retro-only arm, Table 2
curl -LO $B/flow_nerf_baseline_epoch_179.pt    # forward-only arm, Table 2
cd ..
```

**3. Verify every input** &mdash; weights, splits and preprocessed tensors

```bash
sha256sum -c CHECKSUMS.txt && find checkpoints -type l
```

`sha256sum -c` follows symbolic links, so it passes on a link into a directory
you do not have. The `find` must print nothing.

**4. Run the audits**

```bash
bash reproduce/run_audits.sh core
```

**5. Compare against the paper**

```bash
python reproduce/compare_to_paper.py --run-root analysis/readout/outputs/<run-tag>
```

This prints every published table cell next to what your run produced, with the
delta against **both** the paper and the archived reference run, and exits
non-zero if anything is out of tolerance:

```
table  cell                             paper        run   d_paper     d_ref  verdict
27     residual only                   0.6303   0.630318 +0.000018 +0.000000  ok
27     true parallel                   0.6441   0.644098 -0.000002 +0.000000  ok
...
34 within tolerance, 0 out of tolerance, 0 not found, 2 stochastic (36 checked)
```

You can see what it checks without a GPU:

```bash
python reproduce/compare_to_paper.py --self-test
```

### What the two stages cover

| stage | tables | needs | wall clock |
|---|---|---|---|
| `core` | 3, 4, 5, 7, 10, 14, 15, 20-23, 26, 27 | the joint checkpoint | **1.6 h**, 20 steps |
| `full` | adds the split-model comparison, program atypicality, the failure taxonomy and the dosage selector | all three checkpoints | **2.8-3.8 h**, 33 steps |

Measured on one RTX 3090 (24 GB), torch 2.4.0+cu121.

The run root needs about **8 GB** of free disk. `run_audits.sh` checks this
before it starts and refuses to run without it, because a disk that fills
mid-run produces a pipeline of failed steps rather than a clean error.

## Poster

The NeurIPS 2026 poster is [`assets/poster.png`](assets/poster.png). Its
editable PowerPoint source is a
[v1.0.0 release asset](https://github.com/yilish/UniRxnAxis/releases/tag/v1.0.0),
kept out of git so a clone stays small.

Every number on the poster's decomposition cards is a cell this repository
gates &mdash; the five decoded states (Table 4), the residual controls
(Table 5), the forward states (Table 20), the parallel/residual split
(Table 27) and the direction statistics (Table 3) are all in
`results/paper_tables.json` and re-checked by `compare_to_paper.py`.

## Citation

```bibtex
@inproceedings{shen2026unirxnaxis,
  title     = {Emergent Steering Beyond Endpoint Alignment in Chemical Reaction Models},
  author    = {Shen, Yili and Guo, Kehan and Zhuang, Haomin and Zhang, Xiangliang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=WBHIBbGMIQ}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The
released weights are covered by the same terms. The datasets are third-party:
USPTO-50K and USPTO-MIT keep their original terms, and RDKit is BSD-licensed.

## Acknowledgements

USPTO-50K follows the splits of Schneider et al. (2016); USPTO-MIT follows Jin
et al. (2017). The transfer experiments build on the public Graph2Edits,
Graph2SMILES and EditRetro releases. Molecule handling uses RDKit.
