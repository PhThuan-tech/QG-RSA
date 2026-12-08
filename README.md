# Statistics-Calibrated Fusion for Exemplar-Free Class-Incremental Learning

Code, configurations and logs for the ICISN submission *"Statistics-Calibrated
Fusion for Exemplar-Free Class-Incremental Learning: A Quantum Measurement and
Its Classical Twin"*.

SCF keeps the classifier trained by RSIAT and, at prediction time, adds a score
computed from the stored class means and covariances: a ridge classifier or a
quantum pretty-good measurement (PGM). It needs no extra training.

## Setup

Python 3.10+ and a CUDA GPU.

```bash
pip install -r requirements.txt
```

The ViT-B/16 (ImageNet-21K) weights are downloaded by `timm`. To work offline,
set `"pretrained_path"` in the config to a local state dict.

## Data

Datasets go under `data/datasets/` (or set `"data_root"` in the config).

| Dataset | Folder | Split |
|---|---|---|
| CIFAR-100 | `data/datasets/` | standard (downloaded automatically) |
| ImageNet-R | `data/datasets/imagenet-r/{train,test}/<class>/` | 23,918 / 6,082 ([Kaggle `zaphat206/imagenet-r`](https://www.kaggle.com/datasets/zaphat206/imagenet-r)) |
| ImageNet-A | `data/datasets/imagenet-a/{train,test}/<class>/` | 80/20 per class, seed 67 |
| CUB-200 | `data/datasets/cub/{train,test}/<class>/` | official 5,994 / 5,794 |

Build the CUB folders from the raw `CUB_200_2011` release:

```bash
python -c "from data.data import prepare_cub_split; prepare_cub_split('CUB_200_2011', 'data/datasets/cub')"
```

## Run

A run is a base config from `exps/rsiat/` plus an optional overlay.

```bash
# RSIAT baseline
python main.py --config exps/rsiat/imagenetr.json

# RSIAT + SCF (linear, ridge and PGM heads evaluated on the same network)
python main.py --config exps/rsiat/imagenetr.json --overlay exps/scf/scf.json

# Quantum kernels at training time (QKSR) + SCF
python main.py --config exps/rsiat/imagenetr.json --overlay exps/qscf/qscf_qksr_rep0.json
```

Replace `imagenetr` with `cifar224`, `imageneta` or `cub`. The paper uses seeds
1993, 2015 and 2026 (`"seed"` in the base config). Logs are written to `logs/`.

In the logs, the paper's methods are the heads `fuse_ridge_stats_b0p25`
(SCF, ridge) and `fuse_pgm_stats_b0p5` (SCF, PGM).

## Results

Summary tables are in [exps/scf/results/summary.md](exps/scf/results/summary.md)
(main results) and [exps/qscf/results/summary.md](exps/qscf/results/summary.md)
(quantum training × SCF). [exps/README.md](exps/README.md) lists every
experiment with its decision rule and logs.

To summarise your own runs:

```bash
python -X utf8 scripts/summarize_scf.py --root logs
```

## Layout

```text
main.py, trainer.py   entry point and incremental training loop
models/, network/     RSIAT learner, ViT-adapter, classifiers
utils/                quantum kernels (quantum_kernel.py), SCF and PGM (qsd.py)
data/                 dataset loaders
exps/                 configs, decision rules, logs and summaries
scripts/              analysis scripts
tests/                CPU unit tests
```

Tests (no GPU or dataset needed):

```bash
python -m unittest discover -s tests -q
```

`python scripts/build_experiments_notebook.py QGRSA_EXPERIMENTS.ipynb` builds the
offline Kaggle notebook used for the paper runs; it also prepares the dataset
splits.

## Acknowledgement

This code builds on RSIAT, whose implementation is based on PILOT and SSIAT.

```bibtex
@inproceedings{zhao2026representation,
  title={Representation-Steered Incremental Adapter-Tuning for Class-Incremental Learning with Pre-Trained Models},
  author={Zhao, Jiarui and Huang, Libo and Li, Xiangqi and An, Zhulin and Yang, Chuanguang and Wang, Yu and Diao, Boyu and Xu, Yongjun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={18010--18020},
  year={2026}
}
```
