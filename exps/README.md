# Experiments

Each folder holds a `README.md` (specification and decision rule, written before
the runs; in Vietnamese), JSON overlays and `results/` (summaries and per-run
`.log` files). Per-task feature statistics are too large for git and are not
included.

| Folder | Experiment | Used in the paper |
|---|---|---|
| `rsiat/` | RSIAT base configs | baseline |
| `smoke/` | one-task, one-epoch pipeline check | |
| `scf/` | SCF on CIFAR-100 and CUB-200, 3 seeds | main table, ablation |
| `qsd/` | PGM and ridge heads; SCF on ImageNet-R/A (round A2, `README_A2.md`) | main table, quantum vs. classical |
| `qscf/` | quantum training × SCF (2×2, ImageNet-R) | quantum training + SCF |
| `measurement/` | run-to-run noise of the baseline | protocol |
| `qksr/`, `qksr2/` | quantum-kernel separation regulariser and its classical twins | quantum vs. classical |
| `qrfca/` | projected quantum kernel as a feature map | quantum vs. classical |
| `holevo/`, `holevo_povm/` | Holevo objective and residual-POVM decoder | quantum vs. classical |
| `qbound/` | old/new trade-off over stored runs (post hoc) | why fusion helps |
| `svf/` | snapshot-view fusion (stopped at screening) | |

## Seeds

All datasets use seeds 1993, 2015 and 2026 with `rng_replicate` 0; the seed fixes
the class order. Fusion weights were chosen once on ImageNet-R, seed 1993
(replicates 0–2), and then frozen: ridge 0.25, PGM 0.5. All other datasets and
seeds are held out.
