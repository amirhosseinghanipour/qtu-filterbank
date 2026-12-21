# Quantile transport updates for learnable filterbanks

Code and complete run logs for the letter *Quantile Transport Updates Speed Up the Recovery of Learnable Filterbanks from a Poor Initialisation* (under review).

The quantile transport update (QTU) changes the update of a learnable filterbank. The centre frequencies are sorted, and each filter is pulled towards a quantile of a target distribution over frequency, by an amount that grows with its distance from that quantile. The rest of the update is the usual gradient. The letter tests whether this helps a Gabor filterbank started in the wrong band (200–1300 Hz) on Speech Commands v2. In short, it helps under short training and under low-band noise. It does not beat a Mel initialisation, and the task-derived target is no better than a uniform one.

An earlier version of the paper called the method SWGP, and the runs were made under that name. The names were changed to QTU afterwards: in `results.jsonl`, methods ending in `_swgp` were renamed to `_qtu`, and the run keys and trajectory file names were recomputed from the renamed configurations. Nothing else in the results was changed.

## Contents

| Path | What it is |
|---|---|
| `qtu_benchmark.py` | The whole study: data download, filterbanks, QTU, backbone, training, evaluation. |
| `qtu_benchmark.ipynb` | The same code as a notebook (generated from the script). |
| `results/results.jsonl` | All 264 runs, one JSON line each, with the full configuration and every metric. |
| `results/traj/<key>.npz` | Centre-frequency trajectories, one file per run that has learnable filters. |
| `analysis/make_tables.py` | Rebuilds Tables I and II of the letter from `results.jsonl`. |
| `analysis/synthetic_task.py` | Synthetic-task numbers quoted in the letter. |
| `analysis/make_figure.py` | Rebuilds Fig. 1. |
| `analysis/filter_placement.py` | Rebuilds Table III (number of filters above 2 kHz) and the rank correlations quoted with it. |
| `analysis/check_proposition1.py` | Checks the gradient and curvature in Proposition 1 against automatic differentiation. |

## Reproducing the numbers from the saved runs

This takes a few seconds on a CPU.

```
pip install -r requirements.txt
python analysis/make_tables.py
python analysis/synthetic_task.py
python analysis/make_figure.py fig_traj.pdf
python analysis/filter_placement.py
python analysis/check_proposition1.py
```

`make_tables.py` prints every table entry; an asterisk marks the intervals shown in bold in the letter.

## Re-running the experiments

```
python qtu_benchmark.py
```

Speech Commands v2 (about 2.3 GB) is downloaded to `QTU_DATA` (default `/tmp/qtu_data`). Finished runs are appended to `qtu_results/full/results.jsonl` and skipped when the script is started again, so an interrupted run can simply be restarted. Options are set through environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `QTU_PRESET` | `full` | `smoke` runs a few steps of everything, to check the pipeline. |
| `QTU_STAGES` | `toy,tune,targets,gsc_main,budget` | Which parts to run, in this order. |
| `QTU_DATA` | `/tmp/qtu_data` | Where the dataset is stored. |
| `QTU_OUT` | `qtu_results` | Where results are written. |
| `QTU_HOURS` | no limit | Stop starting new runs after this many hours. |
| `QTU_RESUME` | `/kaggle/input` | Folder searched for earlier `results.jsonl` files to continue from. |

The stages map to the letter as follows.

| Stage | Runs | Used for |
|---|---|---|
| `toy` | Synthetic task, 3 seeds | Section IV, synthetic task |
| `tune` | 4 settings per method and initialisation, seed 100, 1600 steps, validation set only | Choice of filter learning rate and λ |
| `targets`, `gsc_main` | 6600 steps, 3 seeds | Table II |
| `budget` | 400 and 1600 steps, all data or 10%, 5 seeds | Table I |
| `gsc` | Like `gsc_main`, plus sinc and LEAF-style frontends | Single-seed sinc and LEAF runs mentioned in the text |

The whole study took 22.4 GPU-hours, on NVIDIA T4 (Kaggle) and RTX 3060 GPUs. A run is identified by a hash of its configuration (`key`), so results from different machines can be merged.

## Notes on the saved runs

- **Tuning ties.** Settings are chosen by validation accuracy. A tie goes to the later trial in the search order, which is the larger learning rate. One tie occurs: the Riemannian method from the low-band start scored 96.463% at filter learning rates 0.01 and 0.03, and 0.03 was used.
- **Runs not used in the tables.** Five full-length runs used settings from an earlier tuning pass whose results were replaced when the tuning was repeated:
  - Euclidean Gabor, low-band start, filter learning rate 0.01, seeds 0 and 1;
  - Euclidean Gabor, Mel start, filter learning rate 0.001, seeds 0 and 1;
  - QTU from the Mel start, filter learning rate 0.003, seed 0.

  They are kept in `results.jsonl` for completeness. GPU training is not bit-for-bit deterministic, so a repeated tuning run can rank close settings differently.
- **Order of the study.** The full-length comparison was run first. The limited-training conditions (Table I) were added after it showed no significant difference.
- **Re-implementations.** The sinc and LEAF-style frontends are re-implementations inside the shared pipeline, not the original SincNet and LEAF code.
- **Code that was not used for the letter.** The script also contains LibriSpeech speaker verification, other backbones, a hyperparameter ablation and frozen self-supervised baselines. These stages were not run for the letter.

## Results format

Each line of `results.jsonl` holds one run:

- `cfg`: the full configuration, including task, method, initialisation, seed, steps, learning rates, λ, target, data fraction and `test`. `test` is false for tuning runs, which are evaluated on the validation set only.
- Metrics: `test_acc`, `test_acc_babble10` and `test_acc_babble0` (accuracy in %, clean and with low-band babble at 10 and 0 dB), `val_acc`, `mean_shift_hz` and `max_fc`.
- `minutes`: training time.
- `key`: the run's identifier, which is also the name of its trajectory file.

## License

MIT; see `LICENSE`.
