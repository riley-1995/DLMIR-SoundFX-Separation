# DLMIR-SoundFX-Separation: Sound Effects Source Separation

Train and evaluate deep learning models for **semantic sound effect
source separation** using the Asteroid framework.

Current model: - Conv-TasNet (Asteroid)

Planned comparisons: - Demucs - Wave-U-Net

------------------------------------------------------------------------

# Repository Layout

One rule for navigating the tree: **if you can run it, it lives at the root;
if it is imported, it lives in `core/`.**

``` text
soundfx-separation/
├── core/                           # Shared library: imported, never run
│   ├── manifest.py                 # Source order, stem filenames, manifest I/O
│   ├── dataset.py                  # PyTorch Dataset loader
│   ├── models.py                   # Model construction and checkpoint loading
│   └── experiment.py               # Run ids, run directories, config snapshots, logging
│
├── preprocess.py                   # Manifest generation, splits, validation
├── train.py                        # Training script (Asteroid framework)
├── eval.py                         # Evaluation on the test set
├── compare.py                      # Table of finished runs, best first
│
├── conf/
│   └── convtasnet.yml              # One configuration file per architecture
│
├── data/
│   ├── clips/                      # Audio clips and stems
│   └── manifest.csv                # Dataset metadata
│
├── exp/<run_id>/                   # Per-run experiment artifacts
│   ├── config.yml                  # Run configuration and metadata
│   ├── best.ckpt                   # Best checkpoint (for resuming)
│   ├── last.ckpt                   # Last checkpoint (for resuming)
│   ├── best_model.pth              # Portable weights + architecture args
│   ├── predictions/                # Optional separated audio
│   ├── results.json                # Overall and per-source metrics
│   └── all_metrics.csv             # One row per clip and source
├── exp/latest_run.txt              # run_id of the most recent training run
│
├── logs/<run_id>/                  # Per-run training and evaluation logs
│   ├── train.log
│   ├── eval.log
│   └── events.out.tfevents.*       # TensorBoard scalars
│
├── tests/                          # pytest suite
│
├── run.sh
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

------------------------------------------------------------------------

# Setup

``` bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

------------------------------------------------------------------------

# Dataset Format

    data/
    └── clips/
        ├── clip000001_group000001/
        │   ├── mix.wav
        │   ├── gunshots.wav
        │   ├── explosions.wav
        │   ├── car_engine.wav
        │   └── glass_shattering.wav
        └── ...

Each clip directory must contain all five WAV files.

If a sound effect is absent, its stem **must still exist** and contain
silence with the same: - sample rate - duration - alignment

Do **not** normalize stems independently.

------------------------------------------------------------------------

# Manifest

`data/manifest.csv`

``` csv
clip_id,split,group_id,is_debug,has_gunshots,has_explosions,has_car_engine,has_glass_shattering
clip000001_group000001,train,group000001,1,1,0,1,0
clip000002_group000001,train,group000001,0,0,1,0,1
clip000003_group000002,val,group000002,0,1,1,0,0
```

`group_id` marks clips that share a background song. Splits are assigned
by group, so clips from the same song never appear in two splits.

------------------------------------------------------------------------

# Fixed Output Order

    Output   Source
  -------- ------------------
         0 Gunshots
         1 Explosions
         2 Car Engine
         3 Glass Shattering

This ordering must remain consistent everywhere. It is defined once, as
`SOURCE_NAMES` in [core/manifest.py](core/manifest.py), and everything
else — manifest columns, stem filenames, model outputs, metric names —
is derived from it.

------------------------------------------------------------------------

# Preprocessing

Initialize the manifest:

``` bash
python preprocess.py --config conf/convtasnet.yml --initialize
```

Create train / validation / test splits:

``` bash
python preprocess.py --config conf/convtasnet.yml --create-splits
```

Validate an existing dataset:

``` bash
python preprocess.py --config conf/convtasnet.yml --validate-only
```

------------------------------------------------------------------------

# Runs and `run_id`

Every training run gets its own identifier:

    <model>_<timestamp>[_<tag>]

-   `<model>` is `model.name` from the config, lowercased
    (`ConvTasNet` → `convtasnet`).
-   `<timestamp>` is the local start time as `YYYYMMDD_HHMMSS`.
-   `<tag>` is the optional `--tag` argument. Without it, the run id has
    no tag component.

``` bash
python train.py --config conf/convtasnet.yml --tag pretrained
# run_id = convtasnet_20260729_181500_pretrained

python train.py --config conf/convtasnet.yml
# run_id = convtasnet_20260729_181500
```

Each run writes its artifacts to `exp/<run_id>/` and its logs to
`logs/<run_id>/`, and records its id in `exp/latest_run.txt` so `eval.py`
can find it without arguments.

------------------------------------------------------------------------

# Configuration

One configuration file per architecture lives in `conf/`. The file is the
single source of truth: the code reads these keys without fallback
defaults, so a missing key fails loudly at startup rather than silently
training something else.

``` yaml
data:
  sample_rate: 16000
  chunk_seconds: 4.0
  silence_threshold: 0.000001    # below this, a stem counts as silent
  ...

model:
  name: ConvTasNet              # also the first part of the run id
  n_repeats: 3                  # any constructor argument may be listed here
  ...

training:
  batch_size: 4
  learning_rate: 0.0001
  early_stop_patience: 10
  ...

loss:
  objective: fixed_order_l1     # or fixed_order_sisdr
  silence_weight: 1.0

evaluation:
  save_predictions: true
  ...

preprocessing:
  train_fraction: 0.8
  debug_size: 12
  split_seed: 42
  ...

paths:
  exp_dir: exp                  # runs land in exp/<run_id>/
  logs_dir: logs                # logs land in logs/<run_id>/

run:
  seed: 42
```

`train.py` snapshots the configuration it actually ran with to
`exp/<run_id>/config.yml`, adding this run's identity to the `run:`
section:

``` yaml
run:
  seed: 42
  name: convtasnet_20260729_181500_baseline
  timestamp: 2026-07-29T18:15:00
  tag: baseline
  debug: false
  git_commit: abc1234
  config_source: conf/convtasnet.yml
```

Leaf key names are unique across sections (`eval_num_workers` rather than
a second `num_workers`, `split_seed` rather than a second `seed`,
`loss.objective` rather than a second `name`), which keeps every setting
individually addressable as a flag.

------------------------------------------------------------------------

# Training

``` bash
python train.py --config conf/convtasnet.yml
```

Tag a run:

``` bash
python train.py --config conf/convtasnet.yml --tag pretrained
```

Debug subset:

``` bash
python train.py --config conf/convtasnet.yml --debug
```

Pipeline check:

``` bash
python train.py --config conf/convtasnet.yml --debug --fast-dev-run
```

Change any hyperparameter without editing the file — every config key is
also a flag, and `--help` lists them all:

``` bash
python train.py --tag wider --n_filters 1024 --batch_size 8
python train.py --tag fast  --n_repeats 2 --epochs 5
```

A flag exists only if the key is present in the config file, so a typo
like `--n_filtres` is rejected instead of being silently ignored. To make
a new knob tunable, add it to `conf/convtasnet.yml` first.

Training writes `exp/<run_id>/config.yml` (the config it actually ran
with, overrides included), `best.ckpt` and `last.ckpt` for resuming, and
`best_model.pth` — weights plus the architecture arguments needed to
rebuild them, so evaluation never has to guess.

------------------------------------------------------------------------

# Evaluation

Evaluate the most recent run:

``` bash
python eval.py --config conf/convtasnet.yml
```

Evaluate a specific run:

``` bash
python eval.py --config conf/convtasnet.yml --run-id convtasnet_20260729_181500_pretrained
```

Or a specific checkpoint:

``` bash
python eval.py --config conf/convtasnet.yml --checkpoint exp/<run_id>/last.ckpt
```

Whole clips are scored, not excerpts, so no part of the test set goes
unmeasured. Two files land in the run directory: `results.json` with the
summary and `all_metrics.csv` with one row per clip and source.

## Reading the metrics

**`si_sdri_db` is the headline.** It is the improvement over handing the
mixture back unseparated, so it answers "did separation help?" — which
raw SI-SDR cannot, because an easy test set scores well without the model
doing anything. A model that changes nothing scores 0 dB.

Three conventions keep that number honest:

-   **Clips with a single active source are excluded** from the headline
    and reported under `single_source` instead. There is nothing to
    separate in them: the mixture already is the target, so the input
    score approaches infinity and a handful of such clips can move a mean
    by tens of dB.
-   **Median sits beside mean** for the same reason. When they disagree
    sharply, outliers are driving the mean.
-   **Silent sources are judged separately.** SI-SDR is undefined against
    a silent reference, so absent sources report the RMS of the output
    that should have been suppressed (`mean_silent_output_rms`) — which
    is also the instrument that catches a model collapsing to silence.

When `evaluation.save_predictions` is true, up to
`evaluation.max_prediction_examples` clips are written to
`exp/<run_id>/predictions/<clip_id>/` as `mixture.wav`,
`estimate_<source>.wav`, and `target_<source>.wav`.

------------------------------------------------------------------------

# Comparing Runs

``` bash
python compare.py                  # every evaluated run, best SI-SDRi first
python compare.py --sources        # add a column per source
python compare.py --group-by tag   # mean +/- std across seeds
python compare.py --csv out.csv
```

```
     tag  seeds  clips  si_sdri_db  si_sdr_db  si_sdri_db_std
baseline      3      3       3.944      1.277           0.198
   sisdr      3      3       3.438     -0.049           0.512
```

**Run at least three seeds before believing a difference.** The two rows
above differ by 0.5 dB with standard deviations of 0.2 and 0.5 — they
overlap, so that gap is noise, not a result:

``` bash
for s in 1 2 3; do python train.py --tag baseline --seed $s; python eval.py; done
python compare.py --group-by tag
```

Runs are comparable because they share one pipeline — same dataset, loss,
and metrics — and differ only in the configuration each was trained with.
A second architecture is a second file in `conf/`: set `model.name` to any
Asteroid model, or register a custom class in
[core/models.py](core/models.py).

------------------------------------------------------------------------

# Pipeline Script

``` bash
./run.sh            # validate the dataset, train, evaluate
./run.sh 1 baseline # train with --tag baseline, then evaluate that run
```

------------------------------------------------------------------------

# Tests

``` bash
pytest                  # everything
pytest -m "not slow"    # skip the tests that actually train a model
```

------------------------------------------------------------------------

# Notes

-   Keep all clips from the same background song in the same group.
-   Splits are stratified so every source appears in train, val, and
    test. A source too rare to reach all three is a hard error, not a
    silent `null` in your results table.
-   Mixtures are peak-normalized and every stem is divided by the same
    scalar, so levels are consistent across clips while the stems still
    sum to the mixture.
-   Runs are reproducible: `run.seed` seeds model initialization,
    shuffling, and the dataset's random crops, so the same config and
    seed give the same result.
-   Use the debug subset to verify the pipeline before launching long
    GPU jobs. `--debug` does not change the run id; it is recorded as
    `run.debug` in `exp/<run_id>/config.yml`.
-   `exp/<run_id>/` stores everything about one run: the resolved config,
    both checkpoints, evaluation results, and sample outputs.
-   `logs/<run_id>/` stores the training and evaluation logs plus
    TensorBoard events (`tensorboard --logdir logs`).
-   `exp/` and `logs/` are gitignored, so runs stay local.
