<h1 align="center">HART: History-Assisted Response Transport for Online Startup Drift Compensation in Fibre-Optic Gyroscopes</h1>

<p align="center">
<a href="#abstract">Abstract</a> · <a href="#method-overview">Method</a> ·
<a href="#results">Results</a> · <a href="#installation">Installation</a> ·
<a href="#online-compensation">Run</a> · <a href="#training-and-evaluation">Training &amp; evaluation</a> ·
<a href="#checkpoint-and-licence">Licence</a>
</p>

We propose **History-Assisted Response Transport (HART)**, a method that combines historical calibrations with live temperature measurements to compensate for startup drift in fibre-optic gyroscopes.

## Abstract

Calibrating each gyroscope for every possible startup temperature profile is time-consuming.
HART learns a shared response operator across instruments and adapts it to each new startup
using the instrument’s own calibration records. The first 10 minutes of static angular-rate
and temperature measurements determine which historical responses to use and how to adjust
their initial states. The operator then updates the drift estimate every 10 seconds using
temperature alone. Across 148 static startups from six gyroscopes, HART achieved a
device-averaged MAE of **6.623 × 10⁻³ °/h** for one-minute residuals over minutes 10–90,
a **3.50% reduction** relative to WPMixer, the strongest baseline on this metric.

## Method overview

**Initialization.** HART compares the first 10 minutes of the current startup with
the same interval in each calibration record. It fixes the retrieval weights and
state adjustments once, before online compensation begins.

![HART calibration bank, static initialization and online compensation](assets/fig1-workflow.png)

*Fig. 1. From a bank of complete calibration records to online drift compensation.*

**Retrieval.** The history encoder maps each complete calibration function to a device descriptor
and an initial state. A shared prefix encoder compares the current start with
historical starts. It uses wavelet patch mixing inspired by
[WPMixer](https://doi.org/10.1609/aaai.v39i18.34156), implemented here in PyTorch
with a db2 filter bank.

**Response transport.** For each retrieved start, the operator propagates an adjusted state under the
incoming temperature sequence. It adds the historical reconstruction residual
scaled by `K / (K + 24)`, then combines these responses with the retrieval weights.
The default normalization uses three distinct calibrations near the minimum,
median and maximum initial temperature. Pass `scale_indices` to specify them.

![Thermal kernels, convolution and multiscale readout](assets/fig2-operator.png)

*Fig. 2. Sixteen device-conditioned kernels track the thermal response.
The multiscale readout uses the latest eight samples.*

## Results

The study used 100 calibration records, 51 validation records and 148 test starts
from six instruments. For each static test start, scoring subtracts the mean rate
over minutes 90–120 from the corrected rate over minutes 10–90. This reference
is computed offline. The default score averages six signed residuals per minute
before computing errors. `--native` scores each 10 s interval directly.
All error values below are in **10⁻³ °/h**. Each device has equal macro weight.

**Device-wise MAE · main experiment** — the supplied checkpoint corresponds to the HART row.

| Method | 054 | 058 | 067 | 082 | 128 | 220 | Macro |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Uncompensated | 12.733 | 10.440 | 7.538 | 7.983 | 3.337 | 2.778 | 7.468 |
| RF | **9.258** | 12.867 | 7.205 | 8.032 | 2.784 | 2.682 | 7.138 |
| LSTM | 9.705 | 10.886 | 7.225 | 7.938 | 3.382 | 2.604 | 6.957 |
| TCN | 9.869 | 10.465 | 7.237 | 7.911 | 3.079 | 2.639 | 6.867 |
| WPMixer | 10.006 | 10.564 | 7.155 | 7.931 | 2.888 | 2.636 | 6.863 |
| TimeXerMS | 10.691 | 11.120 | 7.370 | 7.922 | 3.025 | 2.711 | 7.140 |
| **HART** | 9.308 | **10.351** | **7.063** | **7.751** | **2.745** | **2.519** | **6.623** |

![Device-wise MAE and RMSE relative to the best baseline](assets/fig3-errors.png)

*Fig. 3. Cells show absolute errors. Colour shows the ratio to the lowest
baseline error for each device and metric.*

**Repeatability · separate six-run experiment** — mean ± sample standard deviation.
Mean rank averages MAE ranks over six instruments and six runs (1 is best).

| Method | Macro MAE | Macro RMSE | Mean rank |
|:--|--:|--:|--:|
| RF | 7.075 ± 0.046 | 8.964 ± 0.061 | 3.67 |
| LSTM | 7.099 ± 0.142 | 9.054 ± 0.193 | 4.19 |
| TCN | 6.904 ± 0.047 | 8.778 ± 0.060 | 3.42 |
| WPMixer | 6.895 ± 0.104 | 8.736 ± 0.144 | 2.97 |
| TimeXerMS | 7.276 ± 0.163 | 9.239 ± 0.191 | 5.25 |
| **HART** | **6.692 ± 0.068** | **8.439 ± 0.099** | **1.50** |

## Installation

Use Python 3.10 or 3.11 in a fresh environment. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The demo generates artificial signals in memory, prints the first five corrections
and completes 660 updates. The tests check streaming against batch replay, perturb
future temperatures, and exercise training and scoring on temporary synthetic CSVs.

The repository ships the HART implementation and one trained checkpoint.
The original measurements, calibration banks and noise traces remain private.
For a new instrument, supply its own calibration records. The five comparison
methods appear in the results below. Their training pipelines are outside this release.

## Online compensation

After initialization, each new **10 s temperature mean** produces a drift estimate in **°/h**.
Subtract it from the measured angular rate for that interval.

For each startup, prepare one CSV with the header `temperature_C,rate_dph`.
Each row contains two finite numbers averaged over the same successive 10 s interval.
Start at the beginning of the static observation, keep rows in time order and
resolve missing samples before use.

- **Bank** — at least three complete 720-row static calibrations from one device.
- **Query** — a separate run with 61–720 rows. Only the first 60 rate samples
  enter the estimator. Later rates are used to compute the compensated output.
- **Output** — a new CSV with `end_s,drift_dph,corrected_dph`. The first estimate
  corresponds to the interval ending at 610 s.

```bash
python demo.py --bank data/train/unit01 --query data/test/unit01/start.csv --output corrected.csv
```

For streaming, build a bank once and start a new session for each run.
Here `T_hist` and `y_hist` have shape `[K, 720]`, and `T0` and `y0` each contain 60 samples.

```python
from hart import Bank, load_model

bank = Bank(load_model(), T_hist, y_hist)
session = bank.start(T0, y0)
for temperature_C, rate_dph in stream:
    drift_dph = session.update(temperature_C)
    corrected_dph = rate_dph - drift_dph
```

For vectorized replay, call `bank.start(T0, y0).forecast(temperatures)` on a fresh
session. This leaves its state unchanged. Use `load_model(device="cuda")` for a CUDA device.

## Training and evaluation

Use disjoint startups across splits. Put the same instrument under the same
folder name in every split. Training reads only `train/`, `val/` and optional
`noise/`. Each validation and test record needs 720 rows.

```text
data/
  train/unit01/       # at least 3 complete CSVs per device
  val/unit01/         # validation starts for one or more training devices
  test/unit01/        # held-out starts to score
  noise/unit01.npy    # optional warm-state noise, shape [M, >=540] in deg/h
```

```bash
python train.py --data data --out runs/example --device cuda --seed 42
python evaluate.py --data data --weights runs/example/hart.safetensors
python evaluate.py --data data --native
```

Choose a new output directory for each run. Use `--device cpu` for CPU training.
To fine-tune the supplied model, add `--init weights/hart.safetensors --pretrain-steps 0`.
Omitting `--weights` during evaluation selects the supplied checkpoint.

The default schedule uses 4,000 pretraining updates with shifted historical views
and four online stages of 1,800 updates each. Pretraining selects by initial
temperature bins, falling back to the device average if all bins are empty.
A training query is excluded from
its two-record context. The first two stages sample devices uniformly. The last
two sample records uniformly and freeze the history encoder for latent-state
supervision. Every 300 online updates the validation score selects a checkpoint
for the next stage. The public loader uses local CSVs and optional noise arrays.
Reproducing the study's numbers requires the original records and splits.

## Checkpoint and licence

`weights/hart.safetensors` contains network tensors only.
SHA-256 `3d7ecf33652a55e514a0016e16e1957de6465090b24171613ac61eef997ad6b9`.

[MIT licence](LICENSE) · HART contributors
