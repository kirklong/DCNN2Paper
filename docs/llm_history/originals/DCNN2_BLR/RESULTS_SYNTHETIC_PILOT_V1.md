# Synthetic BLR Pilot and Map-Scaling Results

## Current headline result: fresh independent-map scaling study

The mean-collapse repair was tested on a newly generated, preregistered 768-map dataset
with seed 314159. It contains 4,096 observations under the same survey-agnostic
dense-daily and seasonal-weekly campaign generator. One immutable physical-map split was
used for a nested data-size comparison: the control exposes 267 maps / 1,424 rows to
training, while the full condition exposes 534 maps / 2,848 rows. Both use exactly the
same 111-map / 594-row validation and 123-map / 654-row test partitions. No real BLR data
or published campaign epoch tables are used.

The architecture, objective, optimizer, seed, batch size, and 60-epoch budget were frozen
to the T16 correspondence-aware repair. Selection used validation only. The full-data
checkpoint was frozen at epoch 56, evaluated on the fresh held-out test exactly once, and
the test split was then retired.

### Controlled validation comparison

| metric | 267 training maps | 534 training maps | size effect |
|---|---:|---:|---:|
| Mass-weighted W1 | 10.2661 d | 8.4592 d | 17.60% lower |
| Mean-target improvement | 67.54% | 73.06% | +5.52 points |
| Velocity-centroid correlation | 0.9183 | 0.9305 | +0.0122 |
| Prediction/target variance ratio | 0.3962 | 0.4729 | +0.0767 |
| Modes containing 90% of prediction variance | 7 | 10 | +3 |

Doubling the number of independent physical maps materially helps. It improves validation
W1 by more than the preregistered 5% threshold and improves variance ratio by more than the
independent +0.02 threshold. The full train/validation variance ratios are 0.4714/0.4729,
so the improvement is not a train-validation diversity gap.

### One-time fresh held-out result

| metric | frozen 534-map model | desired gate |
|---|---:|---:|
| Model mass-weighted W1 | 9.2246 d | — |
| Mean-target baseline W1 | 30.7608 d | — |
| Improvement over mean target | 70.01% | >=30% — PASS |
| Velocity-centroid correlation | 0.9204 | >0.6 — PASS |
| Prediction/target variance ratio | 0.4688 | >0.3 — PASS |

The repaired model now clears every locked gate on a genuinely fresh held-out set. For
historical context, the original T09 model reported W1 16.2591 d and variance ratio 0.1007
on the different, now-retired pilot split; those values are not a paired comparison to the
fresh test. Under the preregistered rule, the mean-collapse stop-ship issue is resolved for
the present synthetic, survey-agnostic paper scope and larger production scaling is
unblocked.

### Fresh-test stratified W1 and error diagnostics

| stratum | W1 (d) |
|---|---:|
| Dense-daily | 4.1595 |
| Seasonal-weekly | 14.1975 |
| Short tier | 5.0766 |
| Long tier | 21.2240 |
| Parametric family | 9.0162 |
| Disk-wind family | 9.7896 |
| Cloud family | 8.8679 |
| Baseline under 1 yr | 4.1595 |
| Baseline 1–3 yr | 16.2585 |
| Baseline over 3 yr | 13.4480 |
| Line-core S/N under 30 | 13.6171 |
| Line-core S/N 30–60 | 9.2745 |
| Line-core S/N over 60 | 4.1537 |

The shared positivity limiter activates for 9.33% of fresh test observations. Line
residual coverage is 68.27% within 1 sigma and 95.45% within 2 sigma; continuum coverage
is 68.20% and 95.44%. Both generated figures were visually inspected. The inversion panel
contains three cadence/noise siblings of the first held-out physical map and should be
interpreted as a repeatability example, not as a three-map diversity montage; the test was
not rerun to alter presentation after unblinding.

### Fresh-study artifacts

The frozen full-data model is 6,260,972 bytes with SHA-256
`d4edf9409389fcabcd5565f2c8762cf0884bfefade5e67e75e8824cf684668df`.
The one-time test outputs under `artifacts/blr_map_scaling_v1/test/` are:

- `RESULTS_SYNTHETIC_PILOT_V1.md`: 1,175 bytes, SHA-256
  `a58ddda67574a41471801ca08a8cd751fc61771bdda3e77211b3f7639dae07ec`;
- `evaluation_metrics.jld2`: 412,390 bytes, SHA-256
  `e54ac11884e02a05742be1e689284d9c3bc8e65557cf38a198b6eed5920257ca`;
- `representative_inversions.png`: 80,501 bytes, SHA-256
  `1fc1937da899ca2ad4ab2096bc650581a9b4ab99c3abcec98e8a662e0357c11c`;
- `centroid_recovery.png`: 154,181 bytes, SHA-256
  `e8266eae6b4a9de832f86b3b13dccb0f946225051efa5fe903994ceb71ef0f8f`.

## Original 384-map pilot (historical precursor)

### Configuration

- Seed 42; 384 physical maps and 2,048 crossed observations.
- 256 short-tier maps, each crossed with four dense-daily and two seasonal-weekly
  realizations; 128 long-tier maps, each crossed with four seasonal-weekly realizations.
- Exactly 1,024 dense-daily and 1,024 seasonal-weekly observations.
- Physical-map split: 1,424 training, 288 validation, and 336 test observations with no
  crossed siblings shared between splits.
- Selected model: local 2D head with 8 features, `max_channels=16`, batch size 8, moment
  scale 0.02, contrast weight 2, variance-floor weight 5, and covariance-floor weight 2.
  The 60-epoch GPU run selected epoch 51 by validation W1.
- Selection used validation only. The frozen checkpoint passed validation gates at W1
  10.1433 d, centroid correlation 0.9021, and variance ratio 0.3324, then the held-out test
  split was evaluated exactly once.
- No real BLR data or published campaign epoch tables are used.

### Headline held-out results

| metric | selected repair | original T09 model | desired gate |
|---|---:|---:|---:|
| Model mass-weighted W1 | 11.8421 d | 16.2591 d | — |
| Mean-target baseline W1 | 30.6913 d | 30.6913 d | — |
| Improvement over mean target | 61.42% | 47.02% | ≥30% — PASS |
| Velocity-centroid correlation | 0.8805 | 0.8160 | >0.6 — PASS |
| Prediction/target variance ratio | 0.2975 | 0.1007 | >0.3 — FAIL |

The repair reduces W1 by 27.2% relative to the original trained model, improves centroid
ordering, and increases predicted population variance by almost a factor of three. It
therefore materially mitigates mean collapse. Under the locked strict rule, however, the
test variance ratio misses the >0.3 gate by 0.0025. This pass/pass/fail result is retained
as measured: the threshold is not rounded down, and no further tuning or repeat test
evaluation is performed.

### Stratified mass-weighted W1

| stratum | selected repair W1 (d) | original T09 W1 (d) |
|---|---:|---:|
| Dense-daily | 6.4275 | 8.6601 |
| Seasonal-weekly | 17.2568 | 23.8581 |
| Short tier | 7.5786 | 11.1981 |
| Long tier | 24.6329 | 31.4420 |
| Parametric family | 12.6409 | 18.0927 |
| Disk-wind family | 12.5466 | 17.3468 |
| Cloud family | 10.3389 | 13.3378 |
| Baseline under 1 yr | 6.4275 | 8.6601 |
| Baseline 1–3 yr | 15.5760 | 21.2817 |
| Baseline over 3 yr | 17.6991 | 24.5361 |
| Line-core S/N under 30 | 18.3945 | 23.6147 |
| Line-core S/N 30–60 | 11.2685 | 16.2011 |
| Line-core S/N over 60 | 5.3938 | 7.8263 |

Every reported stratum improves. The cadence contrast remains intentionally broad rather
than tied to STORM, SAMP, or another specific survey; weekly, low-S/N, and long-tier cases
remain the hardest.

### Forward and error-model diagnostics

- Median correlation between encoded response ratios and observed line-variability ratios:
  0.9944.
- Shared positivity limiter activated for 11.61% of held-out observations.
- Line residual coverage: 68.26% within 1σ and 95.47% within 2σ.
- Continuum residual coverage: 68.13% within 1σ and 95.44% within 2σ.

The residual coverage closely matches nominal Gaussian coverage, supporting the new
heteroscedastic uncertainty generator. The ratio correlation confirms that the forward
model and loader preserve velocity-channel response amplitudes instead of normalizing each
channel independently.

### Original decision (superseded by the fresh scaling study)

At this stage, the original architecture/loss collapse was substantially repaired, but
production scaling was not unblocked under the preregistered all-gates rule. Because the
training and validation
variance ratios pass while the one-time test ratio narrowly fails, any continuation must
use a newly generated, preregistered dataset with a fresh held-out split. The next valid
experiment is a controlled increase in independent physical transfer functions—not more
cadence/noise replicas and not further tuning against this test set.

### Original-pilot artifacts

The selected model and evaluation outputs are intentionally ignored by Git under
`DCNN2_BLR/artifacts/blr_collapse_v1/`. The frozen model SHA-256 is
`5798e4df42eec76c6b110cca0565b2cfe3c1645fc199330a8e7c5ef7614fa0de`.
The one-time evaluation produced:

- `selected_test/RESULTS_SYNTHETIC_PILOT_V1.md`: 1,174 bytes, SHA-256
  `99532945d9fc86f71d5873f08748f2b64a126a68aae172e676d3229d03c3985d`;
- `selected_test/evaluation_metrics.jld2`: 228,854 bytes, SHA-256
  `7843aab966c34cc277f2e1a306391fce8f5ddcfa1ffce5167612f6a180e2649c`;
- `selected_test/representative_inversions.png`: 59,202 bytes, SHA-256
  `74fc20f987f337c88ba0cd4411b1bf4e88b75d29643e153ba9c0c5dc0783b508`;
- `selected_test/centroid_recovery.png`: 171,436 bytes, SHA-256
  `ab0794da2240f88c6adfc00226506b44b52e6cf696b93ef9c187dbcb6514d501`.
