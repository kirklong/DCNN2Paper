# DCNN2_BLR Current Plan and Progress

**Status:** active implementation plan  
**Scope owner:** Kirk  
**Plan locked:** 2026-08-18  
**Integration base:** `main`  
**Rule:** this file is the authoritative cross-model handoff for the synthetic BLR pilot.

## Mission and scope boundary

Build one DCNN2-based model that recovers synthetic velocity-delay maps from a mixture of
campaign-inspired observing conditions. The paper demonstration uses held-out synthetic
test samples only.

In scope:

- Analytic dense-daily and seasonal-weekly observing campaigns with variable baselines.
- Explicit heteroscedastic line and continuum uncertainties.
- Parametric virial, BLR.jl disk-wind, and BLR.jl cloud transfer-function families.
- A crossed synthetic dataset, 2D `(lag, velocity)` output head, training, and evaluation.

Out of scope until Kirk explicitly expands it:

- Downloading or fitting published STORM/SAMP/3C 273 epoch/error tables.
- Ingesting or inverting any real spectrum or lightcurve.
- Campaign-specific categorical inputs or campaign-specific models.
- Posterior/flow heads, ensembles, and production scaling beyond the pilot.

## Locked scientific and tensor contracts

### Grids and lag tiers

- Input grid: `t = 0:1:3652` days (`nT = 3653`; approximately ten years).
- Velocity grid: 51 centers from -10,000 to +10,000 km/s.
- Output lag grid: `tau = -8:1:250` days (`nT_out = 259`, `nT_neg = 8`).
- Short tier: `tau99 <= 80 d`; long tier: `80 < tau99 <= 250 d`.
- At least 98% of every accepted native transfer-function mass must lie in the output
  window.

### Campaign priors

- `dense_daily`: baseline `Uniform(120, 300)` d, conditioned on `baseline >= 3*tau99`;
  spectroscopic median cadence log-uniform over 0.8--1.5 d; continuum cadence 0.5--1.2 d;
  weather thinning 5--15%; zero to two additional 3--10 d outage blocks.
- `seasonal_weekly`: baseline log-uniform over 2--10 yr, conditioned on
  `baseline >= 3*tau99`; spectroscopic cadence 5--10 d; continuum cadence 2--7 d;
  180--280 d annual seasons; weather thinning 10--25%.
- Long-tier maps receive seasonal-weekly campaigns only. Regime is evaluation metadata,
  not an input feature.

### Error priors

- Dense line-core S/N: log-uniform 30--100; weekly line-core S/N: 15--60.
- Dense continuum S/N: log-uniform 50--200; weekly continuum S/N: 30--100.
- Independent noise combines a photon-like term and a read-noise floor, solved from the
  sampled core S/N and a read-variance fraction drawn from `Uniform(0.1, 0.5)`.
- Per-epoch throughput multiplies independent sigmas by a mean-one lognormal draw with
  `sigma_ln = 0.25`.
- A spectrum-wide multiplicative calibration draw is shared by all velocity channels:
  0.5--2% dense or 1--5% weekly. Reported sigma includes its marginal contribution while
  the simulated residual retains the shared covariance.

### Inputs and targets

`X` has shape `(3653, 158, batch)`:

| channels | content |
|---|---|
| 1--51 | line flux, centered and divided by observed integrated mean-line flux |
| 52--102 | corresponding normalized 1-sigma uncertainties |
| 103 | spectroscopy observation mask |
| 104 | continuum fractional-flux fluctuation |
| 105 | continuum fractional 1-sigma uncertainty |
| 106 | continuum observation mask |
| 107 | campaign-window mask (one through the baseline, zero afterward) |
| 108--158 | noisy observation-derived normalized mean line profile |

- Multiple observations in one day are inverse-variance combined.
- Gaps no longer than three sample-specific median cadence intervals may be linearly
  interpolated under a zero observation mask. Seasonal gaps and post-baseline tails stay
  exactly zero. Sigma channels are zero where their observation masks are zero.
- `Y_tf` has shape `(259, 51, batch)` and is normalized once per entire map so
  `sum(Y_tf) = 50`. Velocity channels are never normalized independently.
- `Y_drv` has shape `(3653, 2, batch)`: noiseless centered driver plus validity mask.
- Split physical `tf_id` values, never observation rows, so crossed siblings cannot leak.

### Forward response

- Use the existing 50/50 DRW/broken-power-law driving machinery with
  `log10(M_BH/M_sun) ~ Uniform(6.5, 9.0)` and `z = 0`.
- `Psi_response` has one global unit area while retaining all velocity-channel area ratios.
- Draw one shared response strength `kappa` from the existing 0.3 dex lognormal prior,
  clipped to `[0.25, 4]`.
- Render in integrated-line-flux units:

  `F_v(t) / S_line = P_v + kappa * (Psi_response_v * deltaC)(t)`.

- If necessary, cap `kappa` once using the most restrictive `(time, velocity)` cell so
  every channel stays above 5% of its mean profile. Never renormalize or cap channels
  independently, and never multiply the response by `P_v` a second time.

### Pilot schedule

- 384 physical maps: 256 short-tier and 128 long-tier, balanced across the three families
  within one sample.
- Each short map: four dense and two weekly realizations.
- Each long map: four weekly realizations.
- Total: 2,048 observations, exactly 1,024 dense and 1,024 weekly.
- Seed 42; stratified physical-map split 70/15/15 for train/validation/test by family and
  lag tier.
- Production size is a post-pilot decision, not an implementer choice.

## Coordination protocol

1. Read this file before taking a task. Do not rely on the historical `PLAN.md` for active
   scope.
2. Claim a task by filling its Actor, Branch, Base commit, and Started fields in a
   ledger-only commit before changing implementation files.
3. Work on the named `blr-v1-NN-slug` branch. Do not mix unrelated Rubin/scaling work.
4. A task is complete only after its acceptance command exits zero. Record the exact
   command and concise result.
5. Commit implementation and tests first. Then use a ledger-only commit to check the task
   and record the implementation commit hash. This avoids the self-referential commit-hash
   problem.
6. Do not rewrite earlier decision or execution records. Add a dated amendment explaining
   any correction or approved deviation.
7. For large untracked artifacts, record the absolute or repo-relative path, byte size, and
   SHA-256 hash.

## Task checklist

- [x] T00 - Shared ledger and documentation redirect
- [x] T01 - Common grids, layouts, normalization, and invariant tests
- [x] T02 - Three-family transfer-function generation and pool
- [x] T03 - Analytic cadence and uncertainty simulator
- [x] T04 - Amplitude-preserving forward model and crossed canonical dataset
- [x] T05 - Tensor cache, loader, split logic, and stop-ship audit
- [x] T06 - Two-dimensional model head
- [x] T07 - BLR losses and augmentation
- [x] T08 - Training entry point and end-to-end smoke test
- [x] T09 - 384-map / 2,048-observation pilot and synthetic evaluation
- [x] T10 - Mean-collapse diagnosis and fixed-data experiment design
- [x] T11 - Contrast-preserving and variance-floor loss ablations
- [ ] T12 - Expressive local-2D output-head ablation
- [ ] T13 - Controlled GPU comparison on the validation split
- [ ] T14 - Selected repair retraining and one-time held-out test
- [x] T31 - Nested 1D-conserving image-loss experiment
- [ ] T32 - Signed-lag morphology expansion and split-safe hybrid dataset

## Task execution records

### T00 - Shared ledger and documentation redirect

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-00-plan-ledger`
- Base commit: `715d4ad8a2473f48bfea8e8ace14c55536ef0a07`
- Started: 2026-08-18
- Intended changes: create this ledger first; then point README and historical PLAN to it.
- Acceptance: ledger is committed before any implementation or redirect edit.
- Implementation commit: `17a3946` (ledger created before every redirect or code edit)
- Validation/evidence: first commit on the branch contains exactly one new file,
  `DCNN2_BLR/CURRENT_PLAN_AND_PROGRESS.md`; README/PLAN redirects were added afterward.
- Deviations/blockers:

### T01 - Common grids, layouts, normalization, and invariant tests

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-01-common`
- Base commit: `bc217d5649a50d6956798bd4711216fc499d3aa1`
- Started: 2026-08-18
- Intended changes: `blr_common.jl` and invariant tests.
- Acceptance: `julia --project=. DCNN2_BLR/test_blr_common.jl` exits zero.
- Implementation commit: `b46357b`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_common.jl` passed 26/26
  tests and printed `BLR_COMMON TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T02 - Three-family transfer-function generation and pool

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-02-tf-pool`
- Base commit: `e91d39054a4dc27d99f86f34c20f4bed8898132f`
- Started: 2026-08-18
- Intended changes: parametric, disk-wind, and cloud maps; tiering; resumable pool CLI.
- Acceptance: family/tier counts, normalization, finite-value, and mass-window tests pass.
- Implementation commit: `5fa8507`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_tf.jl` passed 68/68
  tests across all three families and both lag tiers, including parts-file resume, and
  printed `BLR_TF TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T03 - Analytic cadence and uncertainty simulator

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-03-campaigns`
- Base commit: `bedf925126d511f62b1c1aadf37f5142cc0ab87a`
- Started: 2026-08-18
- Intended changes: dense/weekly epoch draws, errors, observation binning, diagnostics.
- Acceptance: cadence-prior, baseline, mask/sigma, covariance, and residual-coverage tests pass.
- Implementation commit: `0b0be6f`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_campaigns.jl` passed
  34/34 tests covering deterministic epochs, baseline/cadence priors, correlated calibration
  noise, S/N behavior, standardized residuals, binning, masks, and zero tails; printed
  `BLR_CAMPAIGN TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T04 - Amplitude-preserving forward model and crossed canonical dataset

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-04-crossed`
- Base commit: `d7ec3e05a747987a69328b53886f72c9b3a07aaa`
- Started: 2026-08-18
- Intended changes: driving, response rendering, compact JLD2 schema, deterministic crossing.
- Acceptance: convolution, padding, ratio-observability, resume, and pilot-schedule tests pass.
- Implementation commit: `533a0be`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_forward.jl` passed
  21/21 tests, including delta convolution, shared positivity limiting, response-ratio
  observability, the exact 2,048-row pilot schedule, canonical JLD2 round-trip, and
  parts-file resume; printed `BLR_FORWARD TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T05 - Tensor cache, loader, split logic, and stop-ship audit

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-05-loader`
- Base commit: `2a114beee7af1b67eab452ed522b8c82786fabac`
- Started: 2026-08-18
- Intended changes: chunked HDF5 tensor cache, streaming loader, physical-map split, audit CLI.
- Acceptance: cache provenance, deterministic split, no-leakage, tail, sigma, and corruption
  self-tests pass.
- Implementation commit: `25916f0`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_loader.jl` passed
  18/18 tests, including streamed chunked-cache construction, provenance verification,
  physical-map split isolation, global target normalization, tail/mask invariants,
  observation-derived profile channels, corruption detection, and batch iteration; printed
  `BLR_LOADER TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T06 - Two-dimensional model head

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-06-model`
- Base commit: `d5726d7b8a99f7cf73f0bedc94456adb126b70b2`
- Started: 2026-08-18
- Intended changes: BLR-local factorized `(lag, velocity)` head using existing DCNN2 builders.
- Acceptance: CPU forward/gradient/save-load test passes; Rubin model behavior is unchanged.
- Implementation commit: `5e27b6d`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_model.jl` passed
  12/12 tests on CPU, including positive globally normalized 2D output, output/driver
  shapes, finite nonzero gradients, exact state reconstruction, and a forward regression
  through the pre-existing one-dimensional builder; printed `BLR_MODEL TESTS PASSED`;
  `DCNN.jl` has no task diff and `git diff --check` passed.
- Deviations/blockers:

### T07 - BLR losses and augmentation

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-07-loss-augment`
- Base commit: `01c1cb154574b1153aa1d86d76d1bca482841c03`
- Started: 2026-08-18
- Intended changes: mass-weighted W1, velocity regularization, equal-sample driving loss,
  spectroscopy-aware augmentation.
- Acceptance: hand-checked loss values, gradient, mask, and no-op augmentation tests pass.
- Implementation commit: `7305959`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_losses.jl` passed
  9/9 tests, including hand-checked channel weights, shifted-delta mass-weighted W1,
  velocity regularizers, equal-per-sample masked driver loss, and a full finite model
  gradient; printed `BLR_LOSS TESTS PASSED`. `julia --project=.
  DCNN2_BLR/test_blr_augment.jl` passed 30/30 tests for coherent epoch/velocity dropout,
  immutable profile/window channels, binary masks, caller immutability, and zero-knob
  identity; printed `BLR_AUGMENT TESTS PASSED`; `git diff --check` passed.
- Deviations/blockers:

### T08 - Training entry point and end-to-end smoke test

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-08-train-smoke`
- Base commit: `be510c8be15a8166fa1471dbe2684cd240ed9e5e`
- Started: 2026-08-18
- Intended changes: training CLI, checkpoint/autostop, one-command synthetic smoke pipeline.
- Acceptance: tiny two-regime dataset trains for two epochs, reloads identically, predicts,
  plots, and prints `SMOKE TEST PASSED`.
- Implementation commit: `bd55c81`
- Validation/evidence: `julia --project=. DCNN2_BLR/smoke_test_blr.jl` exited zero.
  The startup audit printed nonuniform velocity-mass ratios, 0.2852 spectroscopy-mask
  coverage, and an 8/2/2 leak-free physical split. Two epochs completed with train losses
  3.869730/3.821762 and validation mass-weighted W1 1.477527/1.478499 d; checkpoint reloads
  reproduced the metric, predictions and a four-panel plot were written, and the script
  printed `SMOKE TEST PASSED`; `git diff --check` passed.
- Smoke artifacts: `/tmp/jl_QND5ju/` (cache 275,376 bytes,
  SHA-256 `a9d84c1dda68edbe6fed96d051ae10a9c34571b6c1aafc7bb54a605de79b0eb7`;
  checkpoint 211,881 bytes,
  SHA-256 `6ce8ac56e39635a41881d7b87dd8d4578c59231034b2060546e03134b0dd7b9e`;
  plot 34,821 bytes,
  SHA-256 `d923528c6d7e7760b68b2a2bb7983aebe0228c734cd29c9c329d36b2a70e6b6a`).
- Deviations/blockers:

### T09 - 384-map / 2,048-observation pilot and synthetic evaluation

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-09-pilot-eval`
- Base commit: `f3945c98c8247969c1821d8b780605491274eb5e`
- Started: 2026-08-18
- Intended changes: generate pilot, train one member, evaluate by family/regime/tier/span/SNR,
  and produce representative inversion figures and a results report.
- Acceptance: no audit failures; report mean-target improvement, centroid correlation,
  prediction/target variance ratio, positivity-limit fraction, and error coverage. Desired
  gates are >=30% W1 improvement, centroid correlation >0.6, and variance ratio >0.3.
- Implementation commits: `87d3652` (pilot/evaluation pipeline and portable checkpoints),
  `3e886a0` (CUDA validation, device-aware evaluation, measured report, and final fixes).
- Validation/evidence:
  - `julia --project=. DCNN2_BLR/check_blr_cache.jl
    DCNN2_BLR/artifacts/blr_pilot_v1/tensor_cache_2048.h5 --self-test` passed for 2,048
    rows and 384 unique physical maps; median encoded-response/observed-variability ratio
    correlation was 0.994365; the deliberate per-channel-normalization corruption was
    detected.
  - Dataset counts: family codes 684/682/682, short/long observations 1,536/512,
    dense/weekly observations exactly 1,024/1,024, and train/validation/test rows
    1,424/288/336 with physical-map split isolation.
  - Host CUDA test identified an RTX 5070 Ti Laptop GPU (12,227 MiB), CUDA 5.9.7 was
    functional, and `julia --project=. DCNN2_BLR/test_blr_gpu.jl` passed 5/5 tests with
    scalar indexing disabled: forward, gradient, optimizer update, and nonzero
    spectroscopy augmentation all ran on GPU.
  - The production BLR model (`max_channels=16`, velocity rank 12, batch 8) trained for
    20 epochs on GPU. Best validation mass-weighted W1 was 17.270860 d at epoch 20.
    GPU evaluation on all 336 held-out observations produced the committed
    `RESULTS_SYNTHETIC_PILOT_V1.md`; `julia --project=. DCNN2_BLR/test_blr_eval.jl`
    passed 6/6 metric tests.
  - Test W1 was 16.2591 d versus 30.6913 d for the mean-target baseline (47.02%
    improvement, PASS); velocity-centroid correlation was 0.8160 (PASS); prediction/target
    variance ratio was 0.1007 (FAIL). Positivity limiting affected 11.61% of test rows.
    Line residual coverage was 68.26%/95.47% within 1/2 sigma and continuum coverage was
    68.13%/95.44%.
- Artifacts/hashes (all under `DCNN2_BLR/artifacts/blr_pilot_v1/`, ignored by Git):
  - `tf_pool_384.jld2`: 48,703,162 bytes; SHA-256
    `b5d699f970f1b0ecc539e3c17c3e93f49c5a9d0e540b9c2c30bbc70a592641fb`.
  - `crossed_2048.jld2`: 511,144,811 bytes; SHA-256
    `f16fe4f7aa496ca091b51c8d7fe272cef05ca840853623549b4661e70cfe7b08`.
  - `tensor_cache_2048.h5`: 372,921,527 bytes; SHA-256
    `248888f11f69458865718713c3941034f36b739a2fedd7b17e4cfbea82a7ae04`.
  - `models/member_001/model_final.jld2`: 6,287,343 bytes; SHA-256
    `a719b979938ea9245fcf08c828233b36702b719f93fbae0c613eb8ea02ea7ab0`.
  - `evaluation/evaluation_metrics.jld2`: 228,854 bytes; SHA-256
    `320e40fc2c1f853b318f9dcf8de67325df0e1db9970301d408fcdfce7a1fbc3a`.
  - `evaluation/representative_inversions.png`: 67,750 bytes; SHA-256
    `ecb8f6bd8833b213dfa60f67ea8981a296b064f8c4e819fca42e3c82ac8ec229`.
  - `evaluation/centroid_recovery.png`: 155,491 bytes; SHA-256
    `551adf24c1f4bcf6692f49d7d9bd6d2355621dea1506fa1257204bdbf1fa3611`.
- Deviations/blockers: the managed sandbox could not reach the NVIDIA driver, so CUDA
  validation/training/evaluation were run with approved host-driver access. Two of three
  desired scientific gates passed. The variance-ratio gate failed; this is a measured
  residual-collapse finding, not hidden or treated as an implementation/audit failure.

## Phase 2: mean-collapse repair plan

The pilot's 0.1007 prediction/target variance ratio is now the blocking scientific issue.
This phase does not regenerate or enlarge the dataset. It tests three concrete hypotheses
while holding the data, physical split, initialization seed, shuffle sequence, and training
budget fixed:

1. **Loss-scale dominance:** squared lag-moment terms are in day units and may dominate the
   map/transport objectives, rewarding a population-average shape. First measure every loss
   component on the saved checkpoint. Make moment weights configurable and test a reduced
   moment scale; do not silently change the baseline defaults.
2. **Weak sample-contrast signal:** global MSE on a 13,209-bin normalized map is numerically
   small. Add an optional batch-centered contrast loss that matches each prediction's
   deviation from the batch mean to the corresponding target deviation, normalized by the
   true batch variance. Add a separately optional variance-floor hinge, but never use the
   variance term alone because arbitrary prediction noise could satisfy it.
3. **Velocity bottleneck:** the current head has one learned rank-12 velocity basis shared
   by every object. Add an alternative local 2D head with factorized lag and velocity
   convolutions, preserving positivity and one global map normalization. Keep the existing
   low-rank head as the exact control.

Experimental controls and promotion rules:

- Reuse `tensor_cache_2048.h5` and its recorded SHA-256; no split or target changes.
- Use seed 42, member initialization seed 7919, batch size 8, `max_channels=16`, and the
  same 20-epoch budget unless a smoke/OOM test requires a documented adjustment.
- Run one-factor-at-a-time validation ablations: loss-only, head-only, then combined only if
  justified. Checkpoint selection remains validation mass-weighted W1.
- Compare validation W1, centroid correlation, prediction/target variance ratio, and
  per-regime/tier results. Do not tune repeatedly on the held-out test split.
- Promote a repair only if validation variance ratio exceeds 0.3, centroid correlation
  stays above 0.6, and W1 improvement over the validation mean-target baseline remains at
  least 30%. Evaluate the held-out test split once for the selected configuration.
- Continue to prohibit production scaling and real-data inversion during this phase.

### T10 - Mean-collapse diagnosis and fixed-data experiment design

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-10-collapse-diagnostics`
- Base commit: `87095692b30853dbb17a50673a019b7dbbf2d0c9`
- Started: 2026-08-19
- Intended changes: loss-component diagnostic CLI, split-selectable diversity evaluation,
  and a baseline diagnostic report using the fixed pilot checkpoint.
- Acceptance: diagnostic reports finite component magnitudes and validation W1/centroid/
  variance metrics without reading test rows; unit tests verify split selection.
- Implementation commit: `2a361c2`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_collapse_diagnostic.jl`
  passed 7/7 tests, including exact component-sum equality with the production objective
  and rejection of test-split diagnostics. The validation-only GPU diagnostic measured W1
  17.270789 d, centroid correlation 0.763173, variance ratio 0.086742, and normalized
  centered-contrast MSE 1.013733. Per-channel and integrated moment terms contributed
  136.35668 and 48.654201 of the 188.58299 TF objective; predictions required 4 modes for
  90% variance versus 17 target modes. Findings and repair choices are committed in
  `COLLAPSE_DIAGNOSTIC_BASELINE.md`.
- Artifacts: `artifacts/blr_collapse_v1/baseline/COLLAPSE_DIAGNOSTIC_VALIDATION.md`
  (1,893 bytes; SHA-256
  `e41e1b72f74894260c261cc1ee629ca0f855cca5d3bb86b8b5e793409f0c18d4`) and
  `collapse_diagnostic_validation.jld2` (184,554 bytes; SHA-256
  `44f91f670d373cf317f7f00ceb1551dfde3673711aef5cc50a838ee6b1634fe5`).
- Deviations/blockers:

### T11 - Contrast-preserving and variance-floor loss ablations

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-11-collapse-loss`
- Base commit: `e4bf977de09f58fc120fbb02804048e512d910a7`
- Started: 2026-08-19
- Intended changes: configurable moment scale, normalized batch-contrast loss, optional
  variance-floor hinge, CLI/config persistence, and CPU/CUDA tests.
- Acceptance: hand-checked collapse/identity cases and finite GPU gradients pass; all new
  weights default to the exact T09 behavior.
- Implementation commit: `84baa63`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_losses.jl` passed 16/16
  tests, including identity, full-collapse, halfway-recovery, variance-ratio, variance-hinge,
  and finite full-model-gradient cases. `test_blr_collapse_diagnostic.jl` passed 7/7 and
  retained exact production-loss/component equivalence. `test_blr_training_config.jl`
  passed 7/7 CLI/default checks. With scalar indexing disabled,
  `julia --project=. DCNN2_BLR/test_blr_gpu.jl` passed 5/5 using nonzero moment-scale,
  contrast, and variance-floor controls through CUDA forward/gradient/update.
- Deviations/blockers: legacy behavior remains the default (`moment_scale=1`, contrast and
  variance-floor weights zero). The first controlled loss-only proposal is
  `moment_scale=0.02`, `contrast_weight=2`, `variance_floor_weight=5`, and floor ratio 0.3;
  these are experiment settings, not promoted defaults.

### T12 - Expressive local-2D output-head ablation

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-12-local2d-head`
- Base commit: `75f73b0216e889559ac444af9eea0930fb530284`
- Started: 2026-08-19
- Intended changes: optional factorized-convolution local 2D head, portable config/state,
  and output/gradient/save-load tests alongside the unchanged low-rank control.
- Acceptance: CPU and CUDA tests pass; both heads produce positive globally normalized
  `(259, 51, batch)` maps and old checkpoints remain loadable.
- Implementation commit: `b633788`
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_model.jl` passed 19/19
  tests covering positive globally normalized output, finite/nonzero CPU gradients,
  local-head save/load, the unchanged low-rank control, and reconstruction of a T09-T11
  checkpoint record that lacks the new head fields. `test_blr_training_config.jl` passed
  11/11 CLI/default checks. With CUDA scalar indexing disabled,
  `julia --project=. DCNN2_BLR/test_blr_gpu.jl` passed 5/5 local-head forward, gradient,
  optimizer-update, and augmentation tests on the NVIDIA GPU.
- Deviations/blockers: the low-rank head remains the default so old experiments are not
  silently reinterpreted. The local head is selected explicitly with
  `--head_type local2d --head_features 8`; its only normalization is global over the full
  lag-velocity map.

### T13 - Controlled GPU comparison on the validation split

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-13-collapse-ablation`
- Base commit: `f486999aa24870d1abb51010688d737c17a0a8cd`
- Started: 2026-08-19
- Intended changes: reproducible runner and results table for baseline, loss-only,
  head-only, and justified combined variants on the fixed validation split.
- Acceptance: exact configs, histories, hashes, wall times, and validation metrics are
  recorded; no variant selection uses held-out test metrics.
- Implementation commit: `11ceb09`
- Validation/evidence: `test_blr_collapse_ablation.jl` passed 22/22 locked-design and
  promotion-rule checks; `test_blr_collapse_diagnostic.jl` passed its 7/7 regression
  checks. Three 20-epoch single-member runs completed on the RTX 5070 Ti using the fixed
  cache, split, seeds, batch sequence, and architecture scale. Validation W1 / centroid
  correlation / variance ratio were 12.847764 / 0.854449 / 0.126055 for loss-only,
  12.953341 / 0.856741 / 0.244878 for head-only, and 11.783011 / 0.859848 / 0.230685 for
  the justified combined run, versus 17.270676 / 0.763170 / 0.086741 for baseline. Exact
  configurations, stratified metrics, elapsed times, and hashes are committed in
  `COLLAPSE_ABLATION_VALIDATION.md`. A follow-up effective-size audit found only 267
  independent physical maps among 1,424 training rows. Train-split variance ratios were
  0.241313 for head-only and 0.222834 for combined, essentially matching validation
  0.244878 and 0.230685; the current collapse therefore occurs during training rather than
  appearing as a generalization gap from too few maps.
- Artifacts: ignored `artifacts/blr_collapse_v1/VALIDATION_ABLATION_RESULTS.md` (2,022
  bytes, SHA-256 `ab403f1dce15fd3c92c879c049e26b1636a972e2e229c2b41d49d001705d6c0e`)
  and `validation_ablation_results.jld2` (36,274 bytes, SHA-256
  `52a9a10bb6c9c11b4f139277b2ebbf5c9a75b5f855626d30b5f182283e5d5089`).
- Deviations/blockers: all variants pass W1 and centroid gates, but none exceeds the
  preregistered 0.3 variance-ratio gate. No variant is promoted, and no held-out test rows
  were evaluated. T14 therefore remains unclaimed. More independent physical maps remains
  a later scaling lever, but adding cadence/noise replicas is not a substitute for fixing
  training-set underfit; the best combined checkpoint also occurs at the final epoch with
  loss still declining.

### T14 - Selected repair retraining and one-time held-out test

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-14-collapse-selected`
- Base commit: `d5ef8ce`
- Started: 2026-08-19
- Intended changes: freeze the already trained, validation-selected T16 epoch-51
  checkpoint, evaluate the held-out test split exactly once, update the paper-facing
  synthetic results, and decide whether independent-map scaling is unblocked. Do not
  retrain after selection because that would replace the validated checkpoint with a new
  stochastic realization.
- Acceptance: report all three promotion metrics and failure modes; production scaling is
  unblocked only if every locked gate passes.
- Results commit: `d2ece93`
- Validation/evidence: `test_blr_eval.jl` passed 6/6 metric assertions. The frozen T16
  checkpoint was evaluated exactly once on all 336 held-out rows. Test W1 was 11.8421 d
  versus 30.6913 d for the mean target (61.42% improvement, PASS), centroid correlation
  was 0.8805 (PASS), and prediction/target variance ratio was 0.2975 (FAIL by 0.0025).
  Relative to the original T09 model, W1 fell 27.2%, correlation rose from 0.8160, and
  variance ratio rose from 0.1007 by almost a factor of three. Both output figures were
  visually inspected and every reported regime/tier/family/baseline/SNR stratum improved.
- Artifacts: ignored `artifacts/blr_collapse_v1/selected_test/` report (1,174 bytes,
  SHA-256 `99532945d9fc86f71d5873f08748f2b64a126a68aae172e676d3229d03c3985d`),
  metrics (228,854 bytes, SHA-256
  `7843aab966c34cc277f2e1a306391fce8f5ddcfa1ffce5167612f6a180e2649c`),
  inversion figure (59,202 bytes, SHA-256
  `74fc20f987f337c88ba0cd4411b1bf4e88b75d29643e153ba9c0c5dc0783b508`),
  and centroid figure (171,436 bytes, SHA-256
  `ab0794da2240f88c6adfc00226506b44b52e6cf696b93ef9c187dbcb6514d501`).
- Deviations/blockers: no retraining was performed after validation selection, preserving
  the actual selected stochastic checkpoint. The strict all-gates rule leaves production
  scaling blocked even though the miss is marginal. This test split is now spent: no more
  tuning or repeat evaluation may use it. Any continuation must preregister a new dataset
  with more independent physical maps and a fresh held-out split.

## Phase 3: training-underfit repair plan

Train-split diagnostics show that the remaining diversity deficit is not a
train-validation generalization gap: head-only and combined variance ratios are nearly
identical on train and validation, and the best combined validation W1 occurs at the final
allowed epoch while its training loss is still falling. Phase 3 therefore tests the
following levers in order, changing only one factor at a time:

1. **Duration:** retrain the unchanged combined configuration from the same seed for up to
   60 epochs. A from-scratch run preserves the original optimizer trajectory and is a
   cleaner duration experiment than restarting the saved epoch-20 weights with a fresh
   optimizer state.
2. **Constraint strength/form:** only if duration fails, replace the weak squared
   variance-floor hinge or increase its effective strength while retaining the
   correspondence-aware contrast term. Never promote variance unaccompanied by correct
   sample contrast.
3. **Head capacity:** only if needed, increase local-head feature capacity while keeping
   encoder/decoder scale and the selected loss fixed.
4. **Independent-map scaling:** defer the expensive data-size curve until a model clears
   the diversity gate on its training set. When tested, scale unique physical maps rather
   than merely adding cadence/noise replicas.

The validation gates remain unchanged: variance ratio >0.3, centroid correlation >0.6,
and W1 improvement over the validation mean target >=30%. T14 and held-out test evaluation
remain locked until one Phase 3 configuration passes all three.

### T15 - Extended combined-model training

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-15-extended-training`
- Base commit: `99f583f`
- Started: 2026-08-19
- Intended changes: add a named 60-epoch combined variant to the reproducible ablation
  runner, preserve all T13 data/model/loss controls, and run validation plus train-split
  diversity diagnostics on the best checkpoint.
- Acceptance: the first 20 epochs reproduce the controlled trajectory within GPU
  nondeterminism; exact history, best epoch, wall time, hashes, and both split metrics are
  recorded without reading test tensors.
- Implementation commit: `6781319`
- Validation/evidence: the runner/config test passed 29/29 assertions and the diagnostic
  regression passed 7/7. The CUDA run completed 60 epochs in 1,774.1 s, reproduced the
  first-20 best validation W1 within 0.7% (11.868823 versus 11.783011), and selected epoch
  58 at W1 9.653878 d, centroid correlation 0.904930, variance ratio 0.285225, contrast MSE
  0.755911, and seven 90%-variance modes. Train metrics were W1 8.608470 d, correlation
  0.957443, and variance ratio 0.279611, again showing no diversity generalization gap.
- Artifacts: model SHA-256
  `37e600a758ffaaf6a7c2a234dd437dd218d4bfe84b194cf072bf5438cb445d81`;
  validation Markdown/JLD2 hashes
  `b698e48ca5575e726a830067d5b731a60f15416980c7c238d8069b3463e0825e` /
  `ec01a174a111089d6742fcab9d573949cf5117a91f4d8ddae411f5a09fcd43a4`;
  train Markdown/JLD2 hashes
  `66bb4c9c41fc5e771def2e08d3e14241eb15a30dc1f60ce4b85d3c972714f0d1` /
  `157b29b102f305f2ebb543e429ca0e66158648ba65589ed8aba372c150d02015`.
- Deviations/blockers: early CUDA epochs were not bitwise reproducible, but the controlled
  first-20 best metric was scientifically consistent. Duration materially improved all
  metrics but missed the >0.3 variance gate by 0.014775. No test rows were evaluated; T16
  is justified because the variance-floor contribution remains only 0.0387 on train.

### T16 - Stronger correspondence-aware diversity constraint

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-16-diversity-constraint`
- Base commit: `d3047a8`
- Started: 2026-08-19
- Intended changes: if T15 fails, implement and hand-check a stronger variance constraint
  that remains coupled to sample-specific contrast, then run one locked validation
  ablation.
- Acceptance: identity/collapse/incorrect-variance cases and CUDA gradients pass; the
  experiment records both correspondence and variance metrics.
- Implementation commit: `a5171ac`
- Validation/evidence: 23/23 loss tests passed identity, collapse, half-amplitude,
  anticorrelation, exact objective-component equivalence, and finite full-model gradients;
  training config passed 15/15, runner design passed 36/36, diagnostic regression passed
  7/7, and CUDA forward/gradient/update passed 5/5 with scalar indexing disabled. The
  60-epoch GPU run took 2,124.7 s and selected epoch 51. Validation W1 was 10.143269 d
  (67.69% improvement), centroid correlation 0.902148, variance ratio 0.332434, contrast
  MSE 0.764633, and seven 90%-variance modes: all promotion gates PASS. Train W1 /
  correlation / variance ratio were 9.012375 / 0.943469 / 0.335779.
- Artifacts: model SHA-256
  `5798e4df42eec76c6b110cca0565b2cfe3c1645fc199330a8e7c5ef7614fa0de`;
  validation Markdown/JLD2 hashes
  `5879d0768745c6aacda7e6678cb5bede57bcf29d12c61211976c8a6705d2918e` /
  `bb890012577b5a5d27abc5f819924398cdd32e5fea615974f9349ca249f5e561`;
  train Markdown/JLD2 hashes
  `0e2daaf81d18f747141b3e2850633dff4b7f5c444fa91f1372aebbbf7f7807e4` /
  `772961ec35d32ce5e8b18b3082233f363834593de9eaa5d1f27247b9f9736c28`.
- Deviations/blockers: covariance pressure costs 0.4894 d versus T15 W1 but clears the
  diversity gate by 0.032434 while preserving strong correspondence. T16 is promoted to
  the one-time T14 test; no test rows have yet been evaluated.

### T17 - Higher-capacity local output head

- Status: NOT NEEDED (T16 PASSED)
- Actor:
- Branch: `blr-v1-17-local-head-capacity`
- Base commit:
- Started:
- Intended changes: if still needed, increase only the local head's feature capacity and
  compare it under the best validation-selected Phase 3 objective.
- Acceptance: parameter/config change is isolated, CPU/CUDA tests pass, and the locked
  validation diagnostics are recorded.
- Implementation commit:
- Validation/evidence:
- Deviations/blockers: skipped by the preregistered sequence because T16 passed every
  validation gate; further validation tuning would be unnecessary selection pressure.

## Decision and amendment log

- 2026-08-18: Real campaign data and epoch-table fitting were removed from v1. Campaigns
  remain analytically generated and are named by cadence structure rather than object.
- 2026-08-18: One padded ten-year model was chosen over bucketed lengths or two specialists.
- 2026-08-18: Explicit sigma channels and a campaign-window channel were chosen, giving
  `nIn = 158`.
- 2026-08-18: Broad lags through 250 d were retained; long-tier maps are weekly-only.
- 2026-08-18: Implementation stops at a measured 2,048-observation pilot before any
  production-size decision.
- 2026-08-19: The pilot passed W1-improvement and centroid-correlation gates but failed the
  prediction/target variance-ratio gate (0.1007 versus >0.3). Do not scale the training set
  beyond this pilot until the residual-collapse failure is addressed and remeasured.
- 2026-08-19: Longer training plus a correspondence-aware covariance floor produced the
  first all-gates validation pass (variance ratio 0.3324); higher local-head capacity was
  skipped to avoid unnecessary validation tuning.
- 2026-08-19: The frozen selected checkpoint's one-time test ratio was 0.2975, narrowly
  below the strict >0.3 gate. Production scaling remains blocked and the original test
  split is retired from future selection. A future map-scaling study requires a fresh
  preregistered split.
- 2026-08-19: The preregistered fresh 768-map nested study shows that doubling independent
  training maps from 267 to 534 lowers validation W1 by 17.60% and raises variance ratio
  by 0.0767. The frozen full-data model passes all three fresh test gates (W1 improvement
  70.01%, centroid correlation 0.9204, variance ratio 0.4688). The mean-collapse stop-ship
  is resolved for the synthetic paper scope; both test splits are retired.

## Phase 4: controlled independent-map scaling study

The repaired T16 objective passes all validation gates and misses the retired pilot test
variance gate by only 0.0025. More independent physical maps is therefore now a justified
lever, but merely generating a larger unrelated dataset would confound sample size with a
different validation population. Phase 4 uses one fresh 768-map pool and nested training
sets: both conditions share exactly the same fresh validation and test maps, while the
small condition retains a stratified 267-map subset of the full training partition. Maps
excluded from the small condition are marked `unused`, never reassigned to validation or
test. All cadence/noise realizations of a map stay in the same partition.

Locked design before generation:

1. Generate 768 maps with seed 314159, preserving the 2:1 short/long tier mix and balanced
   round-robin transfer-function families. Cross each map through the existing generic
   dense-daily/seasonal-weekly campaign realizations, yielding 4,096 observations.
2. Make one family/tier-stratified 70/15/15 physical-map split. Build a full cache with all
   training maps and a nested-small cache with exactly 267 stratified training maps; the
   validation and held-out test identities must be byte-for-byte identical between caches.
3. Train the frozen T16 `combined_covfloor60` configuration once on each cache. Keep model,
   optimizer, seed, batch size, loss weights, 60-epoch budget, and validation selection
   unchanged. Compare validation W1, centroid correlation, variance ratio, and train/val
   gaps. This is a training-data-size experiment, not another loss or architecture search.
4. Freeze the full-data checkpoint and evaluate the fresh test split exactly once only if
   it passes every existing validation gate and improves validation diversity or W1 over
   the nested-small control. A material improvement is locked as either an absolute
   variance-ratio gain >=0.02 or a relative validation-W1 reduction >=5%; this exceeds
   the approximately 0.7% CUDA trajectory jitter measured in T15. Otherwise do not inspect
   fresh test predictions. Production scaling remains blocked unless the one-time test
   passes all three locked gates.

### T18 - Fresh nested scaling dataset and split audit

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-18-map-scaling-data`
- Base commit: `42f753820180953207e1fa12468dcb9a07345ee8`
- Started: 2026-08-19
- Intended changes: add explicit physical-map split injection and an `unused` cache code,
  create a reproducible 768-map scaling runner/manifest, and generate/audit the full and
  nested-small tensor caches without using held-out targets for science metrics or
  evaluating test predictions.
- Acceptance: unit tests prove physical-map isolation, exact validation/test identity,
  stratified 267-map nesting, deterministic manifests, and loader exclusion of unused
  rows; the generated cache audit and artifact hashes are recorded.
- Implementation commits: `a70ca93`, `8b7744a`, `f58cf57`
- Validation/evidence: the scaling design/loader suite passed 30/30 assertions, the TF
  generator suite passed 69/69, the forward suite passed 21/21, and the cache/audit suite
  passed 20/20. The generated dataset contains 768 physical maps and 4,096 observations.
  The full condition exposes 534 maps / 2,848 rows to training; the nested-small condition
  exposes 267 maps / 1,424 rows and marks the other 267 full-training maps unused. Both
  caches contain the identical 111-map / 594-row validation split and sealed 123-map /
  654-row test split. Direct equality checks passed for `X`, `Y_tf`, and `Y_drv` on all
  1,248 shared held-out rows. Train/validation-only median observability correlations were
  0.994375 (full) and 0.994400 (small). Full/small split SHA-256 values are
  `12037f5def23ce6ce85de5f847b71184410285a40c9b54769a49504aa8e63bcf` and
  `327d6d062c1ad98d33d9f84b4631115e9d3a0c62f1079f044ea638036fea306d`.
- Artifacts: ignored pool / crossed / split-manifest SHA-256 values are
  `e40ad6cb263d3713c8ef6d788ad70b4c3a3fefe4d87274b7634d7f091704fafc` /
  `b3ffddcb57e13a3af02442013ea2ba768d6611a0132c3262e48d8ffadf26db15` /
  `f7195c5f0f9d5806689f15e6d26fa75069e6e14867688ded58c604518db0a549`.
  Full/small cache hashes are
  `9d0a13e33dc9100250585507575348ecd8b8315b0f9d9ad9a18c11f7dc4c166c` /
  `49834148ab6a0d6175ee581cc8afa9c580eac56cda718baf2bb0aa711c2d5728`;
  the 1,348-byte generated report hash is
  `1645bbcac5bc80c46fe97ad02ce2d22748846d081bd56b3ffc6a922fc9efc865`.
- Deviations/blockers: the fresh pool reached map 731/768 before one deterministic
  long-tier disk-wind draw exhausted the generator's default 60 rejection attempts. The
  T18 runner alone now records and uses a 240-attempt ceiling; accepted-map criteria and
  distributions are unchanged, the global default remains 60, and the 730 completed
  deterministic map parts are reused.

### T19 - Fixed-objective small-versus-full GPU training

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-19-map-scaling-training`
- Base commit: `b93175e1c70cfc5b036d82d915cf23cba5e05858`
- Started: 2026-08-19
- Intended changes: train the frozen T16 configuration on both nested training caches and
  compare only train/validation diagnostics.
- Acceptance: exact histories, best epochs, wall times, hashes, effective physical-map
  counts, and locked metrics are recorded; no held-out test tensors are evaluated.
- Implementation commit: `4b87a82`
- Validation/evidence: the fixed-design runner passed 24/24 assertions, the inherited
  collapse-ablation controls passed 36/36, and the CUDA forward/gradient/update suite
  passed 5/5 on the RTX 5070 Ti with scalar indexing disabled. The 267-map control
  early-stopped after epoch 52 and selected epoch 37 in 2,162.7 s: validation W1 10.266095
  d, mean-target improvement 67.54%, centroid correlation 0.918276, variance ratio
  0.396212, and seven 90%-variance modes. Its train W1 / correlation / variance ratio were
  8.689815 / 0.953579 / 0.371401. The 534-map condition ran all 60 epochs and selected
  epoch 56 in 4,194.1 s: validation W1 8.459221 d, improvement 73.06%, correlation
  0.930482, variance ratio 0.472921, and ten 90%-variance modes. Its train W1 / correlation
  / variance ratio were 7.065162 / 0.963893 / 0.471402. Thus doubling independent maps
  reduces validation W1 by 17.60% and raises variance ratio by 0.076709, exceeding both
  preregistered material-gain thresholds while passing every validation gate. The fresh
  held-out test is unlocked; no test tensors or predictions were evaluated in T19.
- Artifacts: small/full model SHA-256 values are
  `5aed0fc8289fa53eccc4c50bfdcace8ea3b7cb26e5774354baddfd090b817cf0` /
  `d4edf9409389fcabcd5565f2c8762cf0884bfefade5e67e75e8824cf684668df`;
  training-record hashes are
  `bb1d1b512248033043bb9731f7949fc4dd88d07899f993256855a1447cc2cf3c` /
  `5cf86a3b923af4f6debe1e0d2d25bf34d6472eb20149b87008f23f63f89e03bc`.
  The comparison Markdown/JLD2 hashes are
  `16c7a75a8f51438c73510b731e9acdc2f04988874826a0c699f61122e160fa3e` /
  `5ec502e025431b6af672ed141f36bbdb3024c2a4adb95cff81f07b0a51eb04f4`.
- Deviations/blockers: the small control had a temporary loss spike at epoch 44 but
  recovered; its saved epoch-37 checkpoint was unaffected. The larger dataset roughly
  doubled training time, as expected, and produced material gains in both locked axes.

### T20 - One-time fresh held-out evaluation

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-20-map-scaling-test`
- Base commit: `617a7f0d8671c77b4d0db290a4c6fdf3931bef2a`
- Started: 2026-08-19
- Intended changes: only if T19 satisfies its preregistered promotion rule, freeze the
  full-data epoch-56 checkpoint (SHA-256
  `d4edf9409389fcabcd5565f2c8762cf0884bfefade5e67e75e8824cf684668df`)
  without retraining and evaluate the new test split once.
- Acceptance: all locked test metrics, strata, figures, hashes, and the production-scaling
  decision are recorded; the new test split is then retired.
- Results commit: `95572d1`
- Validation/evidence: the frozen epoch-56 checkpoint was evaluated exactly once on all
  654 fresh held-out rows. Test W1 is 9.2246 d versus 30.7608 d for the training-mean
  target (70.01% improvement, PASS), velocity-centroid correlation is 0.9204 (PASS), and
  prediction/target variance ratio is 0.4688 (PASS). Stratified W1 is 4.1595 d for
  dense-daily versus 14.1975 d for seasonal-weekly campaigns, 5.0766 d for short versus
  21.2240 d for long tiers, and 9.0162 / 9.7896 / 8.8679 d for parametric / disk-wind /
  cloud families. Line residual coverage is 68.27% within 1 sigma and 95.45% within 2;
  continuum coverage is 68.20% / 95.44%. Both figures were visually inspected. All locked
  gates pass, so the synthetic mean-collapse stop-ship issue is resolved and production
  scaling is unblocked. The fresh test split is now retired from all tuning and repeat
  evaluation.
- Artifacts: the ignored 1,175-byte report / 412,390-byte metrics JLD2 hashes are
  `a58ddda67574a41471801ca08a8cd751fc61771bdda3e77211b3f7639dae07ec` /
  `e54ac11884e02a05742be1e689284d9c3bc8e65557cf38a198b6eed5920257ca`.
  The 80,501-byte inversion / 154,181-byte centroid figure hashes are
  `1fc1937da899ca2ad4ab2096bc650581a9b4ab99c3abcec98e8a662e0357c11c` /
  `e8266eae6b4a9de832f86b3b13dccb0f946225051efa5fe903994ceb71ef0f8f`.
- Deviations/blockers: the inversion figure's three panels are cadence/noise siblings of
  the first held-out physical map, so they demonstrate repeatability rather than
  population diversity. The test was not rerun merely to change presentation; the
  centroid figure supplies the population-wide view. No scientific blocker remains for
  the current synthetic paper scope.

## Phase 5: Alpine 50k production launch

The passing Phase 4 result unblocks a larger synthetic production run. Following the
existing Rubin convention, “50k” denotes 50,000 total generated observations rather than
50,000 post-split training rows. Exactly 9,375 physical maps with 6,250 short-tier and
3,125 long-tier maps produce 50,000 observations under the locked six-replica short / four-
replica long crossing. Seed 271828 is intentionally distinct from the retired seed-314159
study, so the new physical maps and held-out partition do not reuse the Phase 4 population.
The deterministic physical split contains 6,560 / 1,404 / 1,411 train / validation / test
maps and 34,988 / 7,488 / 7,524 corresponding observations.

Generation will mirror the Rubin Alpine pattern: one 64-CPU SLURM coordinator launches
64 single-threaded Julia workers over disjoint physical-map ranges, first for transfer
functions and then for crossed observations. Workers write resumable global-ID part files;
the coordinator verifies every expected part before serial merges, builds the HDF5 tensor
cache, and runs the train/validation-only science audit plus structural checks over every
row. All large products live under `<scratch>/blr_50k_v1/`.

Training uses the successful T16/T19 local-2D head and correspondence-aware loss. A
calculated H200 SLURM array assigns disjoint ranges of independently seeded ensemble
members to each task. Every task loads the train/validation tensors into host memory once,
then trains its assigned members sequentially into disjoint `member_NNN` directories. The
cache is required to pass exact row/map-count, source-hash, and physical-isolation checks
before any GPU task begins.

### T21 - Alpine 50k sharded generation and ensemble-training scripts

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-21-alpine-50k`
- Base commit: `1ab49b41ca9001f88f50b739b399212960a01f34`
- Started: 2026-08-20
- Intended changes: add resumable range-based TF/observation workers, a 64-process Alpine
  generation launcher and SBATCH wrapper, a five-member A100 array training wrapper, an
  optional dependency-chain submit helper, dry-run/static validation, and exact usage
  documentation.
- Acceptance: shell syntax checks pass; Julia tests prove shard/global-ID equivalence,
  exact 50k sizing/split counts, resume safety, complete-part refusal, and the frozen
  training configuration; a local miniature end-to-end sharded generation/cache audit
  passes. Commit and push local main so Alpine can pull and submit immediately.
- Implementation commit: `dcba7d9`
- Validation/evidence: `test_blr_50k_worker.jl` passed 45/45 assertions. Its local
  miniature generated six physical maps in disjoint global-ID shards, proved direct-draw
  equivalence for noncontiguous IDs, reused completed parts without changing mtimes,
  rejected a stale-seed part, refused incomplete TF and observation merges, generated and
  merged 30 crossed observations, built the HDF5 cache, and passed the full tensor/science
  audit with physical-map isolation. The locked 9,375-map design independently reproduced
  exactly 50,000 rows and the 6,560 / 1,404 / 1,411 map and 34,988 / 7,488 / 7,524 row
  split counts. The legacy TF and forward suites passed 69/69 and 21/21; loader and
  training-config regressions passed 20/20 and 15/15. The CUDA forward, gradient, optimizer
  update, and augmentation suite passed 5/5 on the local NVIDIA RTX 5070 Ti. `bash -n`
  passed for all four shell entrypoints, every dry-run contract passed, and
  `git diff --check` was clean before commit.
- Deviations/blockers: “50k” follows the existing Rubin convention and means 50,000 total
  examples, of which 34,988 are training rows after the locked physical-map split. The
  part trees are retained for resumability, so the complete pool/crossed/cache build is
  expected to use roughly 35 GB of scratch. Cache construction, full audit, and final
  merges are serial coordinator stages; a 24-hour timeout is recoverable by resubmitting
  the same generation script. Each A100 array member rehashes the crossed source before
  training, intentionally trading one shared-filesystem read for strong provenance. No
  implementation blocker remains.

### T22 - Integrate variable-length and Rubin scaling branches

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `main`
- Base commit: `cca2113aaea48c9da85329cd7b9a680190efce71`
- Started: 2026-08-20
- Intended changes: merge the already tested `variable-length-continuous` branch first,
  then its descendant `scaling-test`, preserving branch ancestry and the corrected
  diagnostic-script tip commit.
- Acceptance: both merges are conflict-free; all affected Julia and shell entrypoints
  parse; a fresh miniature variable-span subset/resample/load round trip proves zero-tail,
  validity-mask, augmentation, sibling, and fixed-span compatibility contracts.
- Merge commits: `ad61142` (`variable-length-continuous`), `af1e83e` (`scaling-test`).
- Validation/evidence: `bash -n` passed for all four affected shell entrypoints; all 18
  affected Julia files passed `Meta.parseall`; both runner help contracts passed; and
  `git diff --check origin/main..HEAD` was clean. A fresh eight-parent miniature was
  deterministically subset from `challenge/test_rubin_100.jld2`, expanded to 16
  variable-span siblings over 1--2 years, and loaded on the full 3,653-point grid. The
  merged loader produced `(3653, 12, 16)` inputs, `(460, 6, 16)` transfer targets, and
  `(3653, 2, 16)` driving-plus-validity targets; every lightcurve/mask and augmented tail
  was exactly zero after its sample cutoff, every validity mask changed at the correct
  cutoff, and the fixed-span control retained its legacy one-channel driving target.
- Deviations/blockers: the first functional-loader attempt was prevented by the managed
  sandbox's read-only `~/.julia/logs` path before project code ran. Repeating with a
  writable `/tmp` depot and the existing local Python completed successfully. No source
  edits or conflict resolutions were needed, and the unrelated untracked
  `diagnostics_cont/` and `plots/` directories remain untouched.

### T23 - Resident BLR training, epoch resume, and grouped GPU arrays

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-22-resident-training`
- Base commit: `fe8d6f23108c530d823e2ee695a39ad649484c3c`
- Started: 2026-08-23
- Intended changes: replace per-batch HDF5 reads with one direct train/validation resident
  load per process; increase the production batch size to 32; emit explicitly flushed
  loss/validation plots only after complete epochs; add optimizer-aware epoch-boundary
  resume; and calculate disjoint member ranges so each array task can train several
  members sequentially without reloading data or sharing output directories.
- Acceptance: resident tensors exactly match the legacy loader; epoch-resume state round
  trips model, Adam, histories, best metric, and autostop state; a two-member smoke run
  loads once and creates complete artifacts for both members; grouped task arithmetic and
  self-submission commands cover complete and uneven ranges; shell syntax, Julia parsing,
  CUDA regression, and whitespace checks pass. Merge and push local main, then fast-forward
  the clean Alpine checkout without submitting a production job.
- Validation/evidence: loader tests passed 35/35; training configuration and resume tests
  passed 15/15 and 8/8; the 50k worker/launcher suite passed 9/9 locked-design, 18/18 cache,
  and 26/26 launch-contract assertions. The end-to-end CPU smoke trained members 1 and 2
  through two epochs from one resident load and produced best, resume, final, and config
  files for each. The local CUDA forward/gradient/update/augmentation suite passed 5/5,
  and the deterministic CUDA epoch seed call passed separately. `bash -n`, `Meta.parseall`,
  grouped dry-runs, and `git diff --check` passed.
- Deviations/blockers: resident production train plus validation tensors require about
  95 GiB before small batching/model overhead, so the wrapper now requests 192 GB host RAM
  and one H200. Held-out test tensors remain on disk. The original best-model-only
  `model_autostop_checkpoint.jld2` files do not contain optimizer, epoch, history, or
  autostop state and therefore cannot resume exactly; they are explicitly reported and
  ignored on the first new run. New `training_resume_checkpoint.jld2` files resume from
  the next epoch. No within-epoch progress output was added, and the unrelated untracked
  `diagnostics_cont/` and `plots/` directories remain untouched.

### T24 - Explicit production model-directory argument

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-24-model-dir-cli`
- Base commit: `77326b5`
- Started: 2026-08-23
- Intended changes: add `--model-dir PATH` to the grouped BLR training submitter and
  dependency-chain helper, pass the resolved path explicitly into every Slurm task, retain
  `BLR_50K_MODELS` only as a backward-compatible fallback, and document the explicit path
  in production examples.
- Acceptance: direct task dry-runs pass the requested directory to Julia `--save_dir`;
  self-submission and dependency-chain dry-runs preserve it across the `sbatch` boundary;
  grouped member mapping remains unchanged; shell syntax and whitespace checks pass.
- Validation/evidence: `test_blr_50k_worker.jl` passed 9/9 locked-design, 18/18 cache, and
  29/29 launch-contract assertions. Explicit six-member dry-runs mapped tasks to 1--3 and
  4--6 and preserved `/tmp/fresh_models` in both the worker Julia command and calculated
  `sbatch` command. `bash -n` passed for both edited shell entrypoints and
  `git diff --check` was clean.
- Deviations/blockers: the preceding Alpine H200 smoke test proved that CUDA.jl works with
  its artifact runtime despite the site software-module hierarchy being absent. The
  already committed commented `cuda/12.1` load is removed completely from the launcher;
  no replacement CUDA module is required. The unrelated untracked `diagnostics_cont/` and
  `plots/` directories remain untouched.

### T25 - Persistent startup diagnostics and replaceable dual-metric progress

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-25-live-progress`
- Base commit: `b5de3e5e72c8916e8f64f7b1ac0f65aec6a1b1e2`
- Started: 2026-08-23
- Intended changes: preserve the startup/cache/resident-memory diagnostics while replacing
  only the preceding post-epoch frame; restore a Rubin-style epoch progress bar with ETA
  and `it/s`; show both train and validation lines for scheduled loss and mass-weighted W1;
  and retain the existing no-within-epoch-output contract.
- Acceptance: old epoch-resume checkpoints remain loadable; new checkpoints/config files
  preserve validation-loss and train-W1 histories; CPU and CUDA training exercise the
  auxiliary metric path without a second training forward pass; progress rendering tests
  prove both series are present and replacement controls cover only the previous frame; a
  two-member smoke run completes; Julia parsing and whitespace checks pass; and the user
  approves an exact representative mid-training log before merge or push.
- Implementation commit: `3db5238`
- Validation/evidence: `test_blr_losses.jl` passed 24/24 assertions;
  `test_blr_training_config.jl` passed 15/15 configuration, 12/12 resume, and 12/12 live-
  progress assertions; `test_blr_gpu.jl` passed 6/6 CUDA assertions. The end-to-end CPU
  smoke trained two members for two epochs from one resident load and created best, resume,
  final, and config artifacts for both. It remained silent within each epoch, rendered
  train/validation lines in both panels, preserved startup output, and replaced only the
  prior live frame. All five changed Julia files passed `Meta.parseall`, the exact
  representative frame rendered through the production formatter, and `git diff --check`
  was clean. The user approved the exact mid-training preview on 2026-08-23.
- Deviations/blockers: checkpoints written before T25 lack validation-loss and train-W1
  histories, so the restored histories are padded with `NaN` gaps for their already-
  completed epochs rather than rejecting otherwise valid optimizer/model state. The
  underlying Slurm log remains append-only and therefore contains ANSI cursor-control
  bytes; an ANSI-aware terminal such as `tail -f` interprets those bytes as an in-place
  live frame, matching the Rubin behavior. The unrelated untracked `diagnostics_cont/` and
  `plots/` directories remain untouched. No implementation blocker remains.

### T26 - BLR ensemble-only evaluation artifact

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-26-ensemble-eval`
- Base commit: `cf43f749fd7662a94e4706f90eb5e5758bddf524`
- Started: 2026-08-24
- Intended changes: add a BLR-specific evaluation-only CLI that discovers compatible
  completed `member_*/model_final.jld2` checkpoints, streams the held-out cache split,
  computes ensemble mean and uncertainty products, and atomically writes the Rubin-
  analogous `ensemble_predictions.jld2` artifact without retraining or loading the
  resident train/validation tensors. Add an Alpine batch wrapper and exact usage docs.
- Acceptance: miniature CPU ensemble evaluation proves member discovery, compatibility
  refusal, held-out ordering, output shapes, singleton-safe uncertainties, Rubin-compatible
  output keys, and atomic replacement; the GPU path passes when CUDA is available. A full
  evaluation of the downloaded `alpineModels/member_001` through `member_006` against
  `alpineData/tensor_cache_50000.h5` produces a verified real artifact. Shell syntax,
  dry-run, Julia parsing, and whitespace checks pass; merge and push `main` and provide the
  exact Alpine submission command.
- Implementation commit: `e604ee9`
- Validation/evidence: `test_blr_ensemble_eval.jl` passed 40/40 assertions across
  deterministic Rubin-reference statistics, CLI parsing, model discovery, incompatible-
  configuration refusal, atomic CPU evaluation, saved schema/order/shapes, and CUDA
  evaluation. For a six-member tensor including tied predictions, ensemble mean, sample
  standard deviation, and one-sided lower/upper spreads matched Rubin's reference loop
  element for element. The legacy `test_blr_eval.jl` suite passed 6/6. `bash -n`, wrapper
  dry-run, CLI help/load, atomic-partial cleanup, Julia execution, and `git diff --check`
  passed.

  The full downloaded ensemble under `DCNN2_BLR/alpineModels` evaluated all six final
  models against the downloaded `alpineData/tensor_cache_50000.h5`: 7,524/7,524 held-out
  rows completed on the local GPU at 69.82 rows/s. The resulting ignored local artifact is
  `DCNN2_BLR/alpineModels/ensemble_predictions.jld2`, 1,987,759,249 bytes, SHA-256
  `bbe843048579e96d9d91ec26440eac49bc55617d90665297c23bf142e09e7bc0`. Fresh readback
  verified schema `blr_ensemble_predictions_v1`, members 1--6, all five arrays with shape
  `(259, 51, 7524)`, finite/nonnegative uncertainties, exact first/last cache-target order,
  prediction mass 49.999992--50.00001, and target mass 49.999985--50.00002.
- Deviations/blockers: the output schema mirrors the Rubin artifact keys, but Rubin's
  six-band `plot_validation.jl` is not a BLR map plotter and is not claimed as a consumer.
  Rubin used `partial=false` and dropped an incomplete final batch; BLR retains all test
  rows. Singleton BLR evaluation records zero ensemble uncertainty rather than Rubin's
  non-finite corrected sample standard deviation. Neither difference affects this six-
  member comparison. The unrelated untracked `diagnostics_cont/` and `plots/` directories
  remain untouched. No implementation blocker remains.

### T27 - Production ensemble diagnostics and Long-style inversions

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-27-ensemble-diagnostics`
- Base commit: `8173e5bda09b208fc6fb77f363396aec774d35cb`
- Started: 2026-08-24
- Intended changes: add a reusable explicit-path plotting CLI for the BLR ensemble artifact;
  generate population diagnostics and representative transfer-function inversions from the
  downloaded six-member production test; and adapt the 2D recovery figure language in
  `../FINESST2024/paperPlots.jl` (Long et al. 2025) to the physical lag/velocity grids,
  ensemble uncertainty, and current three-family metadata.
- Acceptance: diagnostics consume the saved `ensemble_predictions.jld2` and matching cache
  without recomputing population predictions; one median-W1 observation from each physical
  family is selected deterministically; sample marginal uncertainties are recomputed from
  the same six final members rather than summing per-cell sigmas; PNG and PDF products are
  nonempty and visually inspected; summary metrics, selected IDs, source paths, artifact
  hashes, parsing, tests, and whitespace checks are recorded.
- Implementation commit: `1fec31b0205d5d78f78421b9cd2c86e5a2962e9e`.
- Validation/evidence: `julia --project=. DCNN2_BLR/test_blr_ensemble_diagnostics.jl`
  passed 17/17 selection, cell-calibration, and explicit-path CLI assertions; the legacy
  `test_blr_eval.jl` suite passed 6/6 and `git diff --check` passed. The production command
  `julia --project=. DCNN2_BLR/plot_blr_ensemble_diagnostics.jl --model-dir
  DCNN2_BLR/alpineModels --data DCNN2_BLR/alpineData/tensor_cache_50000.h5 --gpu`
  consumed prediction artifact SHA-256
  `bbe843048579e96d9d91ec26440eac49bc55617d90665297c23bf142e09e7bc0` and all six
  final members, retained all 7,524 test rows, and wrote 18 individually hashed PNG/PDF
  products plus machine- and human-readable summaries. Mean/median W1 were 4.3256/2.3967 d
  versus a 31.1338 d training-mean baseline (86.11% mean improvement), centroid correlation
  was 0.9804, and prediction/target variance ratio was 0.5601. Supported-cell coverage was
  only 29.55% within one ensemble sigma and 45.77% within two, documenting substantial
  underdispersion rather than interpreting the spread as calibrated posterior uncertainty.
  Deterministic median-family selections were parametric TF 1675/cache row 10047,
  disk-wind TF 146/row 876, and cloud TF 723/row 4336. Their six-member local RTX
  recomputation agreed with the saved Alpine A100 mean to peak-relative `0.000347474` and
  RMS-relative `0.000157165`. All nine PNGs were visually inspected after a layout repair;
  every PDF was one nonempty page. `DIAGNOSTIC_SUMMARY.md` is 3,977 bytes with SHA-256
  `acc52fb24c3ec8f3ec2dacbd05398fe3f4bcaa11a9a256ce1ee34470cb336f37`, and its JLD2
  counterpart is 29,087 bytes with SHA-256
  `2c56b315e5593da027935dcd3e99459744ed65189370a8c38f792cdbd32007f2`; an independent
  readback verified all 18 recorded product hashes.
- Deviations/blockers: Rubin's six-band `plot_validation.jl` is not reused because BLR maps
  require a two-dimensional velocity-delay plotting contract. Population metrics read the
  saved artifact; only three marginal ribbons rerun model inference, because summing
  per-cell standard deviations would be statistically incorrect. The roughly 95 GiB resident
  training input tensor is never loaded for plotting; the baseline streams only `Y_tf`.
  Local host GPU access required leaving the managed device sandbox. Generated products remain ignored
  data artifacts under `DCNN2_BLR/alpineModels/diagnostic_plots`, and the unrelated
  untracked `diagnostics_cont/` and `plots/` directories remain untouched. No blocker remains.

### T28 - Cloud-family physicality and Monte Carlo convergence

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-28-cloud-quality`
- Base commit: `1d87a5880465f6106f188a50f5e6a13ac1a7a003`
- Started: 2026-08-24
- Intended changes: replace the cloud family's shared linear `0.1--0.8` kinematic-width
  draw with parameter-specific Pancoast-style log priors; use 100,000 clouds for short-tier
  and 250,000 for long-tier maps; make 80% of cloud draws come from a type-1-oriented core
  geometry and retain 20% broad geometries; encode inflow/outflow as an explicit binary
  choice; preserve every sampled parameter; and reject velocity-truncated or seed-unstable
  particle histograms before normalization. Advance the resumable part/pool contract so no
  old 20,000-cloud shard can be reused silently, and add a small paired quality atlas before
  any production regeneration.
- Acceptance: unit tests prove parameter bounds, deterministic core/tail and flow sampling,
  tier-dependent counts, saved provenance, quality-metric behavior, retry/refusal, and stale
  shard rejection. A fresh miniature pool passes the complete part/merge/read path. A paired
  pilot compares the existing production pool with accepted new cloud maps, records retained
  particle weight, particles per supported cell, independent-half total-variation distance,
  image roughness, seeds and hashes, and produces nonempty visually inspected PNG/PDF plots.
  The production worker remains exactly 9,375 physical maps and 50,000 observations, shell
  and Julia regression suites pass, and no full production dataset is regenerated in T28.
- Implementation commit: `b2f98158e9512a39d00fee0492897714cd6ff4c7`.
- Validation/evidence: `test_blr_tf.jl` passed 121/121 assertions covering deterministic
  core/broad sampling, geometry and Pancoast-width bounds, binary flow encoding, quality
  gate boundaries, retry accounting, exact repeated cloud maps, tier-specific counts, and
  v3 metadata. `test_blr_50k_worker.jl` passed 11/11 locked-design, 19/19 resumable-cache,
  and 29/29 launch assertions; changing only a quality threshold rejected an existing
  shard. `test_blr_map_scaling.jl` passed 17/17 design and 13/13 loader assertions. All
  edited Julia files passed `Meta.parseall`, all affected shell files passed `bash -n`,
  Alpine generation/training/evaluation dry-runs resolved the new
  `<scratch>/blr_50k_cloudfix_v1` paths, and `git diff --check` passed.

  A fresh production-settings 36-map pool (eight short and four long cloud maps) was
  generated with seed 20260824 and compared with 60 deterministic maps per tier from the
  downloaded v2 production pool. Median high-frequency residual fell from 0.2348 to 0.0698
  for short maps and from 0.4774 to 0.0654 for long maps; median total variation fell from
  0.6599 to 0.2329 and from 1.2439 to 0.2144, respectively. Accepted short/long maps had
  median retained weights 0.919/0.987, retained clouds per supported cell 34.6/24.8,
  independent-half distances 0.104/0.132, and sample attempts 1.0/3.0 (range 1--4). The
  new pool SHA-256 is `4bbedd44b647df3914a2316ceea063d49f4142d3918fea79d4ace27bf9a7e404`;
  the reference pool SHA-256 is
  `8233d027536a4acecde9a384f9dce37c6fdd497a6d349c2157325d944a045f3d`.
  The visually inspected atlas PNG/PDF hashes are
  `8a6c80f02dfe3133e59b7c1522fb6316d2bd6b3a6310fd774f51354bbca7a0e0` and
  `c8bd508050978f0a20e984fc279ee55f3e61b3ed45105f4d8f51982bc69d44a4`;
  the roughness-CDF PNG/PDF hashes are
  `1de7839361a6553090988b6343462df9c0189fa586ff934b9a9567807fc1d451` and
  `5e431a06941278e7cb1fb7c0ed69569567dd740a3af0442658f9807f6e07911e`;
  both PDFs were verified as one nonempty page.

  Two fresh Julia processes produced identical attempt count, split distance, and target-map
  SHA-256 `5ad6fb5a3568f5509cca3d749a9f972187b5b35b3a4d98409506eabc567543a8`
  for the same production long-cloud seed. That audit caught and fixed an uninitialized
  even-half diagnostic buffer before commit. A two-attempt 250,000-cloud draw took 8.15 s
  and peaked at 1,023,536 KiB RSS locally.
- Deviations/blockers: no full 9,375-map production dataset was regenerated. The paired
  pilot, CSV, summaries, and plots remain ignored local artifacts under
  `DCNN2_BLR/artifacts/cloud_quality_pilot_approved`; they are reproducible with the README
  commands. Synthetic-only scope was preserved, and the unrelated untracked
  `diagnostics_cont/` and `plots/` directories remain untouched. No blocker remains.

### T29 - Disk-wind resolution and Alpine regeneration estimate

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-29-diskwind-resolution`
- Base commit: `40760a8`
- Started: 2026-08-24
- Intended changes: increase the default and locked production disk-wind quadrature from
  64 x 128 to 256 x 512, propagate the resolution through resumable pool contracts and
  auxiliary synthetic workflows, and estimate the complete Alpine regeneration time from
  production-family microbenchmarks plus crossed-data/cache throughput measurements.
- Acceptance: direct construction proves 256 radial rings and 131,072 weighted grid
  points; unit and production-contract tests lock the new values and reject stale
  resolutions; the 9,375-map/50,000-observation design remains unchanged; Julia parsing,
  shell syntax, launcher dry-runs, and regression suites pass; and the timing estimate
  distinguishes parallel transfer/crossing stages from serial merge/cache/audit work.
- Implementation commit: `9743af0` (`Increase BLR disk-wind resolution`).
- Validation/evidence: `DEFAULT_DISKWIND_NR=256` and `DEFAULT_DISKWIND_NPHI=512`
  now drive the public sampler, pool writers/merge, locked 50k worker, scaling-pool
  validator, launch summary, and ready report. Saved disk-wind parameters record both
  dimensions and the 131,072-point product. Direct construction found 256 rings and
  131,072 flattened intensity weights. `test_blr_tf.jl` passed 124/124 checks;
  `test_blr_50k_worker.jl` passed 13/13 locked-design, 20/20 resumability, and 29/29
  launcher checks, including rejection of a stale radial resolution;
  `test_blr_map_scaling.jl` passed its 17/17 and 13/13 test sets. All changed Julia files
  passed `Meta.parseall`, affected shell scripts passed `bash -n`, the generation launcher
  dry-run reported 9,375 maps, 50,000 observations, 100,000/250,000 cloud particles, and
  256 x 512 disk winds, and `git diff --check` passed.

  Timing was estimated from warmed local production-family microbenchmarks and small
  end-to-end artifacts on an AMD Ryzen AI 9 HX 370, not from a completed Alpine run.
  Weighting measured mean per-map times by the exact production family/tier counts gives
  about 584 aggregate CPU seconds for the new disk-wind maps, 2,697 seconds for cloud maps,
  and negligible parametric cost: about 55 aggregate CPU minutes for all 9,375 transfer
  functions. The old 64 x 128 disk-wind contribution was about 80 CPU seconds, so the
  resolution increase adds about 504 CPU seconds while clouds remain the dominant map
  cost. A cold 36-map mixed-family production-settings pool took 20.92 s and peaked at
  1,186,312 KiB RSS. Warm crossed-data writing measured 109 observations/s, serial merge
  0.114 s for 192 rows, cache conversion 80.8 observations/s, and cache audit
  248.6 observations/s. Extrapolating these rates while allowing for 64 Julia startups,
  shared-scratch contention, serial 12.5 GB merge/cache work, hashes, and deep validation
  gives an expected Alpine wall time of roughly 20--40 minutes and a conservative planning
  envelope of 45--90 minutes. The existing 24-hour generation limit remains ample.
- Deviations/blockers: no full production regeneration or model training is part of T29.
  The unrelated untracked `diagnostics_cont/` and `plots/` directories remain untouched.

### T30 - Fine-structure recovery experiment

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-30-fine-structure`
- Base commit: `3bbdf48`
- Started: 2026-08-25
- Intended changes: implement scalable validation-only velocity-delay detail metrics;
  add opt-in, per-sample-normalized image, gradient, and curvature correspondence terms;
  expose all lag/velocity smoothing weights; add a backward-compatible deeper local-2D
  head; and select one combined higher-capacity/detail-aware configuration in the Alpine
  production wrapper. The requested oracle/tiny-overfit diagnosis is deliberately omitted.
- Acceptance: legacy loss and `local2d` behavior remain the defaults; identity/detail-loss
  cases, finite CPU/CUDA gradients, deep-head output/global normalization/save-load, old
  checkpoint reconstruction, training CLI persistence, validation-only diagnostic refusal,
  Alpine dry-run mapping, Julia parsing, shell syntax, and focused regression suites pass.
  No full-scale training or test-set selection is performed locally.
- Implementation commit: `196854f380589c0a98340e0bf95192dc1a0b1796`.
- Validation/evidence: the new objective compares per-sample unit-mass physical-lag maps
  directly and through signed first/second differences; its symmetric detail normalization
  is bounded and remains finite for nearly featureless maps. New weights default to zero.
  `test_blr_losses.jl` passed 45/45 assertions, including identity, scale invariance,
  shifted-detail sensitivity, per-axis detail retention, exact production/component-loss
  equivalence, exact explicit-zero/legacy objective equality, and finite nonzero gradients.
  `test_blr_model.jl` passed 34/34 assertions for the unchanged legacy `local2d` layout,
  the configurable `local2d_deep` head, positivity/global mass, finite gradients,
  save/load, and reconstruction of both old local-2D and low-rank checkpoints.
  `test_blr_training_config.jl` passed 31/31 configuration, 12/12 resume, and 12/12 live
  logging assertions. `test_blr_fine_structure.jl` passed 11/11 assertions in an end-to-end
  streamed ensemble diagnostic, including explicit test-split refusal and persisted
  validation metadata. `test_blr_50k_worker.jl` passed 13/13 locked-design, 20/20
  resumability, and 41/41 Alpine launch assertions. All modified Julia files passed
  `Meta.parseall`, all five affected shell wrappers passed `bash -n`, launcher dry-runs
  resolved six disjoint members as 1--3 and 4--6 under the new DiskWind-256 workdir, and
  `git diff --check` passed.

  The selected model has 5,981,694 parameters versus 1,518,206 for the preceding model
  (3.94x). On eight validation rows from the downloaded current ensemble, the selected
  weights made the combined normalized image/gradient/curvature block about 0.94, batch
  contrast about 0.94, W1 about 0.32, and moments about 0.025 in a total loss of about
  2.23. This validation-only scale check set the final 1.0/0.5/0.2 detail weights and 1.0
  contrast weight without inspecting held-out test tensors. The new diagnostic streams
  ensemble predictions and stores only scalar metric vectors, reports map/marginal/
  interaction L1 plus per-axis roughness retention and location-sensitive mismatches, and
  stratifies by family, tier, and observing regime.
- Deviations/blockers: the local NVIDIA driver was unavailable after the workstation
  restart (`CUDA is not functional`), so the updated deep-head/detail-loss CUDA test could
  not execute locally; the corresponding CPU forward, gradient, loss, and save/load paths
  passed, and the CUDA test remains fail-fast for the Alpine run. Julia 1.12's
  default LLVM optimization was unusually slow for first-time Zygote specialization, so
  focused local suites were run with `-O1`; production launch commands retain Julia's
  normal optimization. No oracle/tiny-overfit diagnosis or full training was run. The
  downloaded `blr_50k_cloudfix_diskwind256_v1/` data/models and unrelated untracked
  `diagnostics_cont/` and `plots/` directories remain untouched.

  Post-training Alpine validation exposed a Slurm spool-path bug in the new diagnostic
  wrapper: direct `sbatch` execution made `BASH_SOURCE[0]` point under
  `/var/spool/slurmd/` rather than the repository. Commit `b55f061` makes both diagnostic
  and ensemble-evaluation wrappers prefer `BLR_50K_SCRIPT_DIR` and
  `SLURM_SUBMIT_DIR`, matching the training/generation convention. A regression executes
  copies of both wrappers from a temporary spool directory and verifies that their Julia
  project, script, and environment paths resolve to the submission repository; the Alpine
  launch suite subsequently passed 45/45 assertions and both wrappers passed `bash -n`.

### T31 - Nested 1D-conserving image-loss experiment

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-v1-31-nested-1d-image-loss`
- Base commit: `ed5058c`
- Started: 2026-08-27
- Intended changes: replace the opt-in production head with an explicit normalized lag
  branch times a conditional velocity distribution; add unit-mass 2D image NMSE and
  direct lag-marginal NMSE/W1 terms; pretrain the lag/shared path, warm up only the
  velocity path, and jointly fine-tune behind a validation lag-quality guard; retain the
  existing image/detail terms and grouped Alpine member launcher.
- Acceptance: the 2D output is positive and globally normalized, its velocity collapse
  matches the explicit lag branch to floating-point precision, phase-specific updates do
  not alter frozen parameters, resume/save-load and CPU/CUDA gradients pass, a miniature
  cache traverses all three phases and writes guarded checkpoints, Alpine dry-run maps a
  fresh three-member pilot to one sequential task, and all affected focused suites pass.
- Implementation commit: `4aaef25` (`Add nested lag-conserving BLR training`), with
  diagnostic-ranking support in `87c6d4b` (`Add image-NMSE inversion rankings`).
- Validation/evidence: the conditional head has 6,063,999 trainable parameters and factors
  each prediction as a positive, globally normalized lag mass times a velocity-axis
  softmax. `test_blr_model.jl` passed 49/49 assertions, including collapse conservation to
  floating-point precision, finite gradients, and save/load. `test_blr_losses.jl` passed
  56/56 assertions for image and lag-marginal NMSE/W1, scale invariance, sensitivity, loss
  accounting, and finite gradients. `test_blr_training_config.jl` passed 43/43 CLI,
  18/18 resume, 9/9 phase/freezing, and 15/15 logging assertions. The phase test directly
  proved that lag pretraining leaves velocity-head weights unchanged and velocity warm-up
  leaves lag-head weights unchanged. `test_blr_gpu.jl` passed 7/7 assertions on the local
  RTX 5070 Ti, including conditional-head conservation and a finite CUDA update through
  the combined loss. The three-epoch miniature-cache smoke traversed lag pretraining,
  velocity warm-up, and joint fine-tuning, wrote every checkpoint/config artifact, and
  passed; its deliberately worse joint lag score was rejected, leaving epoch 2 selected at
  lag score 0.71250467 versus protected reference 0.71250463. The production launcher
  suite passed 13/13 design, 20/20 resumability, and 52/52 Alpine assertions; the fresh
  three-member dry-run maps members 1--3 to one sequential H200 task and includes 15/5/60
  pretrain/warm-up/joint epochs, image NMSE weight 0.5, lag NMSE/W1 weights 1.0/0.1, and a
  0.1% lag guard. The diagnostic suite passed all 32 assertions. All affected Julia files
  passed `Meta.parseall`, the shell launcher passed `bash -n`, and `git diff --check`
  passed.
- Deviations/blockers: resume schema v2 intentionally rejects older resume checkpoints,
  and the launcher uses a fresh default model directory. Synthetic-only scope remains
  unchanged; downloaded production data, model directories, and unrelated local diagnostic
  artifacts were not modified. No blocker remains.

### T32 - Signed-lag morphology expansion and split-safe hybrid dataset

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-signed-hybrid-morphologies`
- Base commit: `3cafbdf`
- Started: 2026-08-27
- Intended changes: retain the three base BLR families while expanding parametric maps to
  ridge, Gaussian ellipse, exponential ellipse, separable exponential, and smooth
  multi-blob subtypes; make 10% of base parametric maps controlled negative-lag examples;
  render signed lags with exact driver alignment; add one deterministic, split-safe hybrid
  map per base map; compare image/detail losses over the full signed output grid; and
  version the production worker/launcher for the doubled 18,750-map / approximately
  100,000-observation design while retaining the 192 GiB training request.
- Acceptance: signed delta-response tests at negative, zero, and positive lag align
  exactly; every parametric subtype is finite, smooth at the output resolution, globally
  normalized, and represented in each split; negative examples satisfy their explicit
  peak/mass contract while causal examples remain causal; hybrid parents never cross
  train/validation/test and their lineage, mixing weight, tier, normalization, and mean
  profile are reproducible; full-grid loss identity/sensitivity and negative-leak gating
  tests pass; worker schemas reject stale parts; a miniature base-plus-hybrid crossed
  dataset and tensor cache pass the deep audit. No full production dataset is generated
  locally.
- Implementation commit: `41a7a19` (`Add signed hybrid BLR dataset generation`).
- Validation/evidence: the native response grid is now -8 through 300 days, and the
  forward model uses the signed convention `line(t) = integral Psi(tau) driver(t-tau)`
  with independently sized leading and trailing driver pads. Delta responses at -3, 0,
  and +3 days aligned exactly. The parametric schedule cycles through ridge, Gaussian
  ellipse, exponential ellipse, separable exponential, and two-to-four Gaussian-blob
  maps. Negative examples use resolved, edge-safe peaks/widths; 312 of the 3,125 base
  parametric maps are negative-lag examples (9.984%, the nearest integer to 10%), and
  every subtype plus every negative-lag subtype is represented in train, validation, and
  test. Causal maps have zero negative mass, while requested negative maps peak below zero
  and place at least 5% of their mass there.

  The production design creates 9,375 base maps and one hybrid per base map. Hybrid
  partners share the same physical split and lag tier, never self-pair, and use a
  Beta(2,2) mixing draw restricted to 0.2--0.8. Saved lineage records both parent IDs and
  the mixing weight. Originals and hybrids are ordered into 12,500 short plus 6,250 long
  maps, producing exactly 100,000 observations. The hash-locked final split is 13,108 /
  2,800 / 2,842 maps and 69,912 / 14,932 / 15,156 observations for train / validation /
  test; its SHA-256 is
  `6642f4de8d53f7206ab1de7251b517b356c7d5a3ae46eae867a9b54da724fffe`.
  Resumable v4 base-pool contracts reject stale lag grids, seeds, morphology schedules,
  cloud counts/quality settings, and disk-wind resolutions. The hybrid pool, manifest,
  crossed rows, and v2 cache additionally validate hashes, lineage, split isolation,
  subtype coverage, and the exact negative-map count.

  Image L1/NMSE, lag-marginal NMSE, gradient, curvature, and fine-structure diagnostics
  now compare the entire signed output grid. The target-gated negative-leak term remains
  active only where the target lacks negative mass. Cache metadata adds family code 4 for
  hybrids, eight subtype codes, negative mass, and a negative-lag flag; evaluation and
  plotting recognize hybrids, and validation-only fine-structure reports stratify by
  family, subtype, lag sign, tier, and cadence. The new Alpine wrappers use the versioned
  `<scratch>/blr_100k_signed_hybrid_v1` workdir, preserve grouped
  sequential ensemble training, and retain `#SBATCH --mem=192G`. The exact resident
  train/validation tensor payload is 188.91 GiB before small runtime/batch overhead.

  `test_blr_tf.jl` passed 198/198, `test_blr_forward.jl` 34/34,
  `test_blr_losses.jl` 60/60, `test_blr_loader.jl` 41/41, and
  `test_blr_fine_structure.jl` 14/14. The 100k worker suite passed 27/27 locked-design,
  35/35 resumable miniature artifact-chain, and 59/59 Alpine-launch checks; its miniature
  run persisted a negative base map and hybrid through observation generation and cache
  conversion. Evaluation passed 6/6, ensemble diagnostics 32/32, and map-scaling
  regressions 17/17 plus 13/13. All affected Julia files passed `Meta.parseall`, shell
  wrappers passed `bash -n`, launcher and dependency-pipeline dry-runs resolved the 100k
  paths/stages, `git diff --check` passed, and the legacy 50k worker still reproduced its
  original split counts.
- Deviations/blockers: the user explicitly retained the 192 GiB Alpine training request
  despite an estimated approximately 189 GiB resident tensor payload for the doubled
  dataset; adjust only if the production job demonstrates insufficient host-memory margin.
  No full production dataset or model was generated locally. Existing downloaded data,
  real-object prediction scripts, `diagnostics_cont/`, and `plots/` remain untouched. The
  implementation is committed only on this branch; it has not been merged or pushed.

### T33 - Cap hybrids at 25% while preserving the 100k dataset

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-signed-hybrid-morphologies`
- Started: 2026-08-31
- Intended changes: reduce hybrid transfer functions from one half to one quarter of the
  final dataset, replace them with additional parametric, DiskWind, and cloud examples
  without changing the 18,750-map / 100,000-observation contract, preserve deterministic
  split-safe hybrid lineage, and use fresh production paths so incompatible 50%-hybrid
  artifacts cannot be resumed accidentally.
- Implementation/evidence: the locked design now contains 14,062 base maps and 4,688
  hybrids. The short/long allocation is 9,375/4,687 for base maps and 3,125/1,563 for
  hybrids, giving 25,002 hybrid observation rows (25.002%) and exactly 100,000 rows total.
  The base-family cycle yields 4,688 parametric, 4,687 DiskWind, and 4,687 cloud maps, so
  the final four top-level classes are essentially 25% each while retaining the original
  2:1 physical-to-parametric ratio among non-hybrids. Hybrid source selection is exact,
  deterministic, proportionally allocated across train/validation/test within each lag
  tier, and still uses partners from the same split and tier. The new pool schema is
  `blr_tf_pool_hybrid_v2`; the manifest is `blr_100k_signed_hybrid25_manifest_v1`.
  The hash-locked final split contains 13,112 / 2,799 / 2,839 maps and 69,928 / 14,932 /
  15,140 rows for train / validation / test, with SHA-256
  `0c840595b854eaaa8f505e6398026ef20e9339c7e3208713e6d49a714e57bcf3`.
  Production defaults now use fresh
  `<scratch>/blr_100k_signed_hybrid25_v1` data and
  `models_nested1d_signed_hybrid25_v1` model paths. The staged nested training recipe
  remains unchanged for a controlled dataset-only pilot. Because an actual 192 GiB job
  OOMed against an approximately 189 GiB tensor payload before runtime overhead, the 100k
  wrapper now submits with 256 GiB by default while leaving legacy 50k submissions alone.
- Validation: `test_blr_tf.jl` passed 206/206 assertions, including an exact four-hybrid
  partial-pool round trip. `test_blr_50k_worker.jl` passed 31/31 locked-design, 35/35
  miniature artifact-chain, and 60/60 Alpine-launch assertions. The calculated base and
  final split hashes reproduce their locked constants, shell wrappers pass `bash -n`, and
  `git diff --check` passes. No full production dataset was generated locally.
- Training interpretation: on the same old 50k dataset, the pasted three-member staged
  run ended at mean train/validation channel W1 of 3.3192/4.1541 days; the local simpler
  three-member histories ended at 3.0519/3.9351 days. This is an 8.8%/5.6% staged-run
  regression in that one metric, but the old histories lack the staged run's image-NMSE
  metric, so logs alone cannot establish the 2D tradeoff. The stable monotonic W1 curves
  do not indicate failed optimization. Keeping the recipe fixed isolates the much larger
  dataset-mix effect; copying the staged old-data models would permit a definitive common
  test-set W1, image-NMSE, marginal, gradient, and curvature comparison.
- Deviations/blockers: transfer-function resolution and smoothing were evaluated but not
  changed. Local matched microbenchmarks found that doubling cloud particles costs about
  2.1--2.4x per cloud draw and doubling both DiskWind axes costs about 4.3x per DiskWind
  draw; a warmed 60-map mixed shard took 20.6 s at current resolution and 50.4 s doubled.
  A small convergence-calibrated anti-aliasing study is recommended before paying that
  cost or changing physical target sharpness.

### T34 - Calibrated physical-map anti-aliasing with forward/target identity

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-signed-hybrid-morphologies`
- Started: 2026-08-31
- Intended changes: test whether a very small, mass-preserving anti-aliasing operator can
  reduce current-resolution DiskWind/cloud numerical noise relative to matched doubled-
  resolution maps; apply it only where convergence improves; and guarantee that the same
  smoothed transfer function both generates line light curves and supplies the training
  target.
- Calibration/evidence: `diagnose_blr_physical_antialias.jl` generated 20 matched maps in
  each family/tier stratum (80 total). Current maps used 100,000/250,000 short/long cloud
  particles and 256x512 DiskWind quadrature; references used 200,000/500,000 particles
  and 512x1024 quadrature with identical physical parameter draws. Candidate kernels were
  guarded to median high-resolution distortion image NMSE <=0.01, lag W1 <=0.10 day, and
  velocity W1 <=50 km/s. No smoothing was selected for already-converged short DiskWind
  maps. A 0.125 lag-neighbor mix improved 19/20 long DiskWind maps with a 37.98% median
  per-map NMSE reduction; a 0.0625 velocity mix improved 17/20 short cloud maps by 18.48%;
  and 0.0625 velocity plus 0.125 lag mixing improved all 20 long cloud maps by 36.48%.
  The selected kernels distort the doubled-resolution reference by at most approximately
  0.00165 median image NMSE and shift the median marginals by at most approximately 0.0047
  day and 3 km/s. The full report, candidate table, per-map table, candidate heatmap, and
  representative before/after maps with lag/velocity collapses are under
  `artifacts/physical_antialias_calibration_v2/`.
- Implementation: `conservative_neighbor_diffusion_v1` performs one simultaneous nearest-
  neighbor diffusion step per selected axis, preserving non-negativity and total mass.
  Lag diffusion begins at zero days, leaving all negative-lag cells exactly zero for
  causal physical maps. Smoothing occurs on the raw physical response before
  `_finalize_tf`; that function derives `psi_response`, `psi_target`, and `mean_profile`
  from the same result. `generate_observation` convolves the driver with this
  `psi_response` and saves the corresponding `psi_target`; hybrids combine already-
  finalized parent responses and likewise derive both forms together. Pool contracts now
  save the version and all eight family/tier mixing values. Base parts/pools are versioned
  as v5 and hybrid pools as v3, so stale unsmoothed shards fail closed.
- Validation: the calibration reproduced the exact selected settings on a second full
  80-map run. `test_blr_tf.jl` passed 238/238 assertions, including impulse mass,
  positivity, causal support, saved settings, and full cellwise response/target identity.
  `test_blr_forward.jl` passed 38/38, including a physical observation that retains the
  identical smoothed response and target through light-curve generation. The 100k worker
  passed 31/31 locked-design, 35/35 miniature artifact-chain, and 60/60 launcher checks;
  map-scaling regressions passed 17/17 and 13/13. Julia parsing, shell syntax, and
  `git diff --check` pass. No full production dataset was generated locally.
- Deviations/blockers: a single universal kernel selected zero smoothing because the
  extremely well-converged short DiskWind stratum dominated the aggregate optimum;
  independently guarded family/tier settings avoid degrading it. The superseded initial
  32-map calibration artifact was removed after the 80-map result reproduced the choices.

### T35 - Signed-hybrid25 ensemble diagnostic expansion and Figure 15 recovery plot

- Status: COMPLETE
- Actor: Codex / GPT-5
- Branch: `blr-signed-hybrid-morphologies`
- Commit: `9f26818`
- Started: 2026-09-03
- Intended changes: remove the dotted boundary curves from the horizontal uncertainty
  ribbon in sample-inversion panel e; replace the velocity-resolved centroid-only
  diagnostic with the four-panel moment-recovery Figure 15 design from Long et al.
  (2025); and regenerate both the median W1 suite and the ten-bin W1/image-NMSE suite.
- Implementation/evidence: `plot_blr_ensemble_diagnostics.jl` now draws the lag marginal
  as a borderless horizontal uncertainty polygon. Its `centroid_recovery` product now
  contains held-out, per-map comparisons of flux-weighted centroid lag, uncentered mean
  squared velocity, RMS lag extent, and centroid-centered RMS velocity extent. The moment
  definitions and 2x2 layout follow `DCNNPaper/bias_analysis.jl`; as in that source,
  response amplitudes are clipped at zero before use as weights, while the full signed
  lag coordinate grid is retained. The established output basename is preserved.
- Production outputs: the median W1 run regenerated 22 PNG/PDF products under
  `alpineModels/models_nested1d_signed_hybrid25_v1/diagnostic_plots`; the expanded run
  regenerated 174 products under `diagnostic_plots_deciles`, including 80 selected
  inversions exported as 160 PNG/PDF files across the 5%, 15%, ..., 95% quality-bin
  centers for both W1 and image NMSE. The four-panel PNG SHA-256 is
  `42b77707d863ba043240290622ed6a11279d9f7293d8eddffb7718264d00759d` in both suites.
  Its final styling uses LaTeX-rendered squared units, family-colored points matching the
  earlier diagnostic, and upper-left Pearson `r^2` annotations of 0.973, 0.991, 0.904,
  and 0.989 for centroid lag, squared velocity, lag extent, and velocity extent.
- Validation: `test_blr_ensemble_diagnostics.jl` passes all 52 assertions, including
  analytic checks of all four moment definitions and the horizontal-ribbon geometry;
  `git diff --check` passes. Both production runs completed on the GPU. Their selected-
  sample ensemble means agree with the saved artifact to peak-relative differences of
  `1.1124e-4` (median suite) and `7.0839e-5` (expanded suite). Direct image inspection
  confirmed the borderless panel-e ribbon and the intended four-panel recovery layout;
  the recovery PDFs are nonempty single-page files.
- Deviations/blockers: none. The existing velocity-centroid correlation remains in the
  machine-readable/Markdown summary as an evaluation metric, but its former standalone
  one-panel visualization has been replaced by the four per-map moment panels.

### T36 - Normalize panel-b velocity-unit typography

- Status: COMPLETE
- Actor: Codex / GPT-5
- Commit: `9f26818`
- Started: 2026-09-03
- Changed the squared-velocity labels from the legacy `\\rm` markup to the same upright
  `\\mathrm{km}\\,\\mathrm{s}^{-1}` markup used by the velocity-extent panel.
- Regenerated both four-panel recovery figures and refreshed the corresponding Markdown
  and JLD2 product hashes. The PNG SHA-256 is
  `1966e9e0e8da30c8804488553e8bbe3169fecd15f95be95842ab9eb3c5250db2` in both suites.
- Validation: direct image inspection confirms upright velocity units; the diagnostic
  test suite passes all 52 assertions and `git diff --check` passes.
