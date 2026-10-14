# Plan: Diagnose & Fix DCNN Training Plateau

> **Critical update, 2026-04-21:** this older plateau plan predates the
> discovery that the Rubin loader used to independently normalize every target
> band to the same sum. Loader-side scaling is now fixed, but generated targets
> and models still need regeneration/retraining before interpreting architecture,
> driving-head, or observation-pipeline experiments as the main cause of
> Rubin/AD failures. Checks below that expect every TF integral to be ~1 are
> stale for CNN targets; future checks should verify u-band/reference-band ratios
> are preserved.

## TL;DR

The CNN predicts accretion disk transfer functions Ψ(τ,λ) from sparse multi-band AGN lightcurves. Training loss improves for ~1 epoch then plateaus. Root causes identified across **five areas**: (1) missing driving lightcurve input makes the inverse problem under-constrained, (2) no transfer function shape diversity in training data (only AD), (3) architecture issues (oversized filters, no LR schedule, regularization dominance), (4) input normalization gaps, and (5) potential observation pipeline issues. The plan proposes controlled experiments ordered by expected impact.

---

## Phase 1: Quick Diagnostics (Priority: CRITICAL, ~1 day)

**Goal:** Confirm root causes before making changes. All steps are independent and can run in parallel.

### Step 1.1 — Verify data pipeline correctness
- Load a single sample from `rubin_training_10k.jld2`
- Extract stored `driving_mag`, `reprocessed_mag`, `τ_tf`, `Ψ_AD`
- Manually convolve driving (in flux space) with Ψ_AD → compare to stored reprocessed
- Confirm convolution happens on dense data BEFORE observation downsampling
- **File:** New diagnostic script or add to `run_diagnostics.jl`
- **Verification:** Residual between manual convolution and stored reprocessed < 1e-6

### Step 1.2 — Inspect input tensor statistics
- Load data via `loadRubinData()`, examine X tensor:
  - Per-channel mean and std (are lightcurves well-scaled?)
  - Per-channel min/max (any NaN/Inf?)
  - Histogram of observation mask density per band (how sparse?)
  - How many samples have near-zero variability (flat lightcurves)?
- **Verification:** Identify if some bands have orders-of-magnitude different scales

### Step 1.3 — Inspect target tensor statistics
- Examine Y tensor:
  - Fraction of near-zero values (expect ~90-95%)
  - Per-band TF peak locations and widths
  - Whether all 6 bands look identical (achromatic) for most samples → confirms user suspicion
  - Distribution of TF integral. Historical expectation was ~1.0 per band, but
    that is now stale for CNN targets; after the critical fix, u-band should set
    the reference scale and other bands should preserve relative sums.
- **Verification:** Quantify how many samples have truly chromatic vs effectively achromatic TFs

### Step 1.4 — Baseline loss analysis
- Compute zero-prediction baseline: MSE of predicting all-zeros
- Compute mean-prediction baseline: MSE of predicting average TF shape
- Compare to model's plateau loss
- **Verification:** If model loss ≈ zero-prediction loss, confirms network learned trivial solution

---

## Phase 2: Data-Level Fixes (Priority: HIGH, ~2-3 days)

**Goal:** Fix the training data to make the problem learnable.

### Step 2.1 — Add driving lightcurve as input channel (*depends on 1.1*)
- Modify `loadRubinData()` in `load_rubin_data.jl` to:
  - Extract `driving_mag` (or `driving`) from each JLD2 sample
  - Mean-subtract, interpolate/resample to the same 1-day grid as reprocessed LCs
  - Insert as channel 1 of X tensor (shift reprocessed to channels 2-7, masks to 8-13)
  - New input shape: `(nT, 13, nBatch)` — 1 driving + 6 reprocessed + 6 masks
- Update `CNN_ensemble_generalized` in `DCNN.jl`: change `nInputChannels` default from 12 to 13
- **Rationale:** Without the driving signal, the network performs blind deconvolution — a fundamentally harder problem. With driving + reprocessed, the network can learn the cross-correlation structure directly.
- **Key code locations:**
  - `load_rubin_data.jl`: `loadRubinData()` function (~line 147+)
  - `DCNN.jl`: `CNN_ensemble_generalized()` constructor
  - `train_rubin.jl`: argument parsing for `nInputChannels`

### Step 2.2 — Verify driving LC exists in JLD2 (*parallel with 2.1*)
- Open `rubin_training_10k.jld2`, check that `samples/i/driving_mag` (or similar key) exists for all samples
- If missing, will need to regenerate training data with driving included
- **Key code:** `generate_rubin_observations.jl` — verify driving is saved

### Step 2.3 — Add transfer function shape diversity
- Port from `challenge/generate_training_data.jl` the multi-shape TF generation:
  - 50% Novikov-Thorne AD (chromatic, current behavior)
  - 25% exponential decay: Ψ(τ) = exp(-(τ-τ_onset)/τ_scale), with random params
  - 25% Gaussian: Ψ(τ) = exp(-0.5((τ-μ)/σ)²), with random params
- Simple shapes should be **chromatic** (scale peak delay with wavelength) to teach the network wavelength dependence even for simple TFs
- **Rationale:** Currently all training samples have the same physical picture (Novikov-Thorne AD). Adding shape diversity prevents the network from overfitting to AD-specific features and teaches it to recover general transfer function shapes.
- **Key code:** `generate_training_data.jl` — add shape sampling logic

### Step 2.4 — Increase observation density experiment (*parallel with 2.1-2.3*)
- Create a diagnostic training set with artificially dense observations:
  - Take 100 samples, use the dense reprocessed lightcurves (pre-observation-sampling) as input
  - Set mask channels all to 1.0
  - Train for 20 epochs
- **Rationale:** If the network learns with dense data but not sparse data, the problem is observation sparsity / DRW gap-filling quality, not architecture
- **Verification:** Compare loss curves: dense-obs vs sparse-obs training

---

## Phase 3: Architecture & Loss Fixes (Priority: HIGH, ~1-2 days)

**Goal:** Fix architectural issues that prevent learning even with good data.

### Step 3.1 — Cap convolution filter sizes (*parallel with Phase 2*)
- Current: `largeFilter = ⌊nT/5⌋ = 730`, `mediumFilter2 = ⌊nT/10⌋ = 365`
- Proposed: Cap at `min(largeFilter, 150)` and `min(mediumFilter2, 100)`
- **Rationale:** Physical TF support is ~1-100 days. 730-point filters waste parameters and create very long receptive fields that may blur features. The network has 748K parameters in a single Conv(730,32→32) layer — more than most of the rest of the network combined.
- **Key code:** `DCNN.jl` lines ~60-65 (adaptive filter size computation)

### Step 3.2 — Add learning rate schedule
- Replace fixed `lr=3e-4` with cosine annealing:
  ```julia
  lr(epoch) = lr_min + 0.5*(lr_max - lr_min)*(1 + cos(π*epoch/max_epochs))
  ```
  With `lr_max=3e-4`, `lr_min=1e-6`
- Or try warmup + step decay: warmup 5 epochs to 3e-4, then ×0.5 every 15 epochs
- **Key code:** `DCNN.jl` `trainModel!()` function — add per-epoch LR adjustment

### Step 3.3 — Reduce regularization strength
- Current: `λ_tv_init=0.05`, `λ_curv_init=0.005` with `decay=0.95`
- At epoch 1: λ_tv=0.0475, λ_curv=0.00475 — these can dominate over tiny MSE gradients from sparse targets
- Proposed: Start with `λ_tv_init=0.01`, `λ_curv_init=0.001` OR disable for first 10 epochs then ramp up
- **Rationale:** Diagnostic notes confirm TV penalty actively suppresses fine structure learning
- **Key code:** `train_rubin.jl` hyperparameter defaults; `DCNN.jl` `loss_weighted_smooth()`

### Step 3.4 — Tune support weighting in loss
- Current: `support_weight=10.0, zero_weight=0.1` (ratio 100:1)
- Experiment with more aggressive weighting: `support_weight=50.0, zero_weight=0.01`
- Also try **masking** zero regions entirely (only compute loss where target > threshold)
- **Rationale:** Even with 10:1 weighting, ~95% zero targets contribute significant gradient noise

---

## Phase 4: Controlled Experiments (Priority: MEDIUM, ~3-5 days)

**Goal:** Systematically test each fix to identify which matter most.

### Step 4.1 — Ablation study on 100-sample smoke test
Run these experiments on `test_rubin_100.jld2` for fast iteration (each ~10 min):

| Experiment | Changes from baseline | Expected outcome |
|-----------|----------------------|-----------------|
| A. Baseline | Current code, no changes | Plateau at epoch 1 |
| B. +Driving input | Add driving LC as 13th channel | Significant improvement |
| C. +Dense obs | Use dense reprocessed (no sparse sampling) | Large improvement if sparsity is issue |
| D. +Filter cap | Cap filters at 150 | Modest improvement |
| E. +LR schedule | Cosine annealing | Break plateau |
| F. +Low regularization | λ_tv=0.01, λ_curv=0.001 | More structure in predictions |
| G. B+D+E+F combined | All fixes together | Best performance |

### Step 4.2 — Scale winning configuration to 10k
- Take winning combination from 4.1
- Train on `rubin_training_10k.jld2` with `n_augment=3` (30k effective samples)
- Run for 100 epochs with autostop
- Compare ensemble members for consistency

### Step 4.3 — Regenerate training data with shape diversity (*if 2.3 completed*)
- Generate new 10k dataset with mixed TF shapes
- Retrain with winning architecture configuration
- Compare to AD-only dataset

---

## Phase 5: Advanced Diagnostics (Priority: LOW, ongoing)

### Step 5.1 — Gradient flow analysis
- Log gradient norms per layer during training
- Check for vanishing/exploding gradients
- Verify channel attention actually learns non-uniform weights

### Step 5.2 — Prediction visualization
- Plot predicted vs true TFs for specific samples at each epoch
- Track whether predictions evolve from all-zeros to structured or stay flat
- Use existing `diagnostic_plots.jl` framework

### Step 5.3 — Augmentation leakage check
- Current train/test split may put different DRW augmentations of same sample in both sets
- Fix: Split by SAMPLE first, then augment within each set
- **Key code:** `load_rubin_data.jl` train/test split logic

---

## Relevant Files

- [load_rubin_data.jl](load_rubin_data.jl) — Add driving LC extraction, fix train/test split, verify data loading
- [DCNN.jl](DCNN.jl) — `CNN_ensemble_generalized()` input channels, filter size caps, LR schedule in `trainModel!()`, loss function tuning
- [train_rubin.jl](train_rubin.jl) — Hyperparameter defaults, experiment configuration
- [generate_training_data.jl](generate_training_data.jl) — Add TF shape diversity (port from `challenge/generate_training_data.jl`)
- [generate_rubin_observations.jl](generate_rubin_observations.jl) — Verify driving LC is saved to JLD2
- [smoke_test_rubin.jl](smoke_test_rubin.jl) — Quick ablation experiments
- [run_diagnostics.jl](run_diagnostics.jl) — Pipeline verification tests
- [diagnostic_plots.jl](diagnostic_plots.jl) — Visualization of predictions vs truth
- [challenge/generate_training_data.jl](challenge/generate_training_data.jl) — Reference for TF shape diversity implementation

## Verification

1. **Phase 1 complete:** All diagnostic checks pass, root causes confirmed with numbers
2. **Phase 2 complete:** `loadRubinData()` returns (nT, 13, N) tensor with driving as channel 1; TF diversity in data generation
3. **Phase 3 complete:** Architecture changes compile and run without errors on smoke test  
4. **Phase 4 complete:** At least one experiment configuration shows sustained loss decrease beyond epoch 1
5. **Full success:** Validation loss decreases monotonically for >10 epochs on 10k dataset; predicted TFs show wavelength-dependent structure matching truth

## Decisions

- **Driving as input is the #1 priority** — without it, the problem is fundamentally under-constrained (blind deconvolution vs informed deconvolution)
- **TF shape diversity is #2** — prevents overfitting to AD-specific structure, teaches general TF recovery
- **Architecture fixes are #3** — important but secondary to data formulation
- **Scope:** This plan covers diagnosis and fixing the training plateau. It does NOT cover: ensemble uncertainty quantification, deployment, or comparison to non-CNN methods
- **The previous code (overwritten) included driving as input** — the current version dropped it, which is the most likely single cause of the plateau

## Further Considerations

1. **DRW gap-filling quality**: If dense-obs experiment (2.4) dramatically outperforms sparse-obs, consider improving gap-filling (e.g., GP with learned kernel instead of fixed DRW) or encoding uncertainty in gap-filled regions
2. **Achromatic BLR contamination**: ~33% of test samples have BLR contamination but 0% of training samples do. Consider adding BLR-contaminated samples to training data OR removing BLR from test evaluation initially
3. **Input normalization**: Currently only mean-subtracted. Consider per-band z-score normalization (subtract mean, divide by std) so all channels have comparable scale for the network

---

## Critical Review (Opus, 2026-03-13)

### What the plan gets RIGHT

**1. Missing driving lightcurve is the #1 issue — strongly agree.** The old working
code (`getData_NEW` in DCNN.jl:334+) explicitly provides C(t) (driving continuum) as
channel 1 and L(t) (emission line) as channel 2. The CNN learns the cross-correlation
between C and L at each time position — a well-posed local operation. The current Rubin
code dropped C(t) entirely, giving the network only the 6 reprocessed lightcurves
L_band(t). Confirmed: `generate_rubin_observations.jl:275` saves `driving_mag`
(downsampled to ~10 samples/day) to JLD2, so the data IS available — it just isn't loaded.

**2. The sparse-target diagnosis is correct.** With nT_out=300, the non-zero TF support is
~50-100 points per band. The weighted loss (support_weight=10, zero_weight=0.1) does
address this — the effective contribution is ~95% from the support region. This was
already partially fixed in the 2026-03-04 changes.

**3. Filter size concern is valid.** A Conv(730, 32->32) layer alone has ~748K parameters.
This is more than necessary for TFs with ~100-day support.

**4. Regularization dominance concern is valid.** TV penalty actively smooths predictions,
competing with the MSE signal in the support region.

### What the plan gets WRONG or OVERESTIMATES

**1. TF shape diversity is NOT priority #2 — it should be much lower.** The plan argues
for adding exponential/Gaussian TF shapes as a high-priority fix. But if the network can't
learn *any* shape (including the current Novikov-Thorne AD shapes), adding more shapes won't
help. Shape diversity is a generalization concern — it matters AFTER the network can
actually learn from the training data. **Move Step 2.3 to Phase 4 or 5.** It's a
"nice-to-have after the network works" item, not a "make the network work" item.

**2. The plan overstates the sparsity problem.** It says "~95% zero targets contribute
significant gradient noise" (Step 3.4). But with the current weighted loss, the effective
weighted MSE contribution is:
- Non-zero region: ~50 pts × 6 bands × weight 10 = 3000
- Zero region: ~250 pts × 6 bands × weight 0.1 = 150
- Support fraction: 3000/3150 ≈ 95% of loss from support

The weighting IS already effective. Increasing to 50:0.01 risks destabilizing training
(very steep loss landscape in the support region, near-zero gradients elsewhere). The
current 10:0.1 ratio is reasonable. **Don't chase more aggressive weighting until after
driving is added.**

**3. Step 2.4 (dense observation experiment) is less useful than it seems.** The DRW
gap-filling already provides dense 1-day lightcurves — the mask channels tell the network
which points are real vs gap-filled, but the LC channels are already densely sampled. Setting
masks to all-ones wouldn't change the LC values, just the mask. This test would mostly tell
you whether the network can extract information from the mask channels, not whether sparsity
is the issue.

### What the plan MISSES

**1. CRITICAL: The architecture + output truncation creates a locality problem.** The CNN
uses `SamePad` everywhere, so output position `i` has a receptive field centered around input
position `i`. The loss only evaluates `ŷ[1:300]` (first 300 time points). This means:

- The gradients only flow through output positions 1-300
- These output positions have receptive fields centered on the *start* of the lightcurve
- With the stacked layers, the effective receptive field is maybe ~1500 days total
- But the lightcurve covers 3653 days (10 years)
- **The network can only "see" roughly the first half of the input when producing the TF output**

More importantly: the old working model produced `Ψ(τ)` for every lag `τ` from 0 to nT.
For the old data, nT was small (~1001 points, ~100 days), so the output covered the full
lag range and the local receptive field was appropriate. Now nT=3653 but the TF is truncated
to 300 points — this means the first 300 output positions must encode information about
the *entire* lightcurve.

**This is an inherent limitation of using SamePad + truncation.** The architecture is designed
for problems where output position `i` depends primarily on input near position `i`. For
TF recovery, you need global information (the entire lightcurve constrains the TF at every lag).

**Fix:** After adding the driving lightcurve back, this becomes less critical because the
local cross-correlation between C(t) and L(t) at each position directly encodes TF
information. But for optimal performance, consider:
- Adding a global pooling branch (like the ChannelAttention, but for the time dimension)
- Or cropping the input to match the output range: use only `x[1:300+receptive_field]` instead
  of all 3653 points

**2. The model outputs 3653 points but only 300 are evaluated — wasted computation.** Every
forward pass computes 3653 × 6 output values, but 3353 × 6 = 20,118 per sample are
immediately discarded by the loss function slicing `ŷ_full[1:nT_out]`. This wastes ~92%
of the forward-pass computation and GPU memory. Consider adding a slicing/cropping layer
inside the model:
```julia
# At the end of the Chain, before the final Conv:
x -> x[1:nT_out, :, :]
```
This would save significant GPU memory and compute, especially at scale on A100.

**3. The autostop logic won't trigger on a plateau.** Looking at `trainModel!` lines 650-681:
the autostop checks whether `loss[current] - loss[old] > 1e-5`, i.e., whether loss has
*increased*. A flat plateau (loss neither increasing nor decreasing) will NOT trigger
autostop. The model will train for all `maxEpochs` with no improvement, which is fine for
debugging but wastes time in production. The LR reduction (line 658) also only triggers
when loss increases, not when it plateaus.

**Fix:** Add a plateau detection condition: trigger when
`abs(loss[current] - loss[old]) < plateau_threshold` for `autostopMemory` consecutive epochs.

**4. BatchNorm on binary mask channels.** The first layer is `BatchNorm(nInputChannels, elu)`.
The mask channels (7-12) are binary {0, 1} with ~5% ones. BatchNorm will normalize these
to mean≈0, std≈1, producing values around -0.23 (for zeros) and +4.3 (for ones) roughly.
The `elu` activation will then pass through both positive and negative values. This is
functional but suboptimal — the network has to learn that the normalized mask values encode
observation presence. Consider: either skip BatchNorm for the mask channels, or keep mask
channels unnormalized and only normalize the LC channels.

**5. The driving lightcurve resolution is insufficient.** `generate_rubin_observations.jl:274`
downsamples the driving to ~10 samples/day (ds_step ≈ 144 for 60-second cadence):
```julia
ds_step = max(1, round(Int, 0.1 / dt_days))  # step to achieve ≤0.1 d cadence
```
This gives ~36,500 points over 10 years. When loading, `loadRubinData` interpolates
everything to a 1-day grid (3653 points). So the driving will be resampled down to 1/day,
which is fine. But verify this interpolation works correctly — the stored driving has its
own time grid (not the 1-day grid), so you'll need to either:
- Interpolate from the stored ~0.1-day grid to the 1-day grid (straightforward)
- Or use the fact that every 10th point of the driving aligns closely with the daily grid

**6. Train/test split leakage is more serious than "minor".** With n_augment=3, each
physical sample produces 3 augmented samples. The split at `load_rubin_data.jl:367-368`
shuffles all `n_total = n_samples * n_augment` indices together. With 100 samples ×
3 augments = 300 total and 80/20 split: each physical sample has ~49% probability of
having at least one augmentation in both train and test. Since all augmentations share
identical Y values (same TF), this is a mild form of target leakage. It doesn't make the
validation loss misleading by much, but it means validation metrics are optimistic.

**Fix:** This is simple — split the physical sample indices first, then expand to augments:
```julia
sample_perm = shuffle(rng, 1:n_samples)
n_train_samples = floor(Int, n_samples * trainFrac)
train_samples = sample_perm[1:n_train_samples]
# Then expand: train_idx = [((s-1)*n_augment+k) for s in train_samples for k in 1:n_augment]
```

**7. The loss is summed over batches, not averaged.** The plan mentions this as a
"cosmetic" issue (diagnostic_notes.txt item 1.2), but it also affects the autostop
threshold (`1e-5`). With summed loss, the scale depends on number of batches, making the
autostop threshold effectively meaningless as a physical quantity. The plan correctly
identifies the fix but underestimates its importance for the autostop and LR reduction logic.

### Revised Priority Ordering

1. **Add driving lightcurve as input** (Plan Step 2.1) — CRITICAL, do first
2. **Cap filter sizes** (Plan Step 3.1) — HIGH, easy win, do in parallel with #1
3. **Reduce regularization** (Plan Step 3.3) — HIGH, can do immediately
4. **Fix train/test split leakage** — MEDIUM, simple code change
5. **Fix loss reporting** (normalize by n_batches) — MEDIUM, one-line fix
6. **Add LR schedule** (Plan Step 3.2) — MEDIUM, helps after #1-3 are done
7. **Model output truncation** (add slicing layer) — LOW-MEDIUM, efficiency gain
8. **TF shape diversity** (Plan Step 2.3) — LOW, only after network can learn AD shapes
9. **Dense observation experiment** (Plan Step 2.4) — LOW, less informative than it seems

### Specific Recommendations for Phase 1 Diagnostics

The existing `run_diagnostics.jl` already covers Steps 1.2-1.4 thoroughly. Before writing
new diagnostic code, just RUN the existing diagnostics:
```bash
julia run_diagnostics.jl <model_path> challenge/test_rubin_100.jld2 \
    --drw_cache smoke_drw_cache.h5 --nT_out 300
```

For Step 1.1 (pipeline verification), a quick sanity check can be done interactively:
```julia
using JLD2
jldopen("challenge/test_rubin_100.jld2") do f
    k = first(keys(f["samples"]))
    println(keys(f["samples/$k"]))  # check if driving_mag exists
end
```

### Bottom Line

The plan is 80% good. The #1 diagnosis (missing driving) is correct and backed by the code
history. The main gaps are: overvaluing TF shape diversity (it won't help until the
network works), missing the locality/truncation mismatch, and missing the wasted
computation from producing 3653 output points when only 300 are used. The suggested
experimental sequence is reasonable but should swap Steps 2.3 and 3.1 in priority.

---

## The Driving Lightcurve Problem (discussion, 2026-03-13)

### Why the driving was dropped

The driving lightcurve (X-ray/EUV corona emission) is **not observable** in real Rubin/LSST
data. Even the bluest band (u) is a reprocessed signal — it's the disk response to the
driving, not the driving itself. Sometimes people use u-band as a proxy (shortest delay),
but physically it's still L_u(t) = (C * Ψ_u)(t), not C(t).

A model trained with explicit driving input cannot be deployed on real data.

### The problem IS identifiable without the driving

With 6 bands sharing the same unseen driving C(t):

    L̃_i(ω) = C̃(ω) · Ψ̃_i(ω)    for i = 1...6

The ratio of any two bands' Fourier transforms gives the TF ratio directly:

    L̃_i / L̃_j = Ψ̃_i / Ψ̃_j

With normalization (∫Ψ dτ = 1), physical priors (delays increase with λ), and 6 bands
(15 unique pairs), the system is mathematically identifiable. The challenge is that a
local-receptive-field CNN isn't naturally suited to exploiting this global structure from
sparse noisy data.

### Proposed solution: Auxiliary driving reconstruction head

Add a second output head that predicts the driving during training (supervised by the
simulation's known driving). At inference the driving head is dropped, but the shared
encoder has learned to internally represent the driving signal.

```
Multi-band input (12 ch) → Shared encoder → Feature map
                                               ├→ TF decoder → 6-band Ψ(τ)    [primary]
                                               └→ Driving decoder → Ĉ(t)       [aux, train only]
```

Training loss: L_total = L_TF + α · L_driving, with α decaying over training.

This approach:
- Uses simulation data fully (driving is available during training)
- Forces the encoder to learn a useful driving representation
- Works at inference without any unobservable input
- Produces a bonus scientific output (estimated driving signal)

Other considered approaches:
1. **Physics-informed reconstruction loss** — verify predicted TFs convolved with estimated
   driving reproduce observed LCs (self-supervised, no true driving needed)
2. **Global temporal attention** — let output positions attend to the full input sequence
3. **Cross-correlation input channels** — pre-compute inter-band CCFs as extra features

**Decision:** Start with auxiliary driving head (#1 above). Can layer on reconstruction
loss (#2) and global attention (#3) later if needed. Full implementation plan in
`auxiliary_head_plan.md`.
