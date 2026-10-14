# Plan: Fix "All Models Learn Similar TFs Regardless of Input"

> **Critical update, 2026-04-21:** the original diagnosis that per-band target
> normalization is bad was correct. The later March 28 decision to revert to
> per-band target normalization is now superseded and should be treated as a
> critical error, not the current intended design. The loader-side scaling is now
> fixed, but stored/generated targets still need regeneration so u-band/reference
> band amplitude ratios exist in the data. See
> `../RUBIN_CRITICAL_NORMALIZATION_FIX.md`.

## Context

After fixing the DRW cache corruption (inverted kernel scale + wrong `condition()` unpacking) and implementing the dual-head CNN with chromatic TFs, models now train without immediate plateaus. However, diagnostic plots reveal all ensemble members predict very similar transfer functions regardless of the input lightcurves -- a classic "mean prediction" collapse.

**Root cause analysis** identified two key information bottlenecks:

1. **Mean-subtraction per band** removes absolute inter-band magnitude offsets (the SED shape), which directly encodes disk temperature profile and therefore TF width/shape
2. **Per-band TF normalization to sum=1** removes relative amplitude ratios between bands in the CNN target -- the model can only learn shape differences, not that y-band response is physically broader than u-band

Both are addressed in Priority 1. Data regeneration is required for the TF normalization fix.

---

## Priority 1A: Restore Color/SED Information as Input Channels

**Why**: `rubin_mean_mags` (6-element vector: per-band absolute magnitudes) is already stored in every JLD2 sample. This is the most informative feature the CNN is currently missing -- it encodes disk size/temperature directly. No data regeneration needed.

### Changes

#### `load_rubin_data.jl` -- Add 6 color channels to X tensor

- Expand X from `(nT, 12, n_total)` to `(nT, 18, n_total)` -- 6 LC + 6 mask + 6 color
- In the per-sample loop (~line 248), read `rubin_mean_mags` from JLD2: `samples/$key/rubin_mean_mags`
- Fill channels 13-18: each is a constant (same value at every time step) equal to that band's mean magnitude
- Normalize the mean mags to a reasonable range (subtract median ~22, divide by ~3) so they're O(1) like the other channels
- Same color values for all augmentation draws of the same sample
- Add `--no_color` flag to revert to 12-channel mode for A/B comparison

#### `DCNN.jl` -- Verify input channel handling

- Both `CNN_ensemble_generalized` and `CNN_dual_head` already derive nInputChannels from `inputShape[2]` -- verify this works when X is 18 channels instead of 12
- **Keep BatchNorm** at the input: it normalizes across the batch dimension, so inter-sample magnitude differences survive. GroupNorm/InstanceNorm would destroy constant color channels (zero variance over time dim).

#### `train_rubin.jl` -- Update input channel count

- Change `nInputChannels = 12` to `nInputChannels = 18` (or 12 if `--no_color`)

#### `smoke_test_rubin.jl` -- Update shape assertions

- Update expected channel count from 12 to 18
- Add assertion that color channels are non-zero and vary across samples

---

## Priority 1B: Reference-Band TF Normalization + Data Regeneration

**Why**: Currently 5 independent locations normalize each band's TF to `sum=1`:

| Location | File | Line(s) | Purpose |
|----------|------|---------|---------|
| `generate_transfer_function` | `ADtransfer.jl` | 484-488 | AD TFs at generation |
| `generate_simple_tf` | `generate_test_data.jl` | 272-274 | Simple TFs at generation |
| `BLR_contaminate` | `ADtransfer.jl` | 1016-1023 | Re-normalizes before BLR blending |
| Convolution interpolation | `generate_test_data.jl` | 451-454 | Interpolation for convolution step |
| `interp_tf_to_grid` | `load_rubin_data.jl` | 88-97 | Load-time interpolation to output grid |

The fix: normalize all bands by u-band's sum (reference band). u-band sums to 1.0; other bands reflect their physical relative amplitude. A y-band TF that is 3x broader would sum to ~3.0.

**Important**: Per-band normalization must be KEPT for the convolution step (#4 above) -- the SED scaling is applied separately after convolution (via `mean_mags` in `lsst_pipeline.py:110`), so the convolution physics requires each band's TF to integrate to 1. Reference-band normalization is only for the saved CNN target (Psi_AD) and load-time interpolation.

### Changes (generation side)

#### `challenge/ADtransfer.jl` -- `generate_transfer_function` (line 484-488)

Change from:
```julia
for i_lam in 1:n_lam
    total = sum(Psi[:, i_lam])
    if total > 0; Psi[:, i_lam] ./= total; end
end
```
To:
```julia
ref_total = sum(Psi[:, 1])  # u-band (column 1) is reference
if ref_total > 0
    Psi ./= ref_total  # all bands divided by u-band sum
end
```

#### `challenge/generate_test_data.jl` -- `generate_simple_tf` (line 272-274)

Same change: normalize all columns by column 1's sum instead of each column independently.

#### `challenge/generate_test_data.jl` -- convolution path (line ~555-565)

After `Psi_AD = Psi_pure` (reference-band normalized, saved as CNN target), create a per-band normalized copy for convolution:
```julia
Psi_for_conv = copy(Psi_pure)
for b in axes(Psi_for_conv, 2)
    s = sum(Psi_for_conv[:, b])
    if s > 0; Psi_for_conv[:, b] ./= s; end
end
```
This is only needed in the no-BLR path. `BLR_contaminate` already re-normalizes per-band internally (line 1016-1023), so it produces a per-band normalized result regardless.

#### `challenge/ADtransfer.jl` -- `BLR_contaminate` (line 1016-1023)

No change needed. It takes Psi_AD (now reference-normalized), internally re-normalizes per-band for combining with BLR, and returns per-band normalized Psi_contaminated. This is correct because BLR_contaminate output is used for convolution.

### Changes (load side)

#### `load_rubin_data.jl` -- `interp_tf_to_grid` (line 88-97)

Change to NOT normalize per-band. Instead, the calling code will:
1. Interpolate all 6 bands to the output grid (clip to >= 0)
2. Normalize all 6 bands by u-band's interpolated sum

```julia
function interp_tf_to_grid(tau_tf, Psi_band, t_grid)
    itp = LinearInterpolation(tau_tf, Psi_band, extrapolation_bc=0.0)
    vals = max.(itp.(t_grid), 0.0)
    return Float32.(vals)  # no per-band normalization
end
```

Then in `loadRubinData`, after interpolating all 6 bands for a sample:
```julia
ref_sum = sum(Y[1:nT_y, 1, idx])  # u-band sum
if ref_sum > 1e-10
    Y[1:nT_y, :, idx] ./= ref_sum
end
```

### Data Regeneration

After the generation-side changes:
1. Regenerate 100-sample test set: `julia challenge/generate_test_data.jl` (quick, local)
2. Regenerate DRW cache: `python challenge/preprocess_drw.py`
3. Regenerate 10k training set on HPC

### Loss function consideration

With reference-band normalization, y-band TF values will be larger than u-band. The `support_weight` / `zero_weight` thresholding (`y > 1e-6`) still works. MSE will naturally weight redder bands more heavily (larger values = larger squared errors). This is likely beneficial but should be monitored.

---

---

## Status Updates (2026-03-28; superseded where marked)

### P1A: Color Channels — IMPLEMENTED, now testing
Code implemented in `load_rubin_data.jl` (channels 13-18), `train_rubin.jl` (`--no_color` flag), `DCNN.jl` (auto-detects 18 channels). No data regeneration needed.

### P1B: Reference-Band TF Normalization — STALE REVERT, DO NOT FOLLOW
- **Refband sum norm** (u-band sum=1) was implemented in `ADtransfer.jl` and v3 data was generated with it. However, this is **not self-consistent** with lightcurve generation: convolution uses per-band sum=1 TFs, and SED scaling cancels in magnitude space after mean-subtraction. Asking the model to learn refband-normalized TFs when the lightcurves were generated with per-band-normalized TFs creates a mismatch.
- **Reverted to per-band sum=1** at load time in `load_rubin_data.jl` (regardless of how TFs are stored in the JLD2). Added `y_scale=50` to scale values into O(0.1-1.0) range (median u-band peak ≈ 1.0).
- P1B's refband normalization in the generation code (`ADtransfer.jl`) is harmless — the loader re-normalizes per-band anyway.

This revert is now known to be the wrong outcome for the CNN target. The correct
split is:
- convolution kernel: per-band normalized
- CNN target: u-band/reference-band normalized

The loader must not re-normalize each band independently. It should apply a
single scale factor from the u-band target after interpolation, preserving the
relative band sums.

### P1B alone (no color channels) — INSUFFICIENT
Tested with `--no_color` (12 input channels). **Mean prediction collapse persists in test set.** Model overfits (train loss keeps decreasing, test loss elbows at epoch 5). Root cause: mean-subtraction of lightcurves removes all SED/color info from X, and per-band sum=1 target has no inter-band amplitude info. Without either, the model lacks discriminating features.

### Current experiment
**STALE:** Training with **per-band sum=1 + y_scale=50 + color channels (P1A)** is no longer an acceptable target setup. Also, the local 50k WFD/DDF model configs checked on 2026-04-21 use 12 input channels, not 18, so they are not the color-channel configuration described here.

---

## Priority 2 (subsequent): Widen TF Diversity in Training Data

Many training samples have near-delta-function TFs at 1-day resolution (low-mass AD, compact simple shapes). This incentivizes predicting a spike near lag 0. Potential fixes (combine with the data regeneration from P1B):
- Restrict `log_mass` to [7, 10] or oversample high-mass systems
- Increase simple shape scale parameters (exponential tau_scale min from 0.5 to 2.0)
- Log-uniform sampling of scale parameters

## Priority 3 (subsequent): Loss Function Tuning

- Increase `support_weight` from 10 to 50-100
- Reduce TV/curvature penalties further (or start them at 0 and ramp up)
- Consider KL divergence instead of MSE
- Quick hyperparameter experiments -- no code architecture changes

## Priority 4 (subsequent): Driving Head Balance

- Try `alpha_drv_init=0.1` instead of 1.0 so TF loss dominates from the start
- Single CLI flag change

---

## Key Files to Modify

| File | Change | Priority |
|------|--------|----------|
| `load_rubin_data.jl` | Read `rubin_mean_mags`, expand X to 18 channels, `--no_color` | P1A |
| `load_rubin_data.jl` | Remove per-band target renormalization; apply one u-band-derived scale to all bands | Critical |
| `DCNN.jl` | Verify constructors handle 18 input channels | P1A |
| `train_rubin.jl` | Update nInputChannels=18, `--no_color` flag | P1A |
| `smoke_test_rubin.jl` | Update shape assertions for 18 channels | P1A |
| `challenge/ADtransfer.jl` | Save/return separate CNN target and per-band convolution kernel, or otherwise preserve target ratios | Critical |
| `challenge/generate_test_data.jl` | Save u-band/reference-band-normalized targets; keep per-band-normalized copies for convolution | Critical |
| `challenge/generate_training_data.jl` | Same normalization changes as test data | Critical |

## Verification

1. **Smoke test**: passes with corrected input channel count and reference-band normalized TF targets
2. **Sanity check**: verify u-band TFs sum to the chosen reference scale and redder bands are not all forced to the same sum
3. **Quick A/B**: Train 5 epochs on 100 samples. Compute std of predicted TFs across test samples -- should increase vs old model (diverse predictions, not one average shape)
4. **Correlation test**: predicted TF centroid (mean lag) vs true TF centroid should show positive correlation
