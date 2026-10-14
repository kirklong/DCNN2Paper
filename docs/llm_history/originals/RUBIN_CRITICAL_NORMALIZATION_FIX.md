# Critical Rubin TF Normalization Fix

**Date identified:** 2026-04-21
**Loader fix:** implemented 2026-04-21 in `load_rubin_data.jl`.
**Target-generation fix:** implemented 2026-07-11 in `challenge/ADtransfer.jl`,
`challenge/generate_test_data.jl`, `challenge/generate_crossed_pools.jl`, and
`generate_toy_data.jl` (see "Generation-Side Fix" below).
**Light-curve forward fix:** implemented 2026-07-21 via
`forward_response.jl` and all generator families. See `FIX_AMPLITUDE_PLAN.md`.
**Severity:** Critical for any models trained before this fix. Existing
Rubin/WFD/DDF training targets and trained models may discard inter-band
transfer-function amplitude ratios.

## What Is Wrong

Before the 2026-04-21 loader fix, `loadRubinData` normalized every output
transfer-function band independently after interpolation, then multiplied all
bands by `y_scale`. That meant the model saw targets where each band had the
same discrete sum (`y_scale`, usually 50), regardless of how the target was
generated or stored.

This overrode any u-band/reference-band normalization that may have been
intended during generation.

The local 50k WFD/DDF 1yr, 3yr, and 10yr datasets sampled on 2026-04-21 were
also already stored with every `Ψ_AD` band integrating to 1.0. Therefore those
stored data still erase the relative TF amplitude information that the model was
supposed to learn. The loader fix cannot recover ratios that are absent from the
stored file.

This is not peak normalization. Peaks differ by band because the shapes are
broader or narrower. The error is equal-area/equal-sum normalization per band.

## Evidence

- The pre-fix `load_rubin_data.jl` divided each band by its own `band_sum`
  before applying `y_scale`.
- `train_rubin.jl` trains directly on the returned `trainY`.
- Current 10yr WFD/DDF training logs report:
  `TF sum per band ... [50, 50, 50, 50, 50, 50]`.
- A loader check with deliberately distorted stored target integrals
  `[1.0, 3.0, 0.5, 2.0, 0.25, 4.0]` still returned training-target sums
  `[50, 50, 50, 50, 50, 50]`.
- First-100-sample checks of the current local 50k WFD/DDF 1yr/3yr/10yr files
  found stored `Ψ_AD` integrals equal to `[1, 1, 1, 1, 1, 1]`.

## Required Fix

Use two explicit transfer-function products:

1. **Forward response:** u-band/reference-band normalized and amplitude-bearing.
   It must not be independently normalized by band.
2. **CNN target:** u-band/reference-band normalized, preserving physical
   inter-band amplitude ratios. The u-band target should be scaled to the
   chosen training scale; every other band must be multiplied by the same scalar.

The loader must not normalize each band independently. After interpolation to
the model output grid, it should compute one scalar from the u-band target, as
implemented in `load_rubin_data.jl` on 2026-04-21:

```julia
ref_sum = sum(Y[:, 1, col])
scale = ref_sum > 1e-10 ? y_scale / ref_sum : 1.0
Y[:, :, col] .*= scale
```

Do not loop over bands and divide by each band's own sum.

## Generation-Side Fix (implemented 2026-07-11)

Four layers of per-band flattening were removed so stored targets carry
physical inter-band amplitude ratios:

1. **`challenge/ADtransfer.jl` `generate_transfer_function`** (root cause for
   AD TFs): the response weight map was divided by the per-band total
   `dflux0_nu` before binning, so every band's histogram summed to ≈ 1 by
   construction — the final reference-band normalization was a no-op. The
   weight map is now accumulated in absolute `∂B_ν/∂T` response units and only
   the whole matrix is divided by the u-band sum. AD band ratios now reflect
   the disk's F_ν response spectrum (typically 0.8–1.5× u, varying per system).
2. **`challenge/generate_test_data.jl`**: `Ψ_AD` targets (sample generation and
   the on-disk AD pool in `build_balanced_ad_pool`) use
   `normalize_tf_reference_band!` (whole matrix ÷ u-band sum). Simple shapes
   keep unit-peak raw bands, so their amplitude ratio ≈ chromatic stretch
   `s_b ≈ (λ_b/λ_u)^(4/3)` — self-consistent with their delay scaling.
   The 2026-07-21 forward fix now uses this amplitude-bearing response directly.
3. **BLR-contaminated targets**: `BLR_contaminate` still returns a per-band
   shape mixture, but the amplitude-bearing `Ψ_contaminated` response is rebuilt
   with `contaminated_target_from_kernel`: band amplitude
   `T_b = A_b / (1 − f_b)` (AD amplitude boosted by the BLR share of the
   variable response), then u-band anchored.
4. **`generate_toy_data.jl`** (50k WFD/DDF profile generator): same fixes in
   its `build_ad_pool`, `generate_simple_tf`, `stretch_tf_observer_frame`, and
   BLR/storage path. `challenge/generate_crossed_pools.jl` likewise.

New metadata includes `metadata/target_normalization = "reference_band_u"` and
`metadata/forward_response_model = "additive_fractional_flux_v1"`.
`ADtransfer.mean_time_delay` now normalizes per band internally so it is
correct for both conventions.

**Verification tooling:** `challenge/check_tf_normalization.jl <file.jld2>`
prints stored per-band target sums and exits nonzero when ratios are missing
(confirmed to fail on the bugged 2026-04-21 50k files and pass on fixed
output). `smoke_test_rubin.jl` Step 4 now asserts inter-band ratio structure
in loaded training targets.

**Consequence:** datasets generated before 2026-07-21 must be regenerated even
if their stored targets already have correct ratios. Their light curves were
generated with independently normalized kernels, so the ratios are absent from
the inputs. Crossed pools must also be regenerated because they now store
`Ψ_response` rather than `Ψ_for_conv`.

## Verification Before Retraining

Before launching another large training run:

- Check stored target integrals for multiple samples. u-band should be near 1
  and redder-band integrals should not all be exactly 1.
- Check the loader output on a small dataset with intentionally non-equal stored
  band integrals. Loaded `trainY` sums should preserve those ratios after the
  common u-band scale is applied.
- Inspect the training log's band-sum ratios. Equal ratios indicate the stored
  target still lacks inter-band amplitude information, even though the loader
  now preserves whatever ratios are present.
- Confirm the forward response retains the stored inter-band areas and that
  changing one area changes the corresponding fractional light-curve amplitude.

## Consequences

Existing local 50k WFD/DDF models and predictions should be treated as pipeline
smoke outputs, not final scientific predictions, because they were trained on
stored targets that removed the inter-band TF amplitude ratios.

Architecture, cadence, color-channel, and plotting work done around these runs
may still be useful, but model-quality conclusions are confounded until this
normalization issue is fixed and the models are retrained.
