# Rubin Native Pure-Target Generation Plan

> **Critical update, 2026-04-21:** this plan's per-band target normalization is
> now known to be a critical error for CNN targets. Per-band normalization is
> forbidden for both model targets and the additive fractional-flux forward
> response. Both must preserve u-band/reference-band amplitude ratios. See
> `RUBIN_CRITICAL_NORMALIZATION_FIX.md`.

## Goal

Bring the realistic Rubin generation pipeline back in line with the toy-data lessons that mitigated the loss elbow:

- train against pure accretion-disk transfer functions (`Ψ_AD`) by default,
  with the future corrected target using u-band/reference-band normalization;
- preserve the generator's native transfer-function support instead of clipping to the old fixed storage grid;
- keep simple shape transfer functions inside the intended training output space, including the initially retained negative-lag region;
- use controlled toy-style chromatic delay scaling rather than fully random chromatic ordering;
- keep no-DRW training runs from silently duplicating identical interpolated inputs.

## Implementation Steps

1. Store native transfer functions in `challenge/generate_test_data.jl`.
   Newly generated samples must save native `τ_tf`, a u-band/reference-band-normalized `Ψ_AD` CNN target, the amplitude-bearing forward response, native contaminated `Ψ_contaminated` when BLR is present, and native `Ψ_BLR`. The old fixed `OUTPUT_GRID_TAU` helpers can remain for compatibility, but the Rubin path will not use them for storage.

2. Make `Ψ_AD` the pure training target by default.
   BLR-contaminated transfer functions remain saved as an observed/convolved kernel and as diagnostics, but the loader will default to `Ψ_AD`. Training can opt into the contaminated target with `--target_tf observed`.

3. **STALE / must be replaced:** normalize native transfer functions per band
   before saving.
   This was implemented, but it is wrong for CNN targets because it erases
   inter-band TF amplitude ratios. The corrected pipeline must save a
   u-band/reference-band-normalized target for training and forward generation.

4. Replace fully random simple-shape chromatic scaling.
   Simple exponential/gaussian shapes will use `s_b = (lambda_b / lambda_u)^(4/3)` with small lognormal jitter, enforce nondecreasing band delays, and avoid the old 20% fully random chromatic branch.

5. Bound simple-shape BLR support to the recommended output range.
   Shape parameters will be re-sampled until all jittered band supports fit inside `[-30, 200]` days. This keeps negative-lag examples but avoids generating targets outside the initial recommended model output grid.

6. Teach the loader to choose the target.
   `loadRubinData(...; target_tf=:pure)` will load `Ψ_AD`. `target_tf=:observed` will load `Ψ_contaminated` for BLR samples when available and fall back to `Ψ_AD` otherwise.

7. Add loader mass-retention diagnostics.
   The loader will report the fraction of native target mass captured by the requested output grid before applying the single u-band-derived model-target scale. This exposes target clipping immediately when `nT_out`, `nT_neg`, or `dt_out` are too narrow.

8. Add `train_rubin.jl --target_tf pure|observed`.
   The training config will save the selected target and respect it on resume unless explicitly overridden.

9. Force `n_augment=1` with `--no_drw`.
   After CLI/config merging, `--no_drw` will overwrite `n_augment` to `1` so linear gap-fill runs do not repeat identical samples.

10. Initial training recommendation after regeneration.
    Use `--dt_out 0.5 --nT_neg 60 --nT_out 460`, giving an output range of `[-30.0, 199.5]` days. Keep negative lags initially; remove them later only if the elbow persists.

## Validation

After implementation, run a small Rubin generation of roughly 100 samples before regenerating the 10k file. Inspect that it completes, stores native `τ_tf`/`Ψ_AD`, and records the new metadata.

## Current State

- The implementation has been applied and the 100-sample Rubin launch-pipeline smoke test passed.
- The smoke output confirmed native TF storage, `tf_storage = native`, `default_target_tf = pure`, variable native `τ_tf` lengths, per-band `Ψ_AD` sums of 1, bounded simple-shape support, and monotonic jittered chromatic scales. The per-band `Ψ_AD` sums of 1 are now recognized as the critical target-normalization bug, not a success criterion.
- The loader smoke test passed with the recommended grid `dt_out=0.5`, `nT_neg=60`, `nT_out=460`; native target mass inside the output range was 1.0 across the smoke set.
- The 10k regeneration is being run manually from another shell and will overwrite `challenge/rubin_training_10k_chromatic_v1.jld2` at merge time. Generated data files, logs, and temporary `rubin_parts_*` directories are intentionally not staged.
