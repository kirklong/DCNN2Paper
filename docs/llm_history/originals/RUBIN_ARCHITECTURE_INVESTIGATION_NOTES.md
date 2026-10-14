# Rubin Architecture Investigation Notes

This note tracks the architecture variants added while debugging the 10k Rubin full-range runs.

> **Critical update, 2026-04-21:** architecture conclusions from the current
> Rubin full-range runs are confounded by the TF target-normalization error that
> was present when those models were trained. The loader-side scaling is now
> fixed, but stored targets/models still need regeneration and retraining before
> architecture comparisons are reliable.

## Current question

The main open issue is the train/test gap in mean-delay correlation on the Rubin dataset, especially for broad, long-delay AD transfer functions. The working hypotheses being tested are:

- The realistic Rubin observation operator is harder than the toy setup, even when train/test are drawn from the same underlying TF distribution.
- The `unet_attn_prog_tuned_ms` decoder may be too weakly bottlenecked at full-range `nT_out=460`, because its first lag stage starts at `~nT_out/4` rather than a truly coarse grid.
- Late decoder smoothing may or may not be part of the problem, so decoder schedule and late-stage kernel choices are being tested separately.

## Architecture variants

- `unet_attn_prog_tuned_ms`
  - Baseline tuned multiscale progressive decoder.
  - Uses the original 4-stage tuned lag schedule:
    - roughly `(nT_out/4, nT_out/2, 3nT_out/4, nT_out)`
  - Keeps the original late decoder refinement and output head.

- `unet_attn_prog_tuned_ms_smallk`
  - Tests whether late decoder smoothing is too aggressive at full-range output.
  - Keeps the tuned 4-stage schedule.
  - Replaces the TF decoder's late-stage kernels with smaller fixed kernels:
    - stage kernels `(7, 5, 5, 3)`
    - final refine kernels `(7, 5, 3)`
    - output head kernel `3`

- `unet_attn_prog_tuned_ms_coarse32`
  - Tests whether the decoder needs a stronger coarse-to-fine bottleneck.
  - Restores the original late decoder refinement and output head behavior.
  - Replaces the tuned 4-stage lag schedule with a 5-length coarse schedule:
    - `(32, 64, 128, 256, nT_out)`
  - For the current full-range Rubin runs, this is:
    - `(32, 64, 128, 256, 460)`

## Metric and diagnostics changes in this commit

- Training now logs a fixed TF `W1` metric alongside the scheduled loss.
- The live Unicode training progress can render scheduled loss and fixed `W1` side by side.
- `losses.jld2` now stores the `W1` history.
- `diagnostic_plots.jl` now reads `arch` from `training_config.jld2` so new architecture variants can be loaded correctly.
- `diagnostic_plots.jl` also writes the mean-delay 1:1 scatter plots used to compare train/test behavior.

## Practical guidance

- Use `unet_attn_prog_tuned_ms` as the reference architecture.
- Use `unet_attn_prog_tuned_ms_smallk` only when testing the late-decoder-kernel hypothesis.
- Use `unet_attn_prog_tuned_ms_coarse32` only when testing the coarse-bottleneck hypothesis.
- Do not compare `smallk` and `coarse32` as if they isolate the same effect; they are intended to test different mechanisms.
