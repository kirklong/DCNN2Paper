# Rubin Sub-Day Timing Plan

> **Critical update, 2026-04-21:** defer timing-model conclusions until the
> Rubin TF target-normalization issue is fully resolved. The loader-side scaling
> is now fixed, but stored targets/models still need regeneration and retraining.
> Sub-day timing may still matter, but it is secondary to
> `RUBIN_CRITICAL_NORMALIZATION_FIX.md`.

## Why This Name

`latency` is ambiguous here. The problem we are discussing is not inference latency; it is
loss of **sub-day observation timing** and **asynchronous multi-band cadence** when Rubin
observations are rasterized onto the current daily model grid.

This note focuses on two candidate model-side responses if the current `latent_steps_per_day=24`
toy bridge confirms that sub-day simulator fidelity is a major missing difficulty.

## Trigger For This Plan

Current evidence points toward the following failure mode:

- The old toy bridge used a latent simulator that was too coarse before Rubin downsampling.
- The realistic Rubin pipeline samples observations at fractional-day times that differ across
  bands.
- The current training input collapses those observations onto a daily raster, so the network
  does not explicitly know where inside a day the observation occurred.

Important detail:

- `u` and `r` observations that land on the same calendar day are not generally simultaneous.
- Therefore, any timing-aware fix must be **per-band**, not a single global offset.

## Shared Design Requirements

Any fix should satisfy these constraints:

1. Preserve the current successful daily-grid backbone when possible.
2. Represent sub-day timing **per band**.
3. Avoid overloading the binary mask channel with a second meaning.
4. Keep memory and sequence length under control.
5. Support the case of multiple visits in the same band within one day.

## Approach 1: Daily Grid + Per-Band Timing Channels

### Motivation

This is the lowest-risk first test.

The current backbone already works well on daily-grid toy problems. If the main missing
information is simply *where inside the day a band was observed*, the cheapest fix is to
add that information explicitly while leaving the rest of the architecture alone.

This also directly addresses the multi-band asynchrony issue:

- each band gets its own timing signal
- the network can distinguish “same day” from “same time”

### Proposed Representation

Keep the current daily raster and add new channels derived from the stored raw Rubin times
(`rubin_{band}_t`), computed in the loader.

For each band/day cell:

- `lc_band`: current gap-filled daily lightcurve value
- `mask_band`: binary indicator that at least one real observation contributed to this day
- `offset_band`: fractional-day offset of the observation time within that day
- optional `count_band`: number of observations contributing to that day

Recommended encoding:

- `offset_band = NaN` or `0` when `mask_band = 0`, but only if the mask remains separate
- normalize offset to a compact range, e.g. `[-0.5, 0.5]`
- if multiple same-band visits occur within one day, use the mean visit phase for the first pass

The key rule is:

- do **not** merge offset into the mask channel

because `mask` and `offset` carry different semantics.

### Expected Code Changes

- [load_rubin_data.jl](../../../src/ad/load_rubin_data.jl)
  - derive per-band intra-day timing offsets from `rubin_{band}_t`
  - optionally derive per-band within-day visit counts
  - append these as new input channels
- [train_rubin.jl](../../../training/ad/train_rubin.jl)
  - support the larger input channel count in config/logging
- [DCNN.jl](../../../src/DCNN.jl)
  - no structural change required beyond accepting the new input channel count

### Expected Advantages

- smallest implementation change
- no dataset regeneration required if raw Rubin times are already stored
- preserves the current model backbone and training cost
- directly tests whether missing phase information is the main issue

### Expected Limitations

- compresses all intra-day information for a day into a small summary
- may lose information when multiple visits occur in one band/day
- still relies on the daily raster as the backbone input grid

### Success Criterion

This approach is successful if it materially improves:

- validation W1
- mean-delay correlation
- long-lag calibration / scatter slope

without forcing a large architecture change.

## Approach 2: Learned Intra-Day Encoder Before The Daily Backbone

### Motivation

If Approach 1 helps only partially, then the missing information is probably not just a
single phase offset. In that case, the model likely needs to see a finer intra-day structure
before collapsing to the current daily backbone.

The important architectural principle is:

- do **not** feed a raw `24x` longer sparse sequence directly into the existing network
- instead, learn a **per-day encoder** that compresses sub-day observations into daily tokens

This preserves the current daily backbone while letting the network learn the correct
anti-aliasing / aggregation.

### Proposed Representation

Build a higher-resolution per-band raster only for the front-end, e.g. `24` bins/day.

Suggested internal structure:

1. Construct an intra-day tensor for each day and band
2. Encode the `24` sub-day bins with a small learned module
3. Compress each day to one daily embedding per band
4. Pass those daily embeddings into the current backbone

This is effectively a learned downsampling front-end.

### Preferred Architectural Form

Prefer a **structured per-day encoder**, not generic early convs over the whole flattened
hourly sequence.

Recommended variants:

- per-band grouped 1D convs over the `24`-bin intra-day axis
- small MLP / attention block within each day
- learned pooling from `24` bins -> `1` daily feature vector per band

The important constraint is that the front-end should only mix information **within a day**
before the daily backbone takes over.

### Expected Code Changes

- [load_rubin_data.jl](../../../src/ad/load_rubin_data.jl)
  - optionally emit higher-resolution intra-day tensors or day-blocked tensors
- [DCNN.jl](../../../src/DCNN.jl)
  - add a new front-end module that maps sub-day inputs to the existing daily token shape
- [train_rubin.jl](../../../training/ad/train_rubin.jl)
  - add a new architecture option and corresponding config flags

### Expected Advantages

- richer representation than a single offset channel
- can naturally handle multiple same-band visits in one day
- preserves the current daily backbone after the front-end
- directly models the asynchronous multi-band intra-day pattern

### Expected Limitations

- more implementation work
- higher memory and runtime cost
- larger architecture search space
- harder to debug if it fails

### Success Criterion

This approach is justified if:

- Approach 1 improves performance but leaves a large residual gap, or
- latent-24 generation reveals a failure mode that clearly cannot be summarized by one
  offset value per band/day

## Recommendation Order

If the current latent-24 bridge finishes substantially worse than the old daily-latent bridge,
the recommended sequence is:

1. Treat sub-day timing loss as a real model/data mismatch.
2. Implement **Approach 1** first.
3. Re-run the same bridge experiment with timing channels added.
4. Only move to **Approach 2** if the daily-grid timing channels are not sufficient.

Reason:

- Approach 1 isolates the missing-information question cheaply.
- Approach 2 should be reserved for the case where the missing information is clearly more
  structured than a simple per-band phase summary.

## Open Questions To Resolve After The Current Run

When the latent-24 BLR bridge finishes, we should answer:

1. How much closer does it move to the realistic Rubin failure mode?
2. Does the degradation appear equally in train and validation?
3. Does the scatter show the same long-lag compression as the realistic runs?
4. Is the remaining problem plausibly representable with per-band daily phase channels?
5. If multiple same-band visits per day matter, is `offset + count` enough, or do we need
   the learned intra-day encoder?

## Current Working Hypothesis

If the latent-24 run validates the trend seen mid-training, then the likely situation is:

- the coarse toy latent simulator was hiding a significant aliasing / timing problem
- the realistic Rubin task is harder partly because the model does not explicitly receive
  enough sub-day timing information
- the correct first model-side response is **not** “raw hourly input everywhere”
- the correct first response is:
  - either `daily grid + explicit per-band timing channels`
  - or, if needed, a `learned per-day intra-day encoder`
