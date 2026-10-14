# Auxiliary Driving Head — Implementation Plan

> **Critical update, 2026-04-21:** this architecture plan is not a substitute
> for the Rubin TF target-normalization fix. The loader-side scaling is now
> fixed, but generated targets/models still need regeneration and retraining.
> Treat driving-head conclusions as provisional until
> `../RUBIN_CRITICAL_NORMALIZATION_FIX.md` is complete.

## Overview

Add a second output head to `CNN_ensemble_generalized` that reconstructs the (unobserved)
driving lightcurve from the multi-band reprocessed lightcurves. During training on
simulations, this head is supervised by the known driving signal. At inference on real data,
the head is dropped — but the shared encoder has learned to internally represent the driving,
which the TF decoder exploits.

## Architecture Changes

### Current architecture (simplified)

```
Input (nT, 12, B)
  → BatchNorm
  → Encoder Block 1 (multi-scale Split/Join → 3*maxCh channels)
  → Residual Block 1
  → ChannelAttention
  → Encoder Block 2 (Split/Join → 3*maxCh channels)
  → Residual Block 2
  → Decoder Conv (3*maxCh → maxCh)
  → Output Conv (maxCh → 6, relu)
Output (nT, 6, B)
```

### Proposed architecture

```
Input (nT, 12, B)
  → BatchNorm
  → Encoder Block 1 (multi-scale Split/Join → 3*maxCh channels)
  → Residual Block 1
  → ChannelAttention
  → Encoder Block 2 (Split/Join → 3*maxCh channels)
  → Residual Block 2                                         ← FORK POINT
  │
  ├─→ TF Decoder (existing path)
  │     → Conv (3*maxCh → maxCh, elu)
  │     → BatchNorm
  │     → Conv (maxCh → 6, relu)                             ← 6-band Ψ(τ)
  │
  └─→ Driving Decoder (NEW)
        → Conv (3*maxCh → maxCh, elu)
        → BatchNorm
        → Conv (maxCh → 1)                                   ← driving Ĉ(t), no relu (can be negative)
```

The fork happens after Residual Block 2. Both heads share the full encoder.

### Key design decisions

1. **No relu on driving output.** The driving lightcurve is mean-subtracted magnitude
   fluctuations, which can be positive or negative. Use no activation (linear output) or
   tanh if you want to bound it.

2. **Fork after Residual Block 2, not earlier.** The encoder needs to build a rich feature
   representation before branching. Forking too early means the driving head pulls features
   away from TF recovery during early training.

3. **Driving decoder is lightweight.** Only 2 Conv layers — the heavy lifting is in the
   shared encoder. This keeps the driving head from dominating parameter count.

4. **Driving loss weight α decays.** Start α=1.0 (equal weight to driving and TF losses)
   and decay to α=0.1 or lower over training. The driving head is a training scaffold, not
   the primary objective.

## Code Changes

### 1. New struct: `DualHeadCNN` (DCNN.jl)

The current architecture returns a single `Chain`. We need a custom struct to hold the
shared encoder and two decoder heads.

```julia
struct DualHeadCNN
    encoder     # Shared feature extraction (everything up to Residual Block 2)
    tf_decoder  # Transfer function output head
    drv_decoder # Driving lightcurve output head (auxiliary)
end

Flux.@layer DualHeadCNN

function (m::DualHeadCNN)(x)
    features = m.encoder(x)         # (nT, 3*maxCh, B)
    tf_out   = m.tf_decoder(features)   # (nT, 6, B)
    drv_out  = m.drv_decoder(features)  # (nT, 1, B)
    return tf_out, drv_out
end

# Inference-only mode: skip driving head
function predict_tf(m::DualHeadCNN, x)
    features = m.encoder(x)
    return m.tf_decoder(features)
end
```

### 2. Constructor: `CNN_dual_head` (DCNN.jl)

```julia
function CNN_dual_head(inputShape; maxChannels=32, dropout_rate=0.1, nOutputChannels=6)
    nT = inputShape[1]
    nInputChannels = inputShape[2]

    # Filter sizes (with caps from plan review)
    smallFilter   = max(2, min(floor(Int, nT/100), 50))
    mediumFilter  = max(3, min(floor(Int, nT/50), 75))
    mediumFilter2 = max(5, min(floor(Int, nT/10), 100))
    largeFilter   = max(7, min(floor(Int, nT/5), 150))

    act = elu

    # ── Shared Encoder (same as current, up through Residual Block 2) ──
    encoder = Chain(
        BatchNorm(nInputChannels, act),

        # Encoder Block 1: Multi-scale feature extraction
        Split(
            Chain(
                Conv((smallFilter,), nInputChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate),
                Conv((smallFilter,), maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false, groups=maxChannels÷4),
                BatchNorm(maxChannels), act
            ),
            Chain(
                Conv((mediumFilter,), nInputChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate),
                Conv((mediumFilter2,), maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act
            ),
            Chain(
                Conv((largeFilter,), nInputChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate),
                Conv((largeFilter,), maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act
            )
        ),
        Join((a, b, c) -> cat(a, b, c, dims=2), identity, identity, identity),

        # Residual Block 1
        SkipConnection(
            Chain(
                Conv((smallFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act, Dropout(dropout_rate),
                Conv((mediumFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act, Dropout(dropout_rate),
                Conv((largeFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act
            ), +
        ),
        Dropout(dropout_rate),

        # Channel Attention
        ChannelAttention(3*maxChannels),

        # Encoder Block 2
        Split(
            Chain(
                Conv((smallFilter,), 3*maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate)
            ),
            Chain(
                Conv((mediumFilter,), 3*maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate),
                Conv((mediumFilter2,), maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act
            ),
            Chain(
                Conv((largeFilter,), 3*maxChannels=>maxChannels, pad=SamePad(), init=Flux.glorot_normal, bias=false),
                BatchNorm(maxChannels), act, Dropout(dropout_rate)
            )
        ),
        Join((a, b, c) -> cat(a, b, c, dims=2), identity, identity, identity),

        # Residual Block 2
        SkipConnection(
            Chain(
                Conv((smallFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act, Dropout(dropout_rate),
                Conv((mediumFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act, Dropout(dropout_rate),
                Conv((largeFilter,), 3*maxChannels=>3*maxChannels, pad=SamePad(), bias=false, init=Flux.glorot_normal),
                BatchNorm(3*maxChannels), act
            ), +
        ),
        Dropout(dropout_rate)
    )

    # ── TF Decoder Head (existing output path) ──
    tf_decoder = Chain(
        Conv((mediumFilter,), 3*maxChannels=>maxChannels, act, pad=SamePad(), bias=false, init=Flux.glorot_normal),
        BatchNorm(maxChannels),
        Conv((1,), maxChannels=>nOutputChannels, relu, pad=SamePad(), bias=true)
    )

    # ── Driving Decoder Head (NEW auxiliary path) ──
    drv_decoder = Chain(
        Conv((mediumFilter,), 3*maxChannels=>maxChannels, act, pad=SamePad(), bias=false, init=Flux.glorot_normal),
        BatchNorm(maxChannels),
        Conv((1,), maxChannels=>1, pad=SamePad(), bias=true)  # No activation — driving is mean-subtracted, can be negative
    )

    return DualHeadCNN(encoder, tf_decoder, drv_decoder)
end
```

### 3. Loss function: `loss_dual_head` (DCNN.jl)

```julia
function loss_dual_head(m::DualHeadCNN, x, y_tf, y_drv, epoch;
                         λ_tv_init=0.05, λ_curv_init=0.005, decay=0.95,
                         support_weight=10.0f0, zero_weight=0.1f0,
                         support_thresh=1f-6,
                         α_drv_init=1.0f0, α_drv_min=0.1f0, α_drv_decay=0.95f0)

    tf_out, drv_out = m(x)

    # ── TF loss (existing weighted + smoothed) ──
    nT_out = size(y_tf, 1)
    ŷ_tf = tf_out[1:nT_out, :, :]

    residual = (ŷ_tf .- y_tf) .^ 2
    w = ifelse.(y_tf .> support_thresh, support_weight, zero_weight)
    wmse = mean(w .* residual)

    λ_tv   = λ_tv_init * decay^epoch
    λ_curv = λ_curv_init * decay^epoch

    diff_tf = ŷ_tf[2:end, :, :] .- ŷ_tf[1:end-1, :, :]
    tv = mean(abs.(diff_tf))
    d2_tf = ŷ_tf[3:end, :, :] .- 2 .* ŷ_tf[2:end-1, :, :] .+ ŷ_tf[1:end-2, :, :]
    curv = mean(d2_tf .^ 2)

    L_tf = wmse + λ_tv * tv + λ_curv * curv

    # ── Driving loss (simple MSE on mean-subtracted magnitudes) ──
    L_drv = Flux.mse(drv_out, y_drv)

    # ── Combined loss with decaying driving weight ──
    α_drv = max(α_drv_min, α_drv_init * α_drv_decay^epoch)

    return L_tf + α_drv * L_drv
end
```

### 4. Data loading: add driving to Y (load_rubin_data.jl)

The driving lightcurve needs to be loaded and returned as a separate target tensor.

```julia
# In loadRubinData(), add:
Y_drv = zeros(Float32, nT, 1, n_total)  # driving lightcurve target

# Inside the sample loop, after loading TFs:
if haskey(f, "$prefix/driving_mag")
    drv_raw = convert(Vector{Float64}, f["$prefix/driving_mag"])
    # driving_mag is stored at ~0.1-day cadence; interpolate to 1-day grid
    t_drv = range(0.0, t_max_days, length=length(drv_raw))
    itp_drv = LinearInterpolation(t_drv, drv_raw, extrapolation_bc=Interpolations.Flat())
    drv_daily = Float32.(itp_drv.(t_grid))
    # Mean-subtract (should already be, but ensure)
    drv_daily .-= mean(drv_daily)
    for k in 1:n_augment
        col = (si - 1) * n_augment + k
        Y_drv[:, 1, col] = drv_daily
    end
end

# Return signature changes:
# Old: ((trainX, trainY), (testX, testY))
# New: ((trainX, trainY, trainY_drv), (testX, testY, testY_drv))
```

### 5. Training loop changes (train_rubin.jl)

```julia
# Unpack data with driving target
trainX, trainY, trainY_drv = train
testX,  testY,  testY_drv  = test

# DataLoader now wraps 3 tensors
dataLoader = Flux.DataLoader((trainX, trainY, trainY_drv), batchsize=nBatch, shuffle=true, partial=true)

# Inside training loop:
for (xi, yi_tf, yi_drv) in dataLoader
    xi     = xi     |> gpu
    yi_tf  = yi_tf  |> gpu
    yi_drv = yi_drv |> gpu
    ltmp, grads = Flux.withgradient(model) do m
        loss_dual_head(m, xi, yi_tf, yi_drv, epoch; ...)
    end
    ...
end
```

### 6. Model save/load changes (DCNN.jl)

Need to handle the `DualHeadCNN` struct in `saveModel` and `loadModel`:

```julia
function save_dual_head(m::DualHeadCNN; fname="model_state.jld2")
    mkpath(dirname(fname))
    m = cpu(m)
    jldsave(fname;
        encoder_state   = Flux.state(m.encoder),
        tf_decoder_state = Flux.state(m.tf_decoder),
        drv_decoder_state = Flux.state(m.drv_decoder))
end

function load_dual_head(inputShape; maxChannels=32, dropout_rate=0.1,
                         nOutputChannels=6, fname="model_state.jld2")
    data = load(fname)
    m = CNN_dual_head(inputShape; maxChannels=maxChannels,
                       dropout_rate=dropout_rate, nOutputChannels=nOutputChannels)
    Flux.loadmodel!(m.encoder, data["encoder_state"])
    Flux.loadmodel!(m.tf_decoder, data["tf_decoder_state"])
    Flux.loadmodel!(m.drv_decoder, data["drv_decoder_state"])
    return m
end
```

### 7. Smoke test / inference mode

At inference (real data), use only the TF head:

```julia
# Training: both heads
tf_pred, drv_pred = model(x)

# Inference: TF only (skip driving computation)
tf_pred = predict_tf(model, x)
```

## Files to Modify

| File | Changes |
|------|---------|
| `DCNN.jl` | Add `DualHeadCNN` struct, `CNN_dual_head` constructor, `loss_dual_head`, `save_dual_head`, `load_dual_head`, `predict_tf` |
| `load_rubin_data.jl` | Load `driving_mag` from JLD2, interpolate to 1-day grid, return as 3rd tensor |
| `train_rubin.jl` | Unpack 3-tensor data, use `loss_dual_head`, save/load with dual-head functions |
| `smoke_test_rubin.jl` | Update for 3-tensor data and dual-head model |

## Experiment Plan

### Phase A: Verify driving data exists and is usable

```julia
using JLD2
jldopen("challenge/test_rubin_100.jld2") do f
    k = first(keys(f["samples"]))
    println(keys(f["samples/$k"]))
    drv = f["samples/$k/driving_mag"]
    println("driving_mag: $(length(drv)) points, range [$(minimum(drv)), $(maximum(drv))]")
end
```

### Phase B: Smoke test with dual head (100 samples, 5 epochs)

- Verify shapes, loss decreases, driving head produces plausible output
- Compare loss trajectory to single-head baseline

### Phase C: Ablation on α_drv

| Experiment | α_drv_init | α_drv_min | Expected |
|-----------|-----------|----------|----------|
| No driving head | 0 (single-head) | 0 | Baseline (plateau) |
| Weak driving | 0.1 | 0.01 | Modest improvement |
| Equal driving | 1.0 | 0.1 | Best if driving helps |
| Strong driving | 5.0 | 1.0 | Driving dominates, TF undertrained |

### Phase D: Scale to 10k dataset

- Use winning α configuration from Phase C
- Train 100 epochs with autostop
- Compare predicted TFs to ground truth

## Risks and Mitigations

1. **Driving head dominates training.** If L_drv >> L_tf, gradients will optimize for
   driving reconstruction at the expense of TF quality. **Mitigation:** Decay α, monitor
   both loss components separately.

2. **Encoder capacity split.** The shared encoder must now serve two tasks. If it lacks
   capacity, both heads suffer. **Mitigation:** Monitor per-head losses. If both plateau,
   increase maxChannels.

3. **Driving not available in some JLD2 files.** Older datasets may lack `driving_mag`.
   **Mitigation:** Check for key existence; fall back to single-head if missing.

4. **Driving decoder learns identity mapping through encoder.** If the encoder simply
   passes through the input lightcurves, the driving decoder could reconstruct driving
   from the u-band (shortest delay ≈ near-identity convolution). This wouldn't help the
   TF decoder. **Mitigation:** The encoder's multi-scale convolutions + pooling make
   identity unlikely. Monitor whether the driving reconstruction improves TF recovery.

## Future Extensions

1. **Reconstruction consistency loss.** After the dual-head works, add:
   `L_recon = Σ_i || L_i - FFT⁻¹(FFT(Ĉ) · FFT(Ψ̂_i)) ||²`
   This is self-supervised (doesn't need true driving) and enforces physical consistency.

2. **Progressive driving dropout.** During training, randomly zero out the driving loss
   for some batches (like dropout for the auxiliary head). This teaches the encoder to
   produce useful features even without driving supervision — closer to inference conditions.

3. **Freeze encoder, fine-tune TF decoder.** After training the dual-head model, freeze
   the encoder and fine-tune only the TF decoder with α_drv=0. This extracts maximum TF
   performance from the learned driving representation.
