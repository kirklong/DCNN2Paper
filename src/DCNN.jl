#!/usr/bin/env julia
using Flux, ChainRulesCore, Random, Term, CUDA
using Statistics, JLD2
import UnicodePlots: lineplot, gridplot


# custom split layer
const UNET_ATTN_PROG_TUNED_MS_ARCH = "unet_attn_prog_tuned_ms"

normalize_arch(arch::AbstractString) = begin
    arch_norm = lowercase(strip(String(arch)))
    arch_norm == UNET_ATTN_PROG_TUNED_MS_ARCH ||
        error("Unsupported architecture '$arch'. Only $(UNET_ATTN_PROG_TUNED_MS_ARCH) is supported")
    arch_norm
end

const MULTISCALE_AUX_WEIGHTS = (0.1f0, 0.25f0, 0.5f0)
const MULTISCALE_AUX_MEAN_SCALE = 0.5f0

struct TFPredictionBundle
    primary
    aux::Tuple
end

primary_tf_output(x) = x
primary_tf_output(x::TFPredictionBundle) = x.primary
primary_tf_output(x::Tuple) = primary_tf_output(first(x))

aux_tf_outputs(x) = ()
aux_tf_outputs(x::TFPredictionBundle) = x.aux
aux_tf_outputs(x::Tuple) = first(x) isa TFPredictionBundle ? aux_tf_outputs(first(x)) : ()

bottleneck_features(z) = z isa Tuple ? first(z) : z

struct IdentityLayer end

(::IdentityLayer)(x) = x

struct ResizeSequence1D
    target_length::Int
end

Flux.@layer ResizeSequence1D

(m::ResizeSequence1D)(x) = Flux.upsample_linear(x; size=(m.target_length,))

# Explicit "same" padding, reproducing the LEFT-heavy split every checkpoint was trained with.
# Flux 0.16.12 changed `pad=SamePad()` to put the odd extra element of the total pad
# `dilation*(k-1)` on the RIGHT instead of the left (and deprecated SamePad for `pad=:same`).
# `Flux.loadmodel!` does not restore `pad`, so under newer Flux old checkpoints would load
# without error but every stride-2 kernel-4 conv would be shifted by one sample and the
# predictions would be silently wrong. Never use SamePad()/:same in model builders; use this.
legacy_same_pad(k::Integer; dilation::Integer=1) =
    (cld(dilation * (k - 1), 2), fld(dilation * (k - 1), 2))

function legacy_same_pad(ks::Tuple; dilation=1)
    ds = dilation isa Integer ? ntuple(_ -> dilation, length(ks)) : Tuple(dilation)
    return Tuple(Iterators.flatten(map((k, d) -> legacy_same_pad(k; dilation=d), ks, ds)))
end

"""Error unless every Conv in `model` carries the left-heavy padding of `legacy_same_pad`."""
function assert_legacy_padding(model; context="model")
    for layer in Flux.modules(model)
        layer isa Conv || continue
        k = size(layer.weight)[1:end-2]
        expected = legacy_same_pad(k; dilation=layer.dilation)
        layer.pad == expected || error("$context: Conv with kernel $k has pad=$(layer.pad), " *
            "expected left-heavy $expected (see legacy_same_pad); predictions would be shifted")
    end
    return model
end

function residual_block_1d(channels; kernel=7, act=elu, dropout_rate=0.1)
    return Chain(
        SkipConnection(
            Chain(
                Conv((kernel,), channels=>channels, pad=legacy_same_pad((kernel,)), bias=false, init=Flux.glorot_normal),
                BatchNorm(channels),
                act,
                Dropout(dropout_rate),
                Conv((kernel,), channels=>channels, pad=legacy_same_pad((kernel,)), bias=false, init=Flux.glorot_normal),
                BatchNorm(channels)
            ),
            +
        ),
        act
    )
end

function downsample_block_1d(in_channels, out_channels; kernel=7, act=elu, dropout_rate=0.1)
    return Chain(
        Conv((4,), in_channels=>out_channels, stride=2, pad=legacy_same_pad((4,)), bias=false, init=Flux.glorot_normal),
        BatchNorm(out_channels),
        act,
        Dropout(dropout_rate),
        residual_block_1d(out_channels; kernel=kernel, act=act, dropout_rate=dropout_rate)
    )
end

struct MultiHeadCrossAttention1D
    query_proj
    key_proj
    value_proj
    out_proj
    n_heads::Int
    head_dim::Int
    inner_channels::Int
    scale::Float32
end

Flux.@layer MultiHeadCrossAttention1D

function MultiHeadCrossAttention1D(query_channels::Int, context_channels::Int, model_channels::Int; n_heads::Int=4)
    inner_channels = n_heads * cld(model_channels, n_heads)
    head_dim = div(inner_channels, n_heads)
    return MultiHeadCrossAttention1D(
        Conv((1,), query_channels=>inner_channels, pad=legacy_same_pad((1,)), bias=false, init=Flux.glorot_normal),
        Conv((1,), context_channels=>inner_channels, pad=legacy_same_pad((1,)), bias=false, init=Flux.glorot_normal),
        Conv((1,), context_channels=>inner_channels, pad=legacy_same_pad((1,)), bias=false, init=Flux.glorot_normal),
        Conv((1,), inner_channels=>model_channels, pad=legacy_same_pad((1,)), bias=false, init=Flux.glorot_normal),
        n_heads,
        head_dim,
        inner_channels,
        Float32(inv(sqrt(head_dim)))
    )
end

function (m::MultiHeadCrossAttention1D)(queries, context)
    q = m.query_proj(queries)
    k = m.key_proj(context)
    v = m.value_proj(context)

    nq = size(q, 1)
    nk = size(k, 1)
    batch_size = size(q, 3)

    q_heads = reshape(q, nq, m.head_dim, m.n_heads * batch_size)
    k_heads = reshape(
        permutedims(reshape(k, nk, m.head_dim, m.n_heads, batch_size), (2, 1, 3, 4)),
        m.head_dim, nk, m.n_heads * batch_size
    )
    v_heads = reshape(v, nk, m.head_dim, m.n_heads * batch_size)

    scores = Flux.NNlib.batched_mul(q_heads, k_heads) .* m.scale
    attn = Flux.NNlib.softmax(scores; dims=2)
    attended = Flux.NNlib.batched_mul(attn, v_heads)
    attended = reshape(attended, nq, m.inner_channels, batch_size)
    return m.out_proj(attended)
end

struct UNetTimeEncoder
    stem
    down1
    down2
    down3
    bottleneck
    return_stem_skip::Bool
end

Flux.@layer UNetTimeEncoder

function (m::UNetTimeEncoder)(x)
    f1 = m.stem(x)
    f2 = m.down1(f1)
    f3 = m.down2(f2)
    f4 = m.down3(f3)
    z = m.bottleneck(f4)
    skips = m.return_stem_skip ? (f4, f3, f2, f1) : (f4, f3, f2)
    return (z, skips)
end

function repeat_queries(queries, batch_size::Int)
    size(queries, 3) == batch_size && return queries
    return repeat(queries, 1, 1, batch_size)
end

function build_unet_time_encoder(nT::Int, nInputChannels::Int;
                                 maxChannels=32, dropout_rate=0.1, act=elu,
                                 return_stem_skip::Bool=false)
    stem_kernel = min(15, max(7, 2 * floor(Int, nT / 512) + 5))
    block_kernel = min(11, max(5, 2 * floor(Int, nT / 1024) + 5))
    c1 = maxChannels
    c2 = 2 * maxChannels
    c3 = 3 * maxChannels
    c4 = 4 * maxChannels

    stem = Chain(
        BatchNorm(nInputChannels),
        Conv((stem_kernel,), nInputChannels=>c1, pad=legacy_same_pad((stem_kernel,)), bias=false, init=Flux.glorot_normal),
        BatchNorm(c1),
        act,
        residual_block_1d(c1; kernel=block_kernel, act=act, dropout_rate=dropout_rate)
    )

    down1 = downsample_block_1d(c1, c2; kernel=block_kernel, act=act, dropout_rate=dropout_rate)
    down2 = downsample_block_1d(c2, c3; kernel=block_kernel, act=act, dropout_rate=dropout_rate)
    down3 = downsample_block_1d(c3, c4; kernel=block_kernel, act=act, dropout_rate=dropout_rate)
    bottleneck = Chain(
        residual_block_1d(c4; kernel=block_kernel, act=act, dropout_rate=dropout_rate),
        residual_block_1d(c4; kernel=block_kernel, act=act, dropout_rate=dropout_rate)
    )

    skip_channels = return_stem_skip ? (c4, c3, c2, c1) : (c4, c3, c2)
    return UNetTimeEncoder(stem, down1, down2, down3, bottleneck, return_stem_skip), skip_channels
end

struct ProgressiveLagDecoderStage
    upsample
    attn
    norm
    refine
    skip_scale::Float32
end

Flux.@layer ProgressiveLagDecoderStage

function ProgressiveLagDecoderStage(skip_channels::Int, model_channels::Int;
                                    target_length::Union{Nothing,Int}=nothing,
                                    kernel=7, act=elu, dropout_rate=0.1,
                                    n_heads::Int=4,
                                    skip_scale::Real=1.0)
    upsample = isnothing(target_length) ? IdentityLayer() : ResizeSequence1D(target_length)
    return ProgressiveLagDecoderStage(
        upsample,
        MultiHeadCrossAttention1D(model_channels, skip_channels, model_channels; n_heads=n_heads),
        BatchNorm(model_channels),
        Chain(
            residual_block_1d(model_channels; kernel=kernel, act=act, dropout_rate=dropout_rate),
            Dropout(dropout_rate),
            residual_block_1d(model_channels; kernel=max(3, kernel - 2), act=act, dropout_rate=dropout_rate)
        ),
        Float32(skip_scale)
    )
end

function (m::ProgressiveLagDecoderStage)(lag_tokens, skip_features)
    lag_tokens = m.upsample(lag_tokens)
    lag_tokens = lag_tokens .+ m.skip_scale .* m.norm(m.attn(lag_tokens, skip_features))
    return m.refine(lag_tokens)
end

struct ProgressiveUNetLagDecoder
    coarse_queries
    bridge_attn
    bridge_norm
    stages
    final_refine
    out_head
end

Flux.@layer ProgressiveUNetLagDecoder

function (m::ProgressiveUNetLagDecoder)(encoded)
    z, skips = encoded
    lag_tokens = repeat_queries(m.coarse_queries, size(z, 3))
    lag_tokens = lag_tokens .+ m.bridge_norm(m.bridge_attn(lag_tokens, z))
    for (stage, skip_features) in zip(m.stages, skips)
        lag_tokens = stage(lag_tokens, skip_features)
    end
    lag_tokens = m.final_refine(lag_tokens)
    return m.out_head(lag_tokens)
end

struct ProgressiveUNetLagDecoderMultiscale
    coarse_queries
    bridge_attn
    bridge_norm
    stages
    aux_heads
    final_refine
    out_head
end

Flux.@layer ProgressiveUNetLagDecoderMultiscale

function (m::ProgressiveUNetLagDecoderMultiscale)(encoded)
    z, skips = encoded
    length(m.stages) == 4 || error("Multiscale decoder expects 4 progressive stages, got $(length(m.stages))")
    length(m.aux_heads) == 3 || error("Multiscale decoder expects 3 auxiliary heads, got $(length(m.aux_heads))")
    length(skips) == 4 || error("Multiscale decoder expects 4 skip tensors, got $(length(skips))")

    lag_tokens = repeat_queries(m.coarse_queries, size(z, 3))
    lag_tokens = lag_tokens .+ m.bridge_norm(m.bridge_attn(lag_tokens, z))

    lag_tokens = m.stages[1](lag_tokens, skips[1])
    aux1 = m.aux_heads[1](lag_tokens)
    lag_tokens = m.stages[2](lag_tokens, skips[2])
    aux2 = m.aux_heads[2](lag_tokens)
    lag_tokens = m.stages[3](lag_tokens, skips[3])
    aux3 = m.aux_heads[3](lag_tokens)
    lag_tokens = m.stages[4](lag_tokens, skips[4])
    lag_tokens = m.final_refine(lag_tokens)
    return TFPredictionBundle(m.out_head(lag_tokens), (aux1, aux2, aux3))
end

function build_tf_output_head(lag_channels::Int, nOutputChannels::Int;
                              lag_kernel::Int, dropout_rate=0.1, act=elu)
    return Chain(
        Conv((lag_kernel,), lag_channels=>lag_channels, pad=legacy_same_pad((lag_kernel,)), bias=false, init=Flux.glorot_normal),
        BatchNorm(lag_channels),
        act,
        Dropout(dropout_rate),
        Conv((1,), lag_channels=>nOutputChannels, softplus, pad=legacy_same_pad((1,)), bias=true)
    )
end

function build_tf_aux_head(lag_channels::Int, nOutputChannels::Int)
    return Chain(
        Conv((1,), lag_channels=>nOutputChannels, softplus, pad=legacy_same_pad((1,)), bias=true)
    )
end

function build_lag_refine_stack(lag_channels::Int;
                                kernels::Tuple,
                                act=elu, dropout_rate=0.1)
    return Chain((
        residual_block_1d(lag_channels; kernel=kernel, act=act, dropout_rate=dropout_rate)
        for kernel in kernels
    )...)
end

function progressive_lag_lengths(nT_out::Int)
    lengths = [
        min(nT_out, max(4, cld(nT_out, 8))),
        min(nT_out, max(8, cld(nT_out, 4))),
        min(nT_out, max(16, cld(nT_out, 2))),
        nT_out,
    ]
    for i in 2:length(lengths)
        lengths[i] = max(lengths[i], lengths[i - 1])
    end
    return Tuple(lengths)
end

function progressive_lag_lengths_tuned(nT_out::Int)
    lengths = [
        min(nT_out, max(8, cld(nT_out, 4))),
        min(nT_out, max(16, cld(nT_out, 2))),
        min(nT_out, max(24, cld(3 * nT_out, 4))),
        nT_out,
    ]
    for i in 2:length(lengths)
        lengths[i] = max(lengths[i], lengths[i - 1])
    end
    return Tuple(lengths)
end

function progressive_stage_targets(stage_lengths::Tuple, n_stages::Int)
    if length(stage_lengths) == n_stages
        return stage_lengths[1], ntuple(i -> i == 1 ? nothing : stage_lengths[i], n_stages)
    elseif length(stage_lengths) == n_stages + 1
        return stage_lengths[1], ntuple(i -> stage_lengths[i + 1], n_stages)
    end
    error("Expected $n_stages or $(n_stages + 1) stage lengths, got $(length(stage_lengths))")
end

function build_progressive_unet_lag_decoder(skip_channels::Tuple, bottleneck_channels::Int;
                                            nT_out::Int, nOutputChannels::Int,
                                            dropout_rate=0.1, act=elu,
                                            n_heads::Int=4,
                                            stage_lengths::Union{Nothing,Tuple}=nothing,
                                            skip_scales::Union{Nothing,Tuple}=nothing,
                                            stage_kernels::Union{Nothing,Tuple}=nothing,
                                            final_refine_kernels::Union{Nothing,Tuple}=nothing,
                                            head_kernel::Union{Nothing,Int}=nothing)
    length(skip_channels) == 4 || error("Progressive lag decoder expects 4 skip levels, got $(length(skip_channels))")
    lag_channels = bottleneck_channels
    lag_kernel = min(15, max(5, 2 * floor(Int, nT_out / 64) + 3))
    stage_lengths = isnothing(stage_lengths) ? progressive_lag_lengths(nT_out) : stage_lengths
    skip_scales = isnothing(skip_scales) ? ntuple(_ -> 1.0f0, length(skip_channels)) : skip_scales
    stage_kernels = isnothing(stage_kernels) ? ntuple(_ -> lag_kernel, length(skip_channels)) : stage_kernels
    final_refine_kernels = isnothing(final_refine_kernels) ? (lag_kernel, max(3, lag_kernel - 2)) : final_refine_kernels
    head_kernel = isnothing(head_kernel) ? lag_kernel : head_kernel
    length(skip_scales) == length(skip_channels) || error("Expected $(length(skip_channels)) skip scales, got $(length(skip_scales))")
    length(stage_kernels) == length(skip_channels) || error("Expected $(length(skip_channels)) stage kernels, got $(length(stage_kernels))")
    coarse_length, stage_targets = progressive_stage_targets(stage_lengths, length(skip_channels))
    stages = ntuple(i -> ProgressiveLagDecoderStage(
            skip_channels[i], lag_channels;
            target_length=stage_targets[i], kernel=stage_kernels[i],
            act=act, dropout_rate=dropout_rate, n_heads=n_heads,
            skip_scale=skip_scales[i]
        ),
        length(skip_channels)
    )

    return ProgressiveUNetLagDecoder(
        0.02f0 .* randn(Float32, coarse_length, lag_channels, 1),
        MultiHeadCrossAttention1D(lag_channels, bottleneck_channels, lag_channels; n_heads=n_heads),
        BatchNorm(lag_channels),
        stages,
        build_lag_refine_stack(lag_channels;
            kernels=final_refine_kernels, act=act, dropout_rate=dropout_rate),
        build_tf_output_head(lag_channels, nOutputChannels;
            lag_kernel=head_kernel, dropout_rate=dropout_rate, act=act)
    )
end

function build_progressive_unet_lag_decoder_multiscale(skip_channels::Tuple, bottleneck_channels::Int;
                                                       nT_out::Int, nOutputChannels::Int,
                                                       dropout_rate=0.1, act=elu,
                                                       n_heads::Int=4,
                                                       stage_lengths::Union{Nothing,Tuple}=nothing,
                                                       skip_scales::Union{Nothing,Tuple}=nothing,
                                                       stage_kernels::Union{Nothing,Tuple}=nothing,
                                                       final_refine_kernels::Union{Nothing,Tuple}=nothing,
                                                       head_kernel::Union{Nothing,Int}=nothing)
    length(skip_channels) == 4 || error("Progressive lag decoder expects 4 skip levels, got $(length(skip_channels))")
    lag_channels = bottleneck_channels
    lag_kernel = min(15, max(5, 2 * floor(Int, nT_out / 64) + 3))
    stage_lengths = isnothing(stage_lengths) ? progressive_lag_lengths_tuned(nT_out) : stage_lengths
    skip_scales = isnothing(skip_scales) ? (1.0f0, 1.0f0, 0.75f0, 0.25f0) : skip_scales
    stage_kernels = isnothing(stage_kernels) ? ntuple(_ -> lag_kernel, length(skip_channels)) : stage_kernels
    final_refine_kernels = isnothing(final_refine_kernels) ? (lag_kernel, max(3, lag_kernel - 2)) : final_refine_kernels
    head_kernel = isnothing(head_kernel) ? lag_kernel : head_kernel
    length(skip_scales) == length(skip_channels) || error("Expected $(length(skip_channels)) skip scales, got $(length(skip_scales))")
    length(stage_kernels) == length(skip_channels) || error("Expected $(length(skip_channels)) stage kernels, got $(length(stage_kernels))")

    coarse_length, stage_targets = progressive_stage_targets(stage_lengths, length(skip_channels))
    stages = ntuple(i -> ProgressiveLagDecoderStage(
            skip_channels[i], lag_channels;
            target_length=stage_targets[i], kernel=stage_kernels[i],
            act=act, dropout_rate=dropout_rate, n_heads=n_heads,
            skip_scale=skip_scales[i]
        ),
        length(skip_channels)
    )
    aux_heads = ntuple(i -> build_tf_aux_head(lag_channels, nOutputChannels), length(skip_channels) - 1)

    return ProgressiveUNetLagDecoderMultiscale(
        0.02f0 .* randn(Float32, coarse_length, lag_channels, 1),
        MultiHeadCrossAttention1D(lag_channels, bottleneck_channels, lag_channels; n_heads=n_heads),
        BatchNorm(lag_channels),
        stages,
        aux_heads,
        build_lag_refine_stack(lag_channels;
            kernels=final_refine_kernels, act=act, dropout_rate=dropout_rate),
        build_tf_output_head(lag_channels, nOutputChannels;
            lag_kernel=head_kernel, dropout_rate=dropout_rate, act=act)
    )
end

function CNN_unet_attn_prog_tuned_ms_dual_head(inputShape; maxChannels=32, dropout_rate=0.1,
                                               nOutputChannels=6, nT_out::Int=0)
    nT = inputShape[1]
    nInputChannels = inputShape[2]
    nT_dec = nT_out > 0 ? nT_out : nT
    encoder, skip_channels = build_unet_time_encoder(nT, nInputChannels;
        maxChannels=maxChannels, dropout_rate=dropout_rate,
        act=elu, return_stem_skip=true)
    tf_decoder = build_progressive_unet_lag_decoder_multiscale(skip_channels, 4 * maxChannels;
        nT_out=nT_dec, nOutputChannels=nOutputChannels,
        dropout_rate=dropout_rate, act=elu, n_heads=4,
        stage_lengths=progressive_lag_lengths_tuned(nT_dec),
        skip_scales=(1.0f0, 1.0f0, 0.75f0, 0.25f0))
    drv_kernel = min(15, max(5, 2 * floor(Int, nT / 512) + 5))
    drv_decoder = Chain(
        residual_block_1d(4 * maxChannels; kernel=drv_kernel, act=elu, dropout_rate=dropout_rate),
        ResizeSequence1D(nT),
        Conv((drv_kernel,), 4 * maxChannels=>2 * maxChannels, elu, pad=legacy_same_pad((drv_kernel,)), bias=false, init=Flux.glorot_normal),
        BatchNorm(2 * maxChannels),
        residual_block_1d(2 * maxChannels; kernel=drv_kernel, act=elu, dropout_rate=dropout_rate),
        Conv((1,), 2 * maxChannels=>1, pad=legacy_same_pad((1,)), bias=true)
    )
    return DualHeadCNN(encoder, tf_decoder, drv_decoder)
end

function build_dual_head_model(inputShape; arch::AbstractString=UNET_ATTN_PROG_TUNED_MS_ARCH,
                               maxChannels=32, dropout_rate=0.1,
                               nOutputChannels=6, nT_out::Int=0)
    normalize_arch(arch)
    return CNN_unet_attn_prog_tuned_ms_dual_head(inputShape; maxChannels=maxChannels,
        dropout_rate=dropout_rate, nOutputChannels=nOutputChannels, nT_out=nT_out)
end

# ── Dual-Head CNN ─────────────────────────────────────────────────────────────
# Shared encoder → TF decoder (primary) + driving decoder (auxiliary, training only).
# At inference use predict_tf(m, x); driving head is dropped.

struct DualHeadCNN
    encoder
    tf_decoder
    drv_decoder
end

Flux.@layer DualHeadCNN

function (m::DualHeadCNN)(x)
    z = m.encoder(x)
    return m.tf_decoder(z), m.drv_decoder(bottleneck_features(z))
end

predict_tf(m::DualHeadCNN, x) = primary_tf_output(m.tf_decoder(m.encoder(x)))

# ── Dual-head loss ─────────────────────────────────────────────────────────────

function loss_dual_head(m::DualHeadCNN, x, y_tf, y_drv;
                         λ_tv=0.01f0, λ_curv=0.001f0,
                         support_weight=10.0f0, zero_weight=0.1f0,
                         support_thresh=1f-6, α_drv=1.0f0,
                         mse_weight=1.0f0,
                         moment_mean_weight=0.0f0,
                         moment_width_weight=0.0f0,
                         moment_skew_weight=0.0f0,
                         dt_out=1.0f0, nT_neg::Int=0,
                         band_weight_mode::Symbol=:none,
                         band_weights=nothing,
                         band_weight_clamp::Float32=0.3f0,
                         w1_weight::Float32=0.0f0,
                         logtail_weight::Float32=0.0f0,
                         logtail_eps::Float32=1f-2,
                         neg_penalty_weight::Float32=0.0f0)
    tf_out, drv_out = m(x)
    L_tf = tf_prediction_loss(tf_out, y_tf;
        λ_tv=λ_tv, λ_curv=λ_curv,
        support_weight=support_weight, zero_weight=zero_weight,
        support_thresh=support_thresh,
        mse_weight=mse_weight,
        moment_mean_weight=moment_mean_weight,
        moment_width_weight=moment_width_weight,
        moment_skew_weight=moment_skew_weight,
        dt_out=dt_out, nT_neg=nT_neg,
        band_weight_mode=band_weight_mode, band_weights=band_weights, band_weight_clamp=band_weight_clamp,
        w1_weight=w1_weight, logtail_weight=logtail_weight, logtail_eps=logtail_eps,
        neg_penalty_weight=neg_penalty_weight)
    # Driving-lightcurve head — untouched by band weighting.
    # A 2-channel target means the loader supplied a validity mask (ch 2) alongside the
    # driving curve (ch 1): on a variable-span dataset the model has no input past each
    # sample's observed span, so scoring it there asks for an impossible extrapolation and
    # feeds pure gradient noise into the shared encoder while α_drv is still ~1.
    L_drv = if size(y_drv, 2) == 2
        w   = @view y_drv[:, 2:2, :]
        yd  = @view y_drv[:, 1:1, :]
        # Normalise per sample, THEN average over the batch. Pooling numerator and
        # denominator across the batch instead would make this a per-valid-*point* mean, so
        # a 10-year sample — carrying ~10× the valid points — would dominate the driving
        # gradient over a 1-year one, which is the opposite of the intent.
        num = sum(w .* (drv_out .- yd) .^ 2, dims=(1, 2))   # (1, 1, B)
        den = max.(sum(w, dims=(1, 2)), 1f-6)               # (1, 1, B)
        mean(num ./ den)
    else
        Flux.mse(drv_out, y_drv)                            # fixed-span datasets, unchanged
    end

    return L_tf + α_drv * L_drv
end

function loss_dual_head_scheduled(m::DualHeadCNN, x, y_tf, y_drv, epoch;
                                   λ_tv_init=0.1, λ_curv_init=0.01, decay=0.95,
                                   support_weight=10.0f0, zero_weight=0.1f0,
                                   support_thresh=1f-6,
                                   α_drv_init=1.0f0, α_drv_min=0.1f0, α_drv_decay=0.95f0,
                                   mse_weight=1.0f0,
                                   moment_mean_weight=0.0f0,
                                   moment_width_weight=0.0f0,
                                   moment_skew_weight=0.0f0,
                                   dt_out=1.0f0, nT_neg::Int=0,
                                   band_weight_mode::Symbol=:none,
                                   band_weights=nothing,
                                   band_weight_clamp::Float32=0.3f0,
                                   w1_weight::Float32=0.0f0,
                                   logtail_weight::Float32=0.0f0,
                                   logtail_eps::Float32=1f-2,
                                   neg_penalty_weight::Float32=0.0f0)
    λ_tv  = Float32(λ_tv_init  * decay^epoch)
    λ_curv= Float32(λ_curv_init* decay^epoch)
    α_drv = max(α_drv_min, α_drv_init * α_drv_decay^Float32(epoch))
    return loss_dual_head(m, x, y_tf, y_drv;
               λ_tv=λ_tv, λ_curv=λ_curv,
               support_weight=support_weight, zero_weight=zero_weight,
               support_thresh=support_thresh, α_drv=α_drv,
               mse_weight=mse_weight,
               moment_mean_weight=moment_mean_weight,
               moment_width_weight=moment_width_weight,
               moment_skew_weight=moment_skew_weight,
               dt_out=dt_out, nT_neg=nT_neg,
               band_weight_mode=band_weight_mode, band_weights=band_weights, band_weight_clamp=band_weight_clamp,
               w1_weight=w1_weight, logtail_weight=logtail_weight, logtail_eps=logtail_eps,
               neg_penalty_weight=neg_penalty_weight)
end

# ── Dual-head save / load ─────────────────────────────────────────────────────

function save_dual_head(m::DualHeadCNN; fname="dual_head_model.jld2")
    d = dirname(fname)
    isempty(d) || mkpath(d)
    m_cpu = cpu(m)
    jldsave(fname;
        encoder_state     = Flux.state(m_cpu.encoder),
        tf_decoder_state  = Flux.state(m_cpu.tf_decoder),
        drv_decoder_state = Flux.state(m_cpu.drv_decoder))
end

function load_dual_head(inputShape; maxChannels=32, dropout_rate=0.1,
                         nOutputChannels=6, nT_out::Int=0,
                         arch::AbstractString=UNET_ATTN_PROG_TUNED_MS_ARCH,
                         fname="dual_head_model.jld2")
    m    = build_dual_head_model(inputShape; arch=arch, maxChannels=maxChannels,
                          dropout_rate=dropout_rate, nOutputChannels=nOutputChannels,
                          nT_out=nT_out)
    data = load(fname)
    Flux.loadmodel!(m.encoder,     data["encoder_state"])
    Flux.loadmodel!(m.tf_decoder,  data["tf_decoder_state"])
    Flux.loadmodel!(m.drv_decoder, data["drv_decoder_state"])
    return assert_legacy_padding(m; context=fname)
end

# ── On-the-fly input augmentation ─────────────────────────────────────────────

"""
    augment_input(x, n_bands; noise_frac, band_dropout) -> x′

Per-batch, per-epoch augmentation of the input tensor `x` of shape `(nT, nCh, batch)`,
whose channel layout is `1:n_bands` lightcurves, `n_bands+1:2n_bands` observation masks,
and optionally `2n_bands+1:3n_bands` constant colour channels.

Training tensors are built once and then replayed identically every epoch, which lets the
model memorise individual noise realisations — the 3-year runs reach a train/val W1 gap of
~1 day by epoch 100 while validation W1 has been flat since ~45. Re-drawing the
perturbation each time a batch is seen turns a fixed dataset back into a stochastic one at
negligible cost.

- `noise_frac`: Gaussian noise added to the lightcurve channels with per-band, per-sample
  σ = `noise_frac` × that channel's own temporal standard deviation. Scaling by the
  sample's own variability keeps the perturbation physically proportionate across the
  amplitude range instead of swamping the quiet objects.
- `band_dropout`: probability of blanking a whole band (its lightcurve *and* its mask, so
  the model sees an honest "no data here"), which mimics a band missing from a real
  survey. The colour channel is left alone — that information survives a missing band.

Masks stay binary and colour channels stay untouched; only genuinely stochastic parts of
the input are perturbed. Returns `x` unchanged when both knobs are zero, and always
returns a fresh array otherwise so the caller's tensor is never mutated in place.
"""
function augment_input(x::AbstractArray{T,3}, n_bands::Int;
                       noise_frac::Real=0, band_dropout::Real=0) where {T}
    (noise_frac <= 0 && band_dropout <= 0) && return x
    nT, nCh, B = size(x)
    nb = min(n_bands, nCh)
    nb < 1 && return x
    # One copy so the caller's batch is never mutated; everything after works on views of
    # the lightcurve/mask channels, which keeps the scratch buffers to nb/nCh of a full
    # tensor (at nT=3653, nBatch=256 a full-size noise buffer would be ~270 MB per batch).
    out = copy(x)
    lc  = view(out, :, 1:nb, :)

    # Present-region indicator, when the layout carries masks (6 LC + 6 mask [+ 6 color]).
    #
    # NOT simply `mask > 0`: the observation mask marks visit *epochs*, so it is 0 across
    # every seasonal gap even in the middle of a fully observed baseline, where the
    # gap-filled lightcurve is legitimately nonzero. Absence is the stricter condition
    # "gap-filled value is zero AND no observation" — which on a variable-span dataset is
    # exactly the region past `sample_obs_span_days` that the loader zeroed, and on a
    # fixed-span dataset is only a band with no observations at all.
    present = if nCh >= 2nb
        (view(out, :, 1:nb, :) .!= zero(T)) .| (view(out, :, nb+1:2nb, :) .> zero(T))
    else
        nothing
    end

    if noise_frac > 0
        # Reduced by hand rather than via `std(lc, dims=1)`: Statistics' reduction has no
        # GPU method for a *view* of a CuArray, so it falls back to the scalar-indexing
        # generic path and throws. `sum(f, ::SubArray{<:CuArray}, dims)` does dispatch to
        # the GPU mapreduce, so E[x²]−E[x]² keeps this on-device without materialising the
        # slice. `max(·, 0)` guards the round-off that can push the difference negative.
        #
        # The count is the present-region size per (band, sample) rather than a flat 1/nT:
        # on a variable-span dataset a short sample's zero tail would otherwise deflate its
        # σ in proportion to its baseline, making augmentation strength a function of
        # sequence length — a confound aimed squarely at the variable-length experiment.
        # On a fixed-span dataset `present` is all-ones wherever the lightcurve is filled,
        # so this reduces to the original 1/nT.
        cnt  = isnothing(present) ? fill!(similar(lc, 1, nb, 1), T(nT)) : sum(present, dims=1)
        invN = one(T) ./ max.(cnt, one(T))                          # (1, nb, B)
        μ    = sum(lc, dims=1) .* invN                              # (1, nb, B)
        σ    = sqrt.(max.(sum(abs2, lc, dims=1) .* invN .- μ .^ 2, zero(T)))
        lc .+= (T(noise_frac) .* σ) .* randn!(similar(lc))
        # Re-impose absence: noise was just added to every grid point, including the ones
        # past the observed span. Without this the model is taught that mask=0 still carries
        # signal — and a loader-level check cannot catch it, because it runs before
        # augmentation.
        isnothing(present) || (lc .*= present)
    end

    if band_dropout > 0
        keep = T.(rand!(similar(x, 1, nb, B)) .>= T(band_dropout))  # (1, nb, B)
        lc .*= keep
        nCh >= 2nb && (view(out, :, nb+1:2nb, :) .*= keep)
    end

    return out
end

# ── Autostop plateau detection ────────────────────────────────────────────────

"""
    AutostopState(; patience, extend, max_rounds, min_delta_rel, min_delta_abs, window)

Bookkeeping for the LR-reduction / early-stop schedule, shared by `trainModel!` and
`trainModel_dual!`. The monitored quantity is the trailing `window`-epoch mean of the
validation metric (W1 or loss); an epoch counts as an improvement only if that mean beats
the best value seen so far by more than `min_delta_abs + min_delta_rel * |best|`. Anything
else — flat, marginal, *or* worse — spends patience, so a curve that merely stops
descending is caught (the older rule fired only once the metric got measurably *worse*,
which a flat curve never does).

`min_delta_rel` is the knob that decides how much diminishing return is worth paying for:
replaying two real 100-epoch members, 0.001 never stops early, 0.01 stops ~15-30 epochs
sooner for ≤0.7% worse W1, and 0.03 stops around epoch 50 for ~1-4% worse W1.

The budget starts at `patience` epochs. Each time it runs out the caller halves the LR and
the budget is reset to `extend` epochs; after `max_rounds` reductions the next exhausted
budget stops training and reverts to the best checkpoint.
"""
mutable struct AutostopState
    patience::Int
    extend::Int
    max_rounds::Int
    min_delta_rel::Float64
    min_delta_abs::Float64
    window::Int
    recent::Vector{Float64}
    rounds::Int
    since_improve::Int
    best::Float64
end

function AutostopState(; patience::Int=15, extend::Int=10, max_rounds::Int=2,
                         min_delta_rel::Real=1e-2, min_delta_abs::Real=1e-8,
                         window::Int=3)
    AutostopState(max(1, patience), max(1, extend), max_rounds,
                  Float64(min_delta_rel), Float64(min_delta_abs), max(1, window),
                  Float64[], 0, 0, Inf)
end

"""
    autostop_step!(st, cur) -> :continue | :reduce | :stop

Feed one epoch's monitored metric to the schedule and get back the action to take.
Non-finite values spend patience like any other non-improving epoch.
"""
function autostop_step!(st::AutostopState, cur::Real)
    if isfinite(cur)
        # Compare the trailing `window`-epoch mean rather than a single epoch: validation
        # W1 wobbles by ~1.5% epoch to epoch, and a lone lucky dip should not buy the run
        # another full patience budget.
        push!(st.recent, Float64(cur))
        length(st.recent) > st.window && popfirst!(st.recent)
        smoothed = mean(st.recent)
        ref = isfinite(st.best) ? st.best : smoothed
        if smoothed < st.best - (st.min_delta_abs + st.min_delta_rel * abs(ref))
            st.best = smoothed
            st.since_improve = 0
            return :continue
        end
        st.best = min(st.best, smoothed)  # track the best value without refreshing patience
    end
    st.since_improve += 1
    if st.since_improve >= st.patience
        if st.rounds < st.max_rounds
            st.rounds += 1
            st.since_improve = 0
            st.patience = st.extend
            return :reduce
        else
            return :stop
        end
    end
    return :continue
end

# ── Dual-head training ────────────────────────────────────────────────────────

"""
    trainModel_dual!(model, trainingData, testData; kwargs...) -> (model, losses)

Train a DualHeadCNN on 3-tensor data `(X, Y_tf, Y_drv)`.
Mirrors trainModel! autostop/LR-reduction logic; uses save_dual_head for checkpointing.
"""
function trainModel_dual!(model::DualHeadCNN, trainingData, testData;
    epochs=10, batchsize=1, learningRate=1e-3, autostop=true, autostopMemory=10,
    autostopExtend::Int=10, autostopRounds::Int=2, autostop_min_delta::Float64=1e-2,
    weight_decay::Float64=0.0, aug_noise_frac::Float64=0.0, aug_band_dropout::Float64=0.0,
    aug_n_bands::Int=6,
    lossRecord=true, progress=true, shuffle=true, partial=true,
    maxChannels=32, dropout_rate=0.1, nOutputChannels=6, nT_out::Int=0,
    λ_tv_init=0.1, λ_curv_init=0.01, decay=0.95,
    support_weight=10.0f0, zero_weight=0.1f0, support_thresh=1f-6,
    α_drv_init=1.0f0, α_drv_min=0.1f0, α_drv_decay=0.95f0,
    mse_weight=1.0f0, moment_mean_weight=0.0f0,
    moment_width_weight=0.0f0, moment_skew_weight=0.0f0,
    dt_out=1.0f0, nT_neg::Int=0,
    arch::AbstractString=UNET_ATTN_PROG_TUNED_MS_ARCH,
    title="", saveDir="", usegpu=true,
    input_nT::Int=0, input_nCh::Int=0,
    autostop_metric::AbstractString="w1",
    w1_metrics_ref=nothing,
    band_weight_mode::Symbol=:none, band_weights=nothing, band_weight_clamp::Float32=0.3f0,
    w1_weight::Float32=0.0f0, logtail_weight::Float32=0.0f0, logtail_eps::Float32=1f-2,
    neg_penalty_weight::Float32=0.0f0)

    lossFunc = (m, x, y_tf, y_drv, ep) -> loss_dual_head_scheduled(m, x, y_tf, y_drv, ep;
        λ_tv_init=λ_tv_init, λ_curv_init=λ_curv_init, decay=decay,
        support_weight=support_weight, zero_weight=zero_weight,
        support_thresh=support_thresh,
        α_drv_init=α_drv_init, α_drv_min=α_drv_min, α_drv_decay=α_drv_decay,
        mse_weight=mse_weight,
        moment_mean_weight=moment_mean_weight,
        moment_width_weight=moment_width_weight,
        moment_skew_weight=moment_skew_weight,
        dt_out=dt_out, nT_neg=nT_neg,
        band_weight_mode=band_weight_mode, band_weights=band_weights, band_weight_clamp=band_weight_clamp,
        w1_weight=w1_weight, logtail_weight=logtail_weight, logtail_eps=logtail_eps,
        neg_penalty_weight=neg_penalty_weight)

    lastInd = epochs + 1
    tStart = time(); strLen = 0
    dataLoader     = Flux.DataLoader(trainingData, batchsize=batchsize, shuffle=shuffle, partial=partial)
    testDataLoader = isnothing(testData) ? nothing : Flux.DataLoader(testData, batchsize=batchsize, shuffle=false, partial=partial)

    if usegpu
        model = model |> gpu
    end
    # AdamW's decoupled weight decay (λ scaled with η, as in PyTorch) is the cheapest
    # handle on the train/val gap; λ=0 reproduces plain Adam exactly.
    opt_rule  = weight_decay > 0 ? Flux.AdamW(learningRate, (0.9, 0.999), weight_decay) :
                                   Flux.Adam(learningRate)
    opt_state = Flux.setup(opt_rule, model)
    track_w1 = !isnothing(w1_metrics_ref)
    w1_metrics = track_w1 ? fill(NaN, 2, epochs + 1) : nothing
    # Autostop / checkpoint selection metric. "w1" gates on validation W1 (a fixed,
    # physically-meaningful metric) rather than the non-stationary scheduled loss;
    # requires W1 tracking, otherwise silently falls back to the loss.
    use_w1_autostop = track_w1 && lowercase(autostop_metric) == "w1"
    autostop_label  = use_w1_autostop ? "W1" : "loss"

    if lossRecord
        losses = zeros(2, epochs + 1)
        losses[1, 1] = sum(lossFunc(model, (usegpu ? xi|>gpu : xi), (usegpu ? yt|>gpu : yt), (usegpu ? yd|>gpu : yd), 0) for (xi,yt,yd) in dataLoader)
        losses[2, 1] = sum(lossFunc(model, (usegpu ? xi|>gpu : xi), (usegpu ? yt|>gpu : yt), (usegpu ? yd|>gpu : yd), 0) for (xi,yt,yd) in testDataLoader)
        title = title * "\n" * "model initial loss (train, validation): ($(losses[1,1]), $(losses[2,1]))"
    end
    if track_w1
        testmode!(model)
        w1_metrics[1, 1] = evaluate_tf_w1_dual(model, dataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
        w1_metrics[2, 1] = evaluate_tf_w1_dual(model, testDataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
        trainmode!(model)
    end

    # Autostop schedule: `autostopMemory` epochs without a real improvement in the
    # monitored validation metric → halve the LR and grant `autostopExtend` more epochs;
    # after `autostopRounds` such reductions a still-flat curve ends training.
    autostopState = AutostopState(patience=autostopMemory, extend=autostopExtend,
                                  max_rounds=autostopRounds,
                                  min_delta_rel=autostop_min_delta)
    lastCheckPointInd = 1

    for epoch in 1:epochs
        l = 0.0
        for (xi, yt, yd) in dataLoader
            xi = usegpu ? xi|>gpu : xi
            yt = usegpu ? yt|>gpu : yt
            yd = usegpu ? yd|>gpu : yd
            # Fresh perturbation every time a batch is seen — training batches only, so
            # the validation metric keeps measuring the same fixed task each epoch.
            xi = augment_input(xi, aug_n_bands; noise_frac=aug_noise_frac,
                               band_dropout=aug_band_dropout)
            ltmp, ∇ = Flux.withgradient(model) do m
                lossFunc(m, xi, yt, yd, epoch)
            end
            l += ltmp
            if !isfinite(l)
                @warn "loss is $l for epoch $epoch" epoch
                continue
            else
                Flux.update!(opt_state, model, ∇[1])
            end
        end
        if lossRecord
            losses[1, epoch+1] = l
            testmode!(model)
            losses[2, epoch+1] = sum(lossFunc(model, (usegpu ? xi|>gpu : xi), (usegpu ? yt|>gpu : yt), (usegpu ? yd|>gpu : yd), epoch) for (xi,yt,yd) in testDataLoader)
            if track_w1
                w1_metrics[1, epoch+1] = evaluate_tf_w1_dual(model, dataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
                w1_metrics[2, epoch+1] = evaluate_tf_w1_dual(model, testDataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
            end
            trainmode!(model)
        elseif track_w1
            testmode!(model)
            w1_metrics[1, epoch+1] = evaluate_tf_w1_dual(model, dataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
            w1_metrics[2, epoch+1] = evaluate_tf_w1_dual(model, testDataLoader; usegpu=usegpu, dt_out=Float32(dt_out))
            trainmode!(model)
        end
        if progress
            lOld = nothing
            if lossRecord
                l    = (losses[1, epoch+1], losses[2, epoch+1])
                lOld = (losses[1, epoch],   losses[2, epoch])
            end
            strLen = progress!(epoch, epochs, tStart, strLen, l,
                lOld=lOld, makePlot=true, losses=losses,
                fixed_metrics=w1_metrics, fixed_metric_label="W1 [days]",
                title=title)
        end
        if autostop && (lossRecord || use_w1_autostop)
            # Series that drives autostop: validation W1 when requested & tracked, else
            # the validation loss.
            mon    = use_w1_autostop ? w1_metrics : losses
            action = autostop_step!(autostopState, mon[2, epoch+1])
            if action == :reduce
                learningRate /= 2
                Flux.adjust!(opt_state, learningRate)
                spent = autostopState.rounds == 1 ? autostopMemory : autostopExtend
                msg = "autostop: validation $(autostop_label) flat for $(spent) epochs, reducing LR to $(learningRate) (round $(autostopState.rounds)/$(autostopRounds)), allowing $(autostopExtend) more epochs"
                println("\n" * msg)
                title = title * "\n" * msg
            elseif action == :stop
                msg = "autostop: validation $(autostop_label) still flat after $(autostopRounds) LR reductions, stopping and reverting to epoch $(lastCheckPointInd-1)"
                println("\n" * msg)
                title = title * "\n" * msg
                lastInd = lastCheckPointInd
                _nT  = input_nT  > 0 ? input_nT  : size(first(Flux.DataLoader(trainingData, batchsize=1))[1], 1)
                _nCh = input_nCh > 0 ? input_nCh : size(first(Flux.DataLoader(trainingData, batchsize=1))[1], 2)
                model = load_dual_head((_nT, _nCh, batchsize); maxChannels=maxChannels,
                    dropout_rate=dropout_rate, nOutputChannels=nOutputChannels,
                    nT_out=nT_out, arch=arch, fname=saveDir * "model_autostop_checkpoint.jld2")
                if usegpu; model = model |> gpu; end
                losses = losses[:, 1:lastInd]
                if track_w1
                    w1_metrics = w1_metrics[:, 1:lastInd]
                end
                break
            end
        end
        if lossRecord || use_w1_autostop
            # Checkpoint the best epoch by the same metric autostop reverts to.
            sel       = use_w1_autostop ? w1_metrics : losses
            cur       = sel[2, epoch+1]
            prev      = @view sel[2, 1:epoch]
            best_prev = any(isfinite, prev) ? minimum(x for x in prev if isfinite(x)) : Inf
            if isfinite(cur) && cur < best_prev
                save_dual_head(model; fname=saveDir * "model_autostop_checkpoint.jld2")
                lastCheckPointInd = deepcopy(epoch+1)
            elseif !isfile(saveDir * "model_autostop_checkpoint.jld2")
                save_dual_head(model; fname=saveDir * "model_autostop_checkpoint.jld2")
                lastCheckPointInd = deepcopy(epoch+1)
            end
        end
        GC.gc(true)
        if CUDA.functional()
            CUDA.reclaim()
        end
    end
    testmode!(model)
    if track_w1
        w1_metrics_ref[] = w1_metrics
    end
    if lossRecord
        return model, losses
    else
        return model
    end
end

function tf_lag_grid_like(y; dt_out::Float32=1.0f0, nT_neg::Int=0)
    return ChainRulesCore.ignore_derivatives() do
        nT = size(y, 1)
        T = eltype(y)
        τ_cpu = reshape(T.(collect(range(-nT_neg * dt_out, step=dt_out, length=nT))), nT, 1, 1)
        y isa CUDA.CuArray ? CUDA.cu(τ_cpu) : τ_cpu
    end
end

function tf_shape_moments(ψ, τ; eps=1f-6)
    T = eltype(ψ)
    epsT = T(eps)
    ψ_pos = max.(ψ, zero(T))
    norm = sum(ψ_pos, dims=1) .+ epsT
    pdf = ψ_pos ./ norm

    μ = sum(τ .* pdf, dims=1)
    centered = τ .- μ
    var = sum((centered .^ 2) .* pdf, dims=1)
    σ = sqrt.(var .+ epsT)
    skew = sum(((centered ./ σ) .^ 3) .* pdf, dims=1)

    return μ, σ, skew
end

function tf_moment_loss(ŷ, y; dt_out::Float32=1.0f0, nT_neg::Int=0,
                        λ_mean=0f0, λ_width=0f0, λ_skew=0f0, eps=1f-6)
    if λ_mean <= 0 && λ_width <= 0 && λ_skew <= 0
        return zero(eltype(ŷ))
    end

    τ = tf_lag_grid_like(y; dt_out=dt_out, nT_neg=nT_neg)
    μ_pred, σ_pred, skew_pred = tf_shape_moments(ŷ, τ; eps=eps)
    μ_true, σ_true, skew_true = tf_shape_moments(y, τ; eps=eps)

    T = eltype(ŷ)
    L = zero(T)
    if λ_mean > 0
        L += T(λ_mean) * mean((μ_pred .- μ_true) .^ 2)
    end
    if λ_width > 0
        L += T(λ_width) * mean((σ_pred .- σ_true) .^ 2)
    end
    if λ_skew > 0
        L += T(λ_skew) * mean((skew_pred .- skew_true) .^ 2)
    end
    return L
end

function truncate_tf_prediction(ŷ_full, y)
    nT_y = size(y, 1)
    return size(ŷ_full, 1) == nT_y ? ŷ_full : ŷ_full[1:nT_y, :, :]
end

function resize_tf_target(y, target_length::Int)
    size(y, 1) == target_length && return y
    return Flux.upsample_linear(y; size=(target_length,))
end

scaled_dt_out(dt_out::Real, full_length::Int, target_length::Int) = Float32(dt_out * (full_length / target_length))
scaled_nT_neg(nT_neg::Int, full_length::Int, target_length::Int) = round(Int, nT_neg * target_length / full_length)

function tf_w1_sum(ŷ_full, y; dt_out::Float32=1.0f0, eps=1f-6)
    ŷ = truncate_tf_prediction(primary_tf_output(ŷ_full), y)
    T = promote_type(eltype(ŷ), eltype(y), Float32)
    epsT = T(eps)
    ŷ_pos = max.(T.(ŷ), zero(T))
    y_pos = max.(T.(y), zero(T))
    pred_mass = sum(ŷ_pos, dims=1) .+ epsT
    true_mass = sum(y_pos, dims=1) .+ epsT
    pred_cdf = cumsum(ŷ_pos ./ pred_mass; dims=1)
    true_cdf = cumsum(y_pos ./ true_mass; dims=1)
    return T(dt_out) * sum(abs.(pred_cdf .- true_cdf))
end

# Per-TF mean W1 in days — batch-size independent, suitable as a loss term.
# tf_w1_sum is already Zygote-differentiable (cumsum, max, ./ all have rules).
tf_w1_mean(ŷ, y; dt_out::Float32=1.0f0) =
    tf_w1_sum(ŷ, y; dt_out=dt_out) / (size(y, 2) * size(y, 3))

# Relative-error (log-domain) term: sensitive to the faint TF tail that plain MSE
# ignores. ε sets the floor below which differences stop mattering.
function tf_logtail_loss(ŷ, y; eps::Float32=1f-2)
    ŷp = max.(ŷ, 0f0)          # softplus head is ≥0 already; defensive
    return Flux.mse(log1p.(ŷp ./ eps), log1p.(y ./ eps))
end

# Penalize predicted mass at τ<0 for (sample, band) pairs whose true TF has none.
# The gate derives from y only (never ŷ) — same invariant as per_sample_band_weights.
function tf_neg_leak_loss(ŷ, y; nT_neg::Int, thresh::Float32=1f-3)
    nT_neg <= 0 && return 0f0
    ŷp = max.(ŷ, 0f0);  yp = max.(y, 0f0)
    eps = 1f-6
    pred_negfrac = sum(ŷp[1:nT_neg, :, :], dims=1) ./ (sum(ŷp, dims=1) .+ eps)
    true_negfrac = sum(yp[1:nT_neg, :, :], dims=1) ./ (sum(yp, dims=1) .+ eps)
    gate = true_negfrac .< thresh          # Bool array from data — Zygote-safe
    return sum(pred_negfrac .* gate) / max(1, sum(gate))
end

function evaluate_tf_w1_dual(model, dataLoader; usegpu::Bool=true, dt_out::Float32=1.0f0)
    total_sum = 0.0
    total_pairs = 0
    for (xi, yi, _) in dataLoader
        xi = usegpu ? xi |> gpu : xi
        yi = usegpu ? yi |> gpu : yi
        total_sum += Float64(tf_w1_sum(model(xi), yi; dt_out=dt_out))
        total_pairs += size(yi, 2) * size(yi, 3)
    end
    return total_pairs == 0 ? NaN : total_sum / total_pairs
end

# ── Per-band loss reweighting ─────────────────────────────────────────────────
# The loader scales targets so the u band sums to y_scale and the other bands
# keep their physical amplitude ratios (redder bands are larger). Because MSE
# scales with amplitude², red bands dominate the raw gradient. These optional
# weights rebalance that WITHOUT touching the targets themselves.
#
# INVARIANT: weights must be a function of the true target `y` only, never of
# the prediction ŷ — otherwise they'd erase the amplitude-learning signal the
# per-band target normalization was fixed to preserve. `y` is data (not an AD
# parameter) so this is safe under Zygote; no in-place mutation is used.
function per_sample_band_weights(y; clamp_frac::Float32=0.3f0, eps::Float32=1f-6)
    S = sum(y, dims=1)                                   # (1, nBands, batch)
    S_u = S[:, 1:1, :]                                    # (1, 1, batch) — u band (band 1) reference
    denom = max.(S, clamp_frac .* S_u, eps)               # caps weight at (1/clamp_frac)², guards zero-mass samples
    return (S_u ./ denom) .^ 2
end

# :mean-mode band_weights is built once on the CPU in train_rubin.jl, but `y`
# may be GPU-resident during training — broadcasting a CuArray against a plain
# Array errors (mixed-device kernel arguments aren't isbits). :per_sample
# weights need no such handling since per_sample_band_weights derives them
# directly from `y` and therefore already shares its device.
match_array_device(bw, y) = (bw isa CuArray) == (y isa CuArray) ? bw : (y isa CuArray ? CuArray(bw) : Array(bw))

function tf_single_scale_loss(ŷ_full, y;
                              λ_tv=0.01f0, λ_curv=0.001f0,
                              support_weight=10.0f0, zero_weight=0.1f0,
                              support_thresh=1f-6,
                              mse_weight=1.0f0,
                              moment_mean_weight=0.0f0,
                              moment_width_weight=0.0f0,
                              moment_skew_weight=0.0f0,
                              dt_out=1.0f0, nT_neg::Int=0,
                              band_weight_mode::Symbol=:none,
                              band_weights=nothing,
                              band_weight_clamp::Float32=0.3f0)
    ŷ = truncate_tf_prediction(ŷ_full, y)
    # bw is `nothing` for the default :none mode so the arithmetic below is
    # identical (bit-for-bit) to the pre-band-weighting code path.
    bw = if band_weight_mode == :mean
        isnothing(band_weights) && error("band_weight_mode=:mean requires band_weights to be provided")
        match_array_device(band_weights, y)
    elseif band_weight_mode == :per_sample
        per_sample_band_weights(y; clamp_frac=band_weight_clamp)
    elseif band_weight_mode == :none
        nothing
    else
        error("Unknown band_weight_mode=$(band_weight_mode); expected :none, :mean, or :per_sample")
    end
    residual = (ŷ .- y) .^ 2
    mse = isnothing(bw) ? Flux.mse(ŷ, y) : mean(bw .* residual)
    w = ifelse.(y .> support_thresh, support_weight, zero_weight)
    isnothing(bw) || (w = w .* bw)
    wmse = mean(w .* residual)
    diff = ŷ[2:end, :, :] .- ŷ[1:end-1, :, :]
    tv = isnothing(bw) ? mean(abs.(diff)) : mean(bw .* abs.(diff))
    d2 = ŷ[3:end, :, :] .- 2 .* ŷ[2:end-1, :, :] .+ ŷ[1:end-2, :, :]
    curv = isnothing(bw) ? mean(d2 .^ 2) : mean(bw .* (d2 .^ 2))
    moment_loss = tf_moment_loss(ŷ, y;
        dt_out=Float32(dt_out), nT_neg=nT_neg,
        λ_mean=moment_mean_weight,
        λ_width=moment_width_weight,
        λ_skew=moment_skew_weight)
    return mse_weight * mse + wmse + moment_loss + λ_tv * tv + λ_curv * curv
end

function tf_prediction_loss(ŷ_pred, y;
                            λ_tv=0.01f0, λ_curv=0.001f0,
                            support_weight=10.0f0, zero_weight=0.1f0,
                            support_thresh=1f-6,
                            mse_weight=1.0f0,
                            moment_mean_weight=0.0f0,
                            moment_width_weight=0.0f0,
                            moment_skew_weight=0.0f0,
                            dt_out=1.0f0, nT_neg::Int=0,
                            aux_weights=MULTISCALE_AUX_WEIGHTS,
                            aux_mean_scale=MULTISCALE_AUX_MEAN_SCALE,
                            band_weight_mode::Symbol=:none,
                            band_weights=nothing,
                            band_weight_clamp::Float32=0.3f0,
                            w1_weight::Float32=0.0f0,
                            logtail_weight::Float32=0.0f0,
                            logtail_eps::Float32=1f-2,
                            neg_penalty_weight::Float32=0.0f0)
    L = tf_single_scale_loss(primary_tf_output(ŷ_pred), y;
        λ_tv=λ_tv, λ_curv=λ_curv,
        support_weight=support_weight, zero_weight=zero_weight,
        support_thresh=support_thresh,
        mse_weight=mse_weight,
        moment_mean_weight=moment_mean_weight,
        moment_width_weight=moment_width_weight,
        moment_skew_weight=moment_skew_weight,
        dt_out=dt_out, nT_neg=nT_neg,
        band_weight_mode=band_weight_mode, band_weights=band_weights, band_weight_clamp=band_weight_clamp)

    aux_outputs = aux_tf_outputs(ŷ_pred)
    if !isempty(aux_outputs)
        length(aux_outputs) <= length(aux_weights) || error("Expected at most $(length(aux_weights)) auxiliary TF heads, got $(length(aux_outputs))")
        full_length = size(y, 1)
        for (aux_pred, aux_weight) in zip(aux_outputs, aux_weights)
            aux_length = size(aux_pred, 1)
            # y_aux is a resize of y that preserves inter-band amplitude ratios,
            # so per_sample weights computed from it at each scale stay consistent.
            y_aux = resize_tf_target(y, aux_length)
            L += Float32(aux_weight) * tf_single_scale_loss(aux_pred, y_aux;
                λ_tv=0.0f0, λ_curv=0.0f0,
                support_weight=support_weight, zero_weight=zero_weight,
                support_thresh=support_thresh,
                mse_weight=mse_weight,
                moment_mean_weight=moment_mean_weight * Float32(aux_mean_scale),
                moment_width_weight=0.0f0,
                moment_skew_weight=0.0f0,
                band_weight_mode=band_weight_mode, band_weights=band_weights, band_weight_clamp=band_weight_clamp,
                dt_out=scaled_dt_out(dt_out, full_length, aux_length),
                nT_neg=scaled_nT_neg(nT_neg, full_length, aux_length))
        end
    end

    # Small correctives on the PRIMARY output only — never inside tf_single_scale_loss
    # (which is also called per aux head; applying these there would count them
    # multiple times at inconsistent resolutions). Constants, not epoch-decayed.
    if w1_weight > 0
        L += w1_weight * tf_w1_mean(primary_tf_output(ŷ_pred), y; dt_out=Float32(dt_out))
    end
    if logtail_weight > 0
        ŷ_primary = truncate_tf_prediction(primary_tf_output(ŷ_pred), y)
        L += logtail_weight * tf_logtail_loss(ŷ_primary, y; eps=logtail_eps)
    end
    if neg_penalty_weight > 0 && nT_neg > 0
        ŷ_primary = truncate_tf_prediction(primary_tf_output(ŷ_pred), y)
        L += neg_penalty_weight * tf_neg_leak_loss(ŷ_primary, y; nT_neg=nT_neg)
    end

    return L
end

function ensemblePredict(mList, test, nBatch=1, nT=201, nLC=1, nC=1; nPool=2, maxChannels=4, partial=false, dev=nothing,nDim=1, returnAll=false)
    testDL = Flux.DataLoader(test, batchsize=nBatch, shuffle=false, partial=partial) 
    predictions = nDim == 1 ? zeros(Float32, nT, nLC, length(testDL)*nBatch) : zeros(Float32, nT, nLC, nC, length(testDL)*nBatch)
    if returnAll
        predictions = nDim == 1 ? zeros(Float32, nT, nLC, length(testDL)*nBatch, length(mList)) : zeros(Float32, nT, nLC, nC, length(testDL)*nBatch, length(mList))
    end
    σs = nDim == 1 ? zeros(Float32, nT, nLC, length(testDL)*nBatch) : zeros(Float32, nT, nLC, nC, length(testDL)*nBatch)
    lowers = nDim == 1 ? zeros(Float32, nT, nLC, length(testDL)*nBatch) : zeros(Float32, nT, nLC, nC, length(testDL)*nBatch)
    uppers = nDim == 1 ? zeros(Float32, nT, nLC, length(testDL)*nBatch) : zeros(Float32, nT, nLC, nC, length(testDL)*nBatch)
    if !isnothing(dev)
        testDL = testDL |> dev
        # predictions = predictions |> dev
        # σs = σs |> dev
    end
    for (j,(x, y)) in enumerate(testDL)
        predTmp = nDim == 1 ? zeros(Float32, nT, nLC, nBatch, length(mList)) : zeros(Float32, nT, nLC, nC, nBatch, length(mList))
        for (i, m) in enumerate(mList)
            m isa AbstractString && error("ensemblePredict expects loaded model objects; string checkpoint loading was retired")
            if !isnothing(dev)
                m = m |> dev
            end
            pred = primary_tf_output(m(x)) |> cpu
            if nDim == 1 
                predTmp[:,:,:,i] .= pred
            else
                predTmp[:,:,:,:,i] .= pred
            end
        end
        if nDim == 1 && !returnAll
            predictions[:, :, (j-1)*nBatch+1:j*nBatch] .= mean(predTmp, dims=4) # average prediction across ensemble
            σs[:, :, (j-1)*nBatch+1:j*nBatch] .= std(predTmp, dims=4) # standard deviation across ensemble
            for ti = 1:nT
                for bi = 1:nBatch
                    for ni = 1:nLC
                        μi = predictions[ti,ni,(j-1)*nBatch+bi]
                        lowMask = (predTmp[ti, ni, bi, :] .< μi)
                        highMask = .!lowMask
                        if sum(lowMask) > 1
                            lowers[ti, ni, (j-1)*nBatch+bi] = std(predTmp[ti, ni, bi, lowMask]) # lower bound across ensemble
                        elseif sum(lowMask) == 1
                            lowers[ti, ni, (j-1)*nBatch+bi] = μi-predTmp[ti,ni,bi,lowMask][1]
                        end
                        if sum(highMask) > 1
                            uppers[ti, ni, (j-1)*nBatch+bi] = std(predTmp[ti, ni, bi, highMask]) # upper bound across ensemble
                        elseif sum(highMask) == 1
                            uppers[ti, ni, (j-1)*nBatch+bi] = predTmp[ti,ni,bi,highMask][1]-μi 
                        end
                    end
                end
            end
            # lowers[:, :, (j-1)*nBatch+1:j*nBatch] .= minimum(predTmp, dims=4) # lower bound across ensemble
            # uppers[:, :, (j-1)*nBatch+1:j*nBatch] .= maximum(predTmp, dims=4) # upper bound across ensemble
        elseif nDim == 2 && !returnAll
            predictions[:, :, :, (j-1)*nBatch+1:j*nBatch] .= mean(predTmp, dims=5) # average prediction across ensemble
            σs[:, :, :, (j-1)*nBatch+1:j*nBatch] .= std(predTmp, dims=5) # standard deviation across ensemble
            for ti = 1:nT
                for ci = 1:nC
                    for bi = 1:nBatch
                        for ni = 1:nLC
                            μi = predictions[ti, ni, ci, (j-1)*nBatch+bi]
                            lowMask = nothing
                            lowMask = (predTmp[ti, ni, ci, bi, :] .< μi)
                            highMask = .!lowMask
                            if sum(lowMask) > 1
                                lowers[ti, ni, ci, (j-1)*nBatch+bi] = std(predTmp[ti, ni, ci, bi, lowMask]) # lower bound across ensemble
                            elseif sum(lowMask) == 1
                                lowers[ti, ni, ci, (j-1)*nBatch+bi] = μi - predTmp[ti,ni,ci,bi,lowMask][1]
                            end
                            if sum(highMask) > 1
                                uppers[ti, ni, ci, (j-1)*nBatch+bi] = std(predTmp[ti, ni, ci, bi, highMask]) # upper bound across ensemble
                            elseif sum(highMask) == 1
                                uppers[ti, ni, ci, (j-1)*nBatch+bi] = predTmp[ti,ni,ci,bi,highMask][1] - μi
                            end
                        end
                    end
                end
            end
        else
            #return all predictions from ensemble
            if nDim == 1
                predictions[:, :, (j-1)*nBatch+1:j*nBatch, :] .= predTmp
            else
                predictions[:, :, :, (j-1)*nBatch+1:j*nBatch, :] .= predTmp
            end
        end
        GC.gc(true) #force garbage collection to avoid memory issues
        if CUDA.functional()
            CUDA.reclaim()
        end
    end
    if returnAll
        return predictions  # Return all predictions from ensemble
    else
        return predictions, σs, lowers, uppers  # Average predictions across ensemble
    end
end

function progress!(i,n,tStart,strLen,l;
    nOut=100, lOld=nothing, makePlot=false, losses=nothing,
    fixed_metrics=nothing, fixed_metric_label="fixed metric", title="") #add live unicode plot of loss function? could be fun lol
    if i == 1
        modelString = "["*" "^25 *"]"*" XX% complete -- "*"estimated 00:00:00 left (0.0s/it) | loss = 0.00"
        if !isnothing(lOld)
            modelString = modelString * " ↑"
        end
        strLen = length(modelString)
    end
    if i % ceil(Int,n/nOut) == 0 #output every 1% of iterations
        tNew = time()
        timeLeft = (tNew-tStart)*(n/i - 1) #( iterLeft / iterPerSec ) =  (n-k) / (k/(tNew-tStart)) = (tNew-tStart)*(n/k - 1)
        hours = floor(Int,timeLeft/3600)
        hours = hours < 10 ? "0$(hours)" : string(hours)
        minutes = floor(Int,(timeLeft % 3600)/60)
        minutes = minutes < 10 ? "0$(minutes)" : string(minutes)
        seconds = round(Int,(timeLeft % 3600) % 60)
        seconds = seconds < 10 ? "0$(seconds)" : string(seconds)
        place = Int(ceil(nOut*i/n)) 
        percent = place < 10 ? "0$(place)" : string(place)
        place = ceil(Int,place/4) #scale bar to 25 characters to prevent overflow
        progressBar = "["*"="^(place-1)*">"*" "^(25-place)*"]"
        percentStr = "$(percent)% complete"
        timeStr = i > 0 ? (parse(Int,hours) > 24 ? "> $(hours)" : "$(hours):$(minutes):$(seconds)") : "N/A"
        if length(l) == 1
            str = progressBar * " " * percentStr * " — estimated " * timeStr * " left ($(round(i/(tNew-tStart),sigdigits=2))it/s)" * " | loss = $(round(l,sigdigits=3))"
        else
            str = progressBar * " " * percentStr * " — estimated " * timeStr * " left ($(round(i/(tNew-tStart),sigdigits=2))it/s)" * " | losses (train, validation) = ($(round(l[1],sigdigits=3)), $(round(l[2],sigdigits=3)))"
        end
        if !isnothing(lOld)
            if length(l) == 1
                str = str* "    " #4 spaces
            else
                str = str* "      " #8 spaces
            end
        end
        if makePlot
            # print("\033]H\033]2J") #clear screen    
            run(`printf "\033c"`) #clear screen in bash terminal
            println(title)
        else
            print("\r"*" "^strLen*"\r")
        end
        printstyled(split(progressBar,">")[1],color=:cyan)
        printstyled(">",color=:magenta,blink=true,bold=true)
        printstyled(split(progressBar,">")[2],color=:cyan)
        print(" ")
        printstyled("$(percent)%",color=:magenta,bold=true)
        print(" complete — estimated ")
        printstyled(timeStr,color=:red,bold=true)
        print(" left (")
        printstyled("$(round(i/(time()-tStart),sigdigits=3))",color=:red,bold=true)
        if length(l) == 1
            print(" it/s) | loss = $(round(l,sigdigits=3))")
            if !isnothing(lOld)
                if l < lOld 
                    printstyled(" ↓",color=:green,bold=true)
                elseif l > lOld
                    printstyled(" ↑",color=:red,bold=true)
                else
                    printstyled(" –",color=:yellow,bold=true)
                end
            end
        else
            print(" it/s) | losses (train, validation) = ($(round(l[1], sigdigits=3))")
            if !isnothing(lOld)
                if l[1] < lOld[1]
                    printstyled(" ↓",color=:green,bold=true)
                elseif l[1] > lOld[1]
                    printstyled(" ↑",color=:red,bold=true)
                else
                    printstyled(" –",color=:yellow,bold=true)
                end
            end
            print(", $(round(l[2], sigdigits=3))")
            if !isnothing(lOld)
                if l[2] < lOld[2]
                    printstyled(" ↓",color=:green,bold=true)
                elseif l[2] > lOld[2]
                    printstyled(" ↑",color=:red,bold=true)
                else
                    printstyled(" –",color=:yellow,bold=true)
                end
            end
            print(")")
        end
        strLen = length(str) + 10 #for redundancy
        if makePlot && !isnothing(losses)
            print("\n")
            x = 0:i
            window = i <= 10 ? 1 : i-10
            ymax = maximum(filter(isfinite, vec(losses[:,window:i+1])); init=1e-6)
            try
                p_loss = lineplot(x, [losses[1,1:i+1] losses[2,1:i+1]],
                    name=["train" "validation"], color=[:blue :red],
                    xlabel="epoch", ylabel="loss [arbitrary]",
                    title="Scheduled Loss", compact=true, ylim=(0, ymax * 1.1))
                has_fixed_metrics = !isnothing(fixed_metrics) && any(isfinite, fixed_metrics[:, 1:i+1])
                if has_fixed_metrics
                    ymax_fixed = maximum(filter(isfinite, vec(fixed_metrics[:, window:i+1])); init=1e-6)
                    p_fixed = lineplot(x, [fixed_metrics[1,1:i+1] fixed_metrics[2,1:i+1]],
                        name=["train" "validation"], color=[:blue :red],
                        xlabel="epoch", ylabel=fixed_metric_label,
                        title="Fixed Metric", compact=true, ylim=(0, ymax_fixed * 1.1))
                    print(gridplot([p_loss, p_fixed]))
                else
                    Base.show(stdout, p_loss)
                end
            catch
            end
        end
        flush(stdout)
    end
    if i == n
        print("\r"*" "^strLen*"\r")
        progressBar = "["*"="^24*">"*"]"
        printstyled(split(progressBar,">")[1],color=:cyan)
        printstyled(">",color=:green,bold=true)
        printstyled(split(progressBar,">")[2],color=:cyan)
        print(" ")
        printstyled("100% complete",color=:green,bold=true)
        tElapsed = time()-tStart
        hours = floor(Int,tElapsed/3600)
        hours = hours < 10 ? "0$(hours)" : string(hours)
        minutes = floor(Int,(tElapsed % 3600)/60)
        minutes = minutes < 10 ? "0$(minutes)" : string(minutes)
        seconds = round(Int,(tElapsed % 3600) % 60)
        seconds = seconds < 10 ? "0$(seconds)" : string(seconds)
        print(" — total time = $(hours):$(minutes):$(seconds) (")
        printstyled("$(round(i/(tNew-tStart),sigdigits=2))",color=:red,bold=true)
        if length(l) == 1
            print(" it/s) | final loss = $(round(l,sigdigits=3))")
        else
            print(" it/s) | final losses (train, validation) = ($(round(l[1],sigdigits=3)), $(round(l[2],sigdigits=3)))")
        end
        if !isnothing(lOld)
            if l < lOld 
                printstyled(" ↓",color=:green,bold=true)
            elseif l > lOld
                printstyled(" ↑",color=:red,bold=true)
            else
                printstyled(" –",color=:yellow,bold=true)
            end
        end
        println("\n")
        if makePlot && !isnothing(losses)
            x = 0:i
            window = i <= 10 ? 1 : i-10
            ymax = maximum(filter(isfinite, vec(losses[:,window:i+1])); init=1e-6)
            try
                p=lineplot(x, [losses[1,1:i+1] losses[2,1:i+1]],name=["train" "validation"],color=[:blue :red],xlabel="epoch", ylabel="loss [arbitrary]",
                    compact=true, ylim=(0,ymax*1.1))
                Base.show(stdout,p)
            catch
            end
        end
        flush(stdout)
    end
    return strLen
end
