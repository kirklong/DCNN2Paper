module BLRModel

using Flux
using JLD2

include(joinpath(@__DIR__, "../DCNN.jl"))
include(joinpath(@__DIR__, "blr_common.jl"))
using .BLRCommon

export Factorized2DResidual, Conditional2DVelocityHead,
       BLRFactorizedLagDecoder, BLRModelConfig,
       build_blr_model, predict_blr_tf, predict_blr_lag_marginal,
       save_blr_model, load_blr_model

"""Configuration needed to reconstruct a BLR model before loading its state."""
Base.@kwdef struct BLRModelConfig
    nT::Int = PAPER_GRID.nT
    nInputChannels::Int = N_INPUT
    nT_out::Int = PAPER_GRID.nT_out
    nVelocity::Int = N_V
    maxChannels::Int = 16
    velocityRank::Int = 12
    head_type::String = "conditional2d"
    head_features::Int = 8
    head_blocks::Int = 2
    dropout_rate::Float32 = 0.1f0
end

"""Residual local convolution over lag and velocity, with factorized 5x1 and 1x5 kernels."""
struct Factorized2DResidual
    block
end

Flux.@layer Factorized2DResidual
(m::Factorized2DResidual)(x) = x .+ m.block(x)

function Factorized2DResidual(features::Int)
    features > 0 || error("features must be positive")
    return Factorized2DResidual(Chain(
        Conv((5, 1), features=>features, NNlib.gelu, pad=legacy_same_pad((5, 1)), bias=false,
             init=Flux.glorot_normal),
        Conv((1, 5), features=>features, NNlib.gelu, pad=legacy_same_pad((1, 5)), bias=false,
             init=Flux.glorot_normal),
        BatchNorm(features),
    ))
end

"""
Nested lag-mass and conditional-velocity output head.

The first branch predicts a positive one-dimensional lag distribution `A(τ)`. The
second predicts a row-stochastic `P(v|τ)` with a velocity-axis softmax. Their product is
the two-dimensional transfer function, so summing over velocity recovers `A(τ)` to
floating-point precision by construction.
"""
struct Conditional2DVelocityHead
    lag_projection
    velocity_projection
    velocity_refinement
    velocity_output
    n_velocity::Int
    features::Int
    blocks::Int
    target_mass::Float32
end

Flux.@layer Conditional2DVelocityHead

function Conditional2DVelocityHead(in_channels::Int, n_velocity::Int;
                                   features::Int=16, blocks::Int=4,
                                   target_mass::Real=Y_SCALE)
    features > 0 || error("features must be positive")
    blocks > 0 || error("blocks must be positive")
    n_velocity > 1 || error("n_velocity must exceed one")
    lag_projection = Chain(
        Conv((5,), in_channels=>in_channels, NNlib.gelu, pad=legacy_same_pad((5,)), bias=false,
             init=Flux.glorot_normal),
        BatchNorm(in_channels),
        Conv((1,), in_channels=>1, pad=legacy_same_pad((1,)), bias=true,
             init=Flux.glorot_normal),
    )
    velocity_refinement = Chain(
        (Factorized2DResidual(features) for _ in 1:blocks)...)
    return Conditional2DVelocityHead(
        lag_projection,
        Conv((1,), in_channels=>n_velocity * features, pad=legacy_same_pad((1,)), bias=true,
             init=Flux.glorot_normal),
        velocity_refinement,
        Conv((1, 1), features=>1, pad=legacy_same_pad((1, 1)), bias=true,
             init=Flux.glorot_normal),
        n_velocity,
        features,
        blocks,
        Float32(target_mass),
    )
end

function conditional_components(m::Conditional2DVelocityHead, x)
    lag_positive = NNlib.softplus.(m.lag_projection(x))
    lag_mass = lag_positive .* (m.target_mass ./
        max.(sum(lag_positive; dims=1), eps(eltype(lag_positive))))

    projected = m.velocity_projection(x)
    grid = reshape(projected, size(projected, 1), m.n_velocity, m.features,
                   size(projected, 3))
    velocity_logits = dropdims(m.velocity_output(m.velocity_refinement(grid)); dims=3)
    conditional_velocity = NNlib.softmax(velocity_logits; dims=2)
    return lag_mass, conditional_velocity
end

lag_marginal(m::Conditional2DVelocityHead, x) = first(conditional_components(m, x))

function (m::Conditional2DVelocityHead)(x)
    lag_mass, conditional_velocity = conditional_components(m, x)
    return lag_mass .* conditional_velocity
end

"""Progressive lag decoder with the BLR-specific factorized velocity head."""
struct BLRFactorizedLagDecoder
    coarse_queries
    bridge_attn
    bridge_norm
    stages
    final_refine
    out_head
end

Flux.@layer BLRFactorizedLagDecoder

function _decode_lag_tokens(m::BLRFactorizedLagDecoder, encoded)
    z, skips = encoded
    lag_tokens = repeat_queries(m.coarse_queries, size(z, 3))
    lag_tokens = lag_tokens .+ m.bridge_norm(m.bridge_attn(lag_tokens, z))
    for (stage, skip_features) in zip(m.stages, skips)
        lag_tokens = stage(lag_tokens, skip_features)
    end
    return m.final_refine(lag_tokens)
end

(m::BLRFactorizedLagDecoder)(encoded) = m.out_head(_decode_lag_tokens(m, encoded))

function lag_marginal(m::BLRFactorizedLagDecoder, encoded)
    lag_tokens = _decode_lag_tokens(m, encoded)
    return m.out_head isa Conditional2DVelocityHead ?
        lag_marginal(m.out_head, lag_tokens) : sum(m.out_head(lag_tokens); dims=2)
end

function _driver_decoder(nT::Int, max_channels::Int, dropout_rate::Real)
    channels = 4 * max_channels
    kernel = min(15, max(5, 2 * floor(Int, nT / 512) + 5))
    return Chain(
        residual_block_1d(channels; kernel=kernel, act=elu, dropout_rate=dropout_rate),
        ResizeSequence1D(nT),
        Conv((kernel,), channels=>2 * max_channels, elu, pad=legacy_same_pad((kernel,)), bias=false,
             init=Flux.glorot_normal),
        BatchNorm(2 * max_channels),
        residual_block_1d(2 * max_channels; kernel=kernel, act=elu,
                          dropout_rate=dropout_rate),
        Conv((1,), 2 * max_channels=>1, pad=legacy_same_pad((1,)), bias=true),
    )
end

"""Build the paper BLR dual-head model without changing any Rubin/DCNN2 builder."""
function build_blr_model(config::BLRModelConfig=BLRModelConfig())
    config.head_type == "conditional2d" ||
        error("unsupported BLR head_type \"$(config.head_type)\"; expected \"conditional2d\"")
    config.head_features > 0 || error("head_features must be positive")
    config.head_blocks > 0 || error("head_blocks must be positive")
    encoder, skip_channels = build_unet_time_encoder(config.nT, config.nInputChannels;
        maxChannels=config.maxChannels, dropout_rate=config.dropout_rate,
        act=elu, return_stem_skip=true)
    base_decoder = build_progressive_unet_lag_decoder(skip_channels,
        4 * config.maxChannels; nT_out=config.nT_out,
        nOutputChannels=config.velocityRank, dropout_rate=config.dropout_rate,
        act=elu, n_heads=4, stage_lengths=progressive_lag_lengths_tuned(config.nT_out),
        skip_scales=(1.0f0, 1.0f0, 0.75f0, 0.25f0))
    output_head = Conditional2DVelocityHead(4 * config.maxChannels, config.nVelocity;
                                             features=config.head_features,
                                             blocks=config.head_blocks)
    tf_decoder = BLRFactorizedLagDecoder(
        base_decoder.coarse_queries,
        base_decoder.bridge_attn,
        base_decoder.bridge_norm,
        base_decoder.stages,
        base_decoder.final_refine,
        output_head,
    )
    return DualHeadCNN(encoder, tf_decoder,
                       _driver_decoder(config.nT, config.maxChannels,
                                       config.dropout_rate))
end

build_blr_model(; kwargs...) = build_blr_model(BLRModelConfig(; kwargs...))

predict_blr_tf(model, x) = model.tf_decoder(model.encoder(x))
predict_blr_lag_marginal(model, x) = lag_marginal(model.tf_decoder, model.encoder(x))

function save_blr_model(model, path::AbstractString, config::BLRModelConfig)
    parent = dirname(path)
    isempty(parent) || mkpath(parent)
    config_record = NamedTuple{fieldnames(BLRModelConfig)}(
        Tuple(getfield(config, name) for name in fieldnames(BLRModelConfig)))
    jldsave(path; model_state=Flux.state(cpu(model)), config=config_record)
    return path
end

function load_blr_model(path::AbstractString)
    data = JLD2.load(path)
    stored = data["config"]
    hasproperty(stored, :head_type) ||
        error("BLR checkpoint $path has no head_type; legacy head checkpoints are unsupported")
    defaults = BLRModelConfig()
    config = BLRModelConfig(; (name => (hasproperty(stored, name) ?
                                  getproperty(stored, name) : getfield(defaults, name))
                               for name in fieldnames(BLRModelConfig))...)
    model = build_blr_model(config)
    Flux.loadmodel!(model, data["model_state"])
    assert_legacy_padding(model; context=path)
    return model, config
end

end # module
