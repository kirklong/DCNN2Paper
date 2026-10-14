module BLRAugment

using Random
using Statistics

include(joinpath(@__DIR__, "blr_common.jl"))
using .BLRCommon

export blr_augment_input

function _backend_copy_like(x, cpu_array)
    result = similar(x, eltype(x), size(cpu_array))
    copyto!(result, cpu_array)
    return result
end

function _dropout_keep(rng, x, probability::Real, length_range)
    nT, _, batch = size(x)
    keep = ones(eltype(x), nT, 1, batch)
    window_cpu = Array(x[:, WINDOW_MASK_CH:WINDOW_MASK_CH, :])
    for sample in 1:batch
        rand(rng) < probability || continue
        last_valid = something(findlast(>(0), @view(window_cpu[:, 1, sample])), nT)
        block_length = min(rand(rng, length_range), last_valid)
        first_index = rand(rng, 1:max(1, last_valid - block_length + 1))
        keep[first_index:first_index + block_length - 1, 1, sample] .= 0
    end
    return _backend_copy_like(x, keep)
end

function _velocity_keep(rng, x, probability::Real, width_range)
    batch = size(x, 3)
    keep = ones(eltype(x), 1, N_V, batch)
    for sample in 1:batch
        rand(rng) < probability || continue
        width = min(rand(rng, width_range), N_V)
        first_velocity = rand(rng, 1:(N_V - width + 1))
        keep[1, first_velocity:first_velocity + width - 1, sample] .= 0
    end
    return _backend_copy_like(x, keep)
end

"""
Apply spectroscopy-aware training augmentation to a fresh input tensor.

Whole-epoch dropout updates data, uncertainty, and observation-mask channels together.
Velocity dropout removes a contiguous detector region without pretending the spectrum was
not observed. The campaign window and observation-derived mean profile are immutable.
"""
function blr_augment_input(x;
        noise_frac::Real=0,
        epoch_dropout::Real=0,
        vel_dropout::Real=0,
        epoch_length=2:15,
        velocity_width=5:15,
        rng::AbstractRNG=Random.default_rng())
    all(0 .<= (noise_frac, epoch_dropout, vel_dropout) .<= 1) ||
        error("augmentation probabilities/fractions must lie in [0, 1]")
    size(x, 2) == N_INPUT || error("Expected $N_INPUT input channels")
    noise_frac == 0 && epoch_dropout == 0 && vel_dropout == 0 && return x

    augmented = copy(x)
    if noise_frac > 0
        line = @view augmented[:, LINE_FLUX_CH, :]
        line_mean = sum(line; dims=1) ./ size(line, 1)
        line_scale = sqrt.(max.(sum(abs2, line; dims=1) ./ size(line, 1) .-
                                line_mean .^ 2, zero(eltype(x))))
        line_noise_cpu = randn(rng, eltype(x), size(line))
        line_noise = _backend_copy_like(x, line_noise_cpu)
        spec_mask = @view augmented[:, SPEC_MASK_CH:SPEC_MASK_CH, :]
        line .+= eltype(x)(noise_frac) .* line_scale .* line_noise .* spec_mask

        continuum = @view augmented[:, CONT_FLUX_CH:CONT_FLUX_CH, :]
        cont_mean = sum(continuum; dims=1) ./ size(continuum, 1)
        cont_scale = sqrt.(max.(sum(abs2, continuum; dims=1) ./ size(continuum, 1) .-
                                cont_mean .^ 2, zero(eltype(x))))
        cont_noise_cpu = randn(rng, eltype(x), size(continuum))
        cont_noise = _backend_copy_like(x, cont_noise_cpu)
        cont_mask = @view augmented[:, CONT_MASK_CH:CONT_MASK_CH, :]
        continuum .+= eltype(x)(noise_frac) .* cont_scale .* cont_noise .* cont_mask
    end

    if epoch_dropout > 0
        spec_keep = _dropout_keep(rng, augmented, epoch_dropout, epoch_length)
        @views augmented[:, LINE_FLUX_CH, :] .*= spec_keep
        @views augmented[:, LINE_SIGMA_CH, :] .*= spec_keep
        @views augmented[:, SPEC_MASK_CH:SPEC_MASK_CH, :] .*= spec_keep

        cont_keep = _dropout_keep(rng, augmented, epoch_dropout, epoch_length)
        @views augmented[:, CONT_FLUX_CH:CONT_MASK_CH, :] .*= cont_keep
    end

    if vel_dropout > 0
        velocity_keep = _velocity_keep(rng, augmented, vel_dropout, velocity_width)
        @views augmented[:, LINE_FLUX_CH, :] .*= velocity_keep
        @views augmented[:, LINE_SIGMA_CH, :] .*= velocity_keep
    end
    return augmented
end

end # module
