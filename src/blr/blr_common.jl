module BLRCommon

using Statistics

export BLRGrid, PAPER_GRID, N_V, N_INPUT, Y_SCALE,
       LINE_FLUX_CH, LINE_SIGMA_CH, SPEC_MASK_CH, CONT_FLUX_CH,
       CONT_SIGMA_CH, CONT_MASK_CH, WINDOW_MASK_CH, MEAN_PROFILE_CH,
       time_grid, lag_grid, velocity_grid, velocity_edges_kms, velocity_edges_c,
       psi_vt_to_timechan, psi_timechan_to_vt, normalize_psi!,
       velocity_marginal, tau_quantile, target_mass_fraction,
       campaign_window_mask, assemble_input_channels, validate_input_contract

const N_V = 51
const N_INPUT = 158
const Y_SCALE = 50.0f0

const LINE_FLUX_CH = 1:51
const LINE_SIGMA_CH = 52:102
const SPEC_MASK_CH = 103
const CONT_FLUX_CH = 104
const CONT_SIGMA_CH = 105
const CONT_MASK_CH = 106
const WINDOW_MASK_CH = 107
const MEAN_PROFILE_CH = 108:158

struct BLRGrid
    nT::Int
    dt::Float64
    nT_out::Int
    dt_out::Float64
    nT_neg::Int
end

const PAPER_GRID = BLRGrid(3653, 1.0, 259, 1.0, 8)

time_grid(g::BLRGrid=PAPER_GRID) = collect(range(0.0; step=g.dt, length=g.nT))
lag_grid(g::BLRGrid=PAPER_GRID) =
    collect(range(-g.nT_neg * g.dt_out; step=g.dt_out, length=g.nT_out))
velocity_grid() = collect(range(-10_000.0, 10_000.0; length=N_V))

function velocity_edges_kms()
    v = velocity_grid()
    dv = v[2] - v[1]
    return vcat(v[1] - dv / 2, (v[1:end-1] .+ v[2:end]) ./ 2, v[end] + dv / 2)
end

velocity_edges_c() = velocity_edges_kms() ./ 3.0e5

"""Convert a `(velocity, lag)` response to DCNN2's `(lag, channel)` layout."""
function psi_vt_to_timechan(psi::AbstractMatrix)
    size(psi, 1) == N_V || error("Expected $N_V velocity rows, got $(size(psi, 1))")
    return Float32.(permutedims(psi, (2, 1)))
end

"""Convert DCNN2's `(lag, channel)` response to `(velocity, lag)` layout."""
function psi_timechan_to_vt(psi::AbstractMatrix)
    size(psi, 2) == N_V || error("Expected $N_V velocity columns, got $(size(psi, 2))")
    return Float32.(permutedims(psi, (2, 1)))
end

"""
Normalize one whole velocity-delay map with one scalar. Per-velocity-channel
normalization is forbidden because it erases the response line profile.
"""
function normalize_psi!(psi::AbstractMatrix; y_scale::Real=Y_SCALE)
    all(isfinite, psi) || error("Transfer function contains non-finite values")
    minimum(psi) >= 0 || error("Transfer function must be non-negative")
    mass = sum(psi)
    mass > 1e-10 || error("Transfer function has zero mass")
    psi .*= y_scale / mass
    return psi
end

velocity_marginal(psi_vt::AbstractMatrix) = vec(sum(psi_vt; dims=2))

function tau_quantile(psi_vt::AbstractMatrix, tau::AbstractVector, q::Real)
    size(psi_vt, 2) == length(tau) || error("Lag grid and response shape differ")
    0 <= q <= 1 || error("q must lie in [0,1]")
    marginal = vec(sum(max.(psi_vt, zero(eltype(psi_vt))); dims=1))
    total = sum(marginal)
    total > 0 || error("Cannot measure a zero-mass response")
    idx = searchsortedfirst(cumsum(marginal), q * total)
    return Float64(tau[clamp(idx, 1, length(tau))])
end

function target_mass_fraction(psi_vt::AbstractMatrix, tau_native::AbstractVector,
                              g::BLRGrid=PAPER_GRID)
    size(psi_vt, 2) == length(tau_native) || error("Lag grid and response shape differ")
    total = sum(max.(psi_vt, zero(eltype(psi_vt))))
    total > 0 || return 0.0
    limits = extrema(lag_grid(g))
    keep = (tau_native .>= limits[1]) .& (tau_native .<= limits[2])
    return Float64(sum(max.(psi_vt[:, keep], zero(eltype(psi_vt)))) / total)
end

function campaign_window_mask(baseline_days::Real, g::BLRGrid=PAPER_GRID)
    0 < baseline_days <= last(time_grid(g)) ||
        error("baseline_days=$baseline_days lies outside the paper grid")
    return Float32.(time_grid(g) .<= baseline_days + 1e-8)
end

function _require_shape(name, value, expected)
    size(value) == expected || error("$name has shape $(size(value)); expected $expected")
end

"""
Assemble one `(time, channel)` input sample using the locked 158-channel schema.
All inputs must already be centered/scaled and sampled on the common time grid.
"""
function assemble_input_channels(line_flux::AbstractMatrix,
                                 line_sigma::AbstractMatrix,
                                 spec_mask::AbstractVector,
                                 cont_flux::AbstractVector,
                                 cont_sigma::AbstractVector,
                                 cont_mask::AbstractVector,
                                 window_mask::AbstractVector,
                                 mean_profile::AbstractVector)
    nT = size(line_flux, 1)
    _require_shape("line_flux", line_flux, (nT, N_V))
    _require_shape("line_sigma", line_sigma, (nT, N_V))
    for (name, value) in (("spec_mask", spec_mask), ("cont_flux", cont_flux),
                          ("cont_sigma", cont_sigma), ("cont_mask", cont_mask),
                          ("window_mask", window_mask))
        length(value) == nT || error("$name has length $(length(value)); expected $nT")
    end
    length(mean_profile) == N_V ||
        error("mean_profile has length $(length(mean_profile)); expected $N_V")

    x = zeros(Float32, nT, N_INPUT)
    x[:, LINE_FLUX_CH] .= Float32.(line_flux)
    x[:, LINE_SIGMA_CH] .= Float32.(line_sigma)
    x[:, SPEC_MASK_CH] .= Float32.(spec_mask)
    x[:, CONT_FLUX_CH] .= Float32.(cont_flux)
    x[:, CONT_SIGMA_CH] .= Float32.(cont_sigma)
    x[:, CONT_MASK_CH] .= Float32.(cont_mask)
    x[:, WINDOW_MASK_CH] .= Float32.(window_mask)
    x[:, MEAN_PROFILE_CH] .= reshape(Float32.(mean_profile), 1, N_V)
    validate_input_contract(x)
    return x
end

function _binary_channel(x::AbstractVector, name::AbstractString)
    all(v -> v == 0 || v == 1, x) || error("$name must be binary")
end

"""Validate mask, uncertainty, profile, and zero-tail invariants in one assembled input."""
function validate_input_contract(x::AbstractMatrix; atol::Real=1e-6)
    size(x, 2) == N_INPUT || error("Expected $N_INPUT input channels")
    all(isfinite, x) || error("Input contains non-finite values")
    minimum(x[:, LINE_SIGMA_CH]) >= -atol || error("Line sigma is negative")
    minimum(x[:, CONT_SIGMA_CH]) >= -atol || error("Continuum sigma is negative")
    _binary_channel(view(x, :, SPEC_MASK_CH), "spectroscopy mask")
    _binary_channel(view(x, :, CONT_MASK_CH), "continuum mask")
    _binary_channel(view(x, :, WINDOW_MASK_CH), "campaign window")

    spec_off = view(x, :, SPEC_MASK_CH) .== 0
    cont_off = view(x, :, CONT_MASK_CH) .== 0
    maximum(abs, view(x, spec_off, LINE_SIGMA_CH); init=0.0) <= atol ||
        error("Line sigma must be zero outside direct observations")
    maximum(abs, view(x, cont_off, CONT_SIGMA_CH); init=0.0) <= atol ||
        error("Continuum sigma must be zero outside direct observations")

    window_off = view(x, :, WINDOW_MASK_CH) .== 0
    if any(window_off)
        zero_tail_ch = vcat(collect(LINE_FLUX_CH), collect(LINE_SIGMA_CH),
                            [SPEC_MASK_CH, CONT_FLUX_CH, CONT_SIGMA_CH, CONT_MASK_CH])
        maximum(abs, view(x, window_off, zero_tail_ch); init=0.0) <= atol ||
            error("Data, uncertainty, or observation masks are non-zero after the baseline")
    end

    profile = view(x, :, MEAN_PROFILE_CH)
    maximum(abs, profile .- view(profile, 1:1, :); init=0.0) <= atol ||
        error("Mean-profile side channels must be constant in time")
    return true
end

end # module
