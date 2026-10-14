"""
    ADtransfer.jl - Novikov-Thorne Accretion Disk Transfer Function Generator

    Generates transfer functions for thin accretion disks using the Novikov-Thorne model.
    Based on the physics from Fagin & Chan's Quasar_ML implementation, translated to Julia.

    Reference: https://github.com/JFagin/Quasar_ML
    Physics: Novikov-Thorne disk model with optional GR corrections (Kerr metric redshift)
"""

module ADtransfer

using LinearAlgebra
using Statistics
using Interpolations
using FFTW
using DSP
using Random
using Distributions
using DelimitedFiles
using BroadLineRegions
const BLR = BroadLineRegions

export AccretionDiskParams, generate_transfer_function, generate_ad_training_samples
export ISCO_radius, compute_kerr_redshift, temperature_profile
export BLRContaminationParams, BLR_contaminate, generate_random_BLR_params

# ================================
# Physical Constants (SI units)
# ================================
const c_light = 2.99792458e8        # Speed of light [m/s]
const G_grav = 6.67430e-11          # Gravitational constant [m³/kg/s²]
const m_p = 1.67262192e-27          # Proton mass [kg]
const σ_sb = 5.670374419e-8         # Stefan-Boltzmann constant [W/m²/K⁴]
const h_planck = 6.62607015e-34     # Planck constant [J·s]
const k_B = 1.380649e-23            # Boltzmann constant [J/K]
const M_sun = 1.989e30              # Solar mass [kg]
const σ_T = 6.6524587158e-29        # Thomson cross section [m²]
const AA = 1e-10                     # Angstrom [m]
const seconds_per_day = 86400.0      # Seconds per day

"""
    AccretionDiskParams

Parameters for Novikov-Thorne accretion disk model.

# Fields
- `log_mass::Float64`: log₁₀(M_BH/M_sun) - Black hole mass
- `log_eddington_ratio::Float64`: log₁₀(L/L_Edd / η) - Eddington ratio divided by radiative efficiency
- `spin::Float64`: Dimensionless spin parameter a ∈ [-1, 1]
- `inclination::Float64`: Viewing inclination angle [degrees]
- `height::Float64`: Corona height above disk [r_g]
- `beta::Float64`: Temperature profile slope (3/4 for standard Shakura-Sunyaev)
- `redshift::Float64`: Cosmological redshift z
- `f_lamp::Float64`: Lamppost luminosity fraction (X-ray reprocessing strength)
"""
@kwdef struct AccretionDiskParams
    log_mass::Float64 = 8.0              # log10(M/M_sun)
    log_eddington_ratio::Float64 = -1.0  # log10(L/L_Edd / eta)
    spin::Float64 = 0.0                  # Kerr spin parameter [-1, 1]
    inclination::Float64 = 30.0          # degrees
    height::Float64 = 10.0               # corona height [r_g]
    beta::Float64 = 0.75                 # temperature slope T ~ r^(-beta)
    redshift::Float64 = 0.0              # cosmological redshift
    f_lamp::Float64 = 0.01               # lamppost fraction
end

# Copy constructor: create a new AccretionDiskParams by copying from an existing one with modifications
function AccretionDiskParams(base::AccretionDiskParams;
                              log_mass::Float64 = base.log_mass,
                              log_eddington_ratio::Float64 = base.log_eddington_ratio,
                              spin::Float64 = base.spin,
                              inclination::Float64 = base.inclination,
                              height::Float64 = base.height,
                              beta::Float64 = base.beta,
                              redshift::Float64 = base.redshift,
                              f_lamp::Float64 = base.f_lamp)
    AccretionDiskParams(log_mass, log_eddington_ratio, spin, inclination, height, beta, redshift, f_lamp)
end

"""
    ISCO_radius(a::Float64) -> Float64

Compute the Innermost Stable Circular Orbit (ISCO) radius in units of r_g = GM/c².

For prograde orbits (a > 0), ISCO decreases from 6r_g (Schwarzschild) to 1r_g (extremal Kerr).
For retrograde orbits (a < 0), ISCO increases up to 9r_g.

# Arguments
- `a::Float64`: Dimensionless spin parameter, -1 ≤ a ≤ 1

# Returns
- ISCO radius in units of r_g
"""
function ISCO_radius(a::Float64)
    # Clamp spin to avoid numerical issues
    a_clamped = clamp(abs(a), 1e-6, 0.9999)
    
    Z1 = 1 + (1 - a_clamped^2)^(1/3) * ((1 + a_clamped)^(1/3) + (1 - a_clamped)^(1/3))
    Z2 = sqrt(3 * a_clamped^2 + Z1^2)
    
    return 3 + Z2 - sign(a) * sqrt((3 - Z1) * (3 + Z1 + 2*Z2))
end

"""
    compute_kerr_redshift(r, phi, theta, a) -> z

Compute the gravitational + Doppler redshift for photons from a Kerr black hole accretion disk.

Based on Eq. 26 from https://iopscience.iop.org/article/10.3847/1538-4357/abe305

# Arguments
- `r`: Radius in units of r_g
- `phi`: Azimuthal angle [radians]
- `theta`: Polar angle / inclination [radians]
- `a`: Dimensionless spin parameter

# Returns
- Redshift factor z (such that λ_obs = λ_emit * (1+z))
"""
function compute_kerr_redshift(r::AbstractArray, phi::AbstractArray, theta::Float64, a::Float64)
    # Kerr metric components
    Sigma = r.^2 .+ a^2 * cos(theta)^2
    
    g_tt = -(1.0 .- 2.0 .* r ./ Sigma)
    g_phi_phi = (r.^2 .+ a^2 .+ 2.0 .* r .* a^2 .* sin(theta)^2 ./ Sigma) .* sin(theta)^2
    g_t_phi = -2.0 .* r .* a .* sin(theta)^2 ./ Sigma
    
    # Keplerian angular velocity
    Omega_K = 1.0 ./ max.(r.^(3/2) .+ a, 1e-25)
    
    # Redshift from rotating disk
    z = (1.0 .+ Omega_K .* r .* sin(theta) .* sin.(phi)) ./ 
        sqrt.(max.(-g_tt .- 2.0 .* Omega_K .* g_t_phi .- Omega_K.^2 .* g_phi_phi, 1e-25)) .- 1.0
    
    return z
end

# Scalar version
function compute_kerr_redshift(r::Float64, phi::Float64, theta::Float64, a::Float64)
    Sigma = r^2 + a^2 * cos(theta)^2
    
    g_tt = -(1.0 - 2.0 * r / Sigma)
    g_phi_phi = (r^2 + a^2 + 2.0 * r * a^2 * sin(theta)^2 / Sigma) * sin(theta)^2
    g_t_phi = -2.0 * r * a * sin(theta)^2 / Sigma
    
    Omega_K = 1.0 / max(r^(3/2) + a, 1e-25)
    
    z = (1.0 + Omega_K * r * sin(theta) * sin(phi)) / 
        sqrt(max(-g_tt - 2.0 * Omega_K * g_t_phi - Omega_K^2 * g_phi_phi, 1e-25)) - 1.0
    
    return z
end

"""
    temperature_profile(R, params; GR=true) -> T4_visc, T4_lamp, T0

Compute the Novikov-Thorne temperature profile for an accretion disk.

Returns the fourth power of temperature from viscous heating (T⁴_visc) and 
lamppost irradiation (T⁴_lamp), plus the total effective temperature T₀.

# Arguments
- `R`: Radius array [meters]
- `params::AccretionDiskParams`: Disk parameters
- `GR::Bool`: Use GR corrections (default: true)

# Returns
- `T4_visc`: Viscous heating contribution (T⁴)
- `T4_lamp`: Lamppost irradiation contribution (T⁴)
- `T0`: Total effective temperature [K]
"""
function temperature_profile(R::AbstractArray, params::AccretionDiskParams; GR::Bool=true)
    # Derived quantities
    M_bh = 10^params.log_mass * M_sun
    eddington_ratio = 10^params.log_eddington_ratio
    a = params.spin
    
    # ISCO and gravitational radius
    alpha = ISCO_radius(a)
    r_g = G_grav * M_bh / c_light^2
    R_in = alpha * r_g
    
    # Height includes ISCO offset
    eps = params.height + alpha
    
    # Radiative efficiency (Novikov-Thorne)
    eta = 1.0 - sqrt(1.0 - 2.0 / (3.0 * alpha))
    
    # Mass accretion rate
    M_dot_Edd = 4π * G_grav * M_bh * m_p / (σ_T * c_light * eta)  # Eddington accretion rate [kg/s]
    M_dot = eddington_ratio * M_dot_Edd
    
    # Lamppost efficiency factor
    eta_x_f_col = params.f_lamp * eta / eddington_ratio
    
    # Temperature slope deviation: T ~ r^(-β), s = 3-4β
    s = 3 - 4 * params.beta
    
    # Coefficient for temperature calculation
    coeff = 3.0 * c_light^2 / (8π * σ_sb * r_g) * (M_sun / r_g) * (M_dot / M_sun)
    
    # Initialize temperature arrays
    T4_visc = zeros(size(R))
    
    if GR
        # Full Novikov-Thorne with Page-Thorne relativistic corrections
        x = sqrt.(max.(R ./ r_g, 1e-25))
        x0 = sqrt(R_in / r_g)
        
        # Roots for GR correction terms (from Kerr metric)
        x1 = 2 * cos(acos(a)/3 - π/3)
        x2 = 2 * cos(acos(a)/3 + π/3)
        x3 = -2 * cos(acos(a)/3)
        
        # Full GR temperature (Page-Thorne formula)
        denom = max.(x.^7 .- 3 .* x.^5 .+ 2 .* a .* x.^4, 1e-25)
        
        T4_visc .= coeff ./ denom .* (
            x .- x0 .- (3/2) * a .* log.(max.(x ./ x0, 1e-25)) .-
            3 * (x1 - a)^2 / (x1 * (x1 - x2) * (x1 - x3)) .* log.(max.((x .- x1) ./ (x0 - x1), 1e-25)) .-
            3 * (x2 - a)^2 / (x2 * (x2 - x1) * (x2 - x3)) .* log.(max.((x .- x2) ./ (x0 - x2), 1e-25)) .-
            3 * (x3 - a)^2 / (x3 * (x3 - x1) * (x3 - x2)) .* log.(max.((x .- x3) ./ (x0 - x3), 1e-25))
        )
    else
        # Standard Shakura-Sunyaev (Newtonian approximation)
        T4_visc .= coeff .* (1.0 .- sqrt.(R_in ./ R)) .* (r_g ./ R).^3
    end
    
    # Zero inside ISCO
    T4_visc[R .< R_in] .= 0.0
    
    # Power-law normalization for temperature profile slope modification
    valid_mask = R .>= R_in
    if any(valid_mask)
        power_norm = sum(T4_visc[valid_mask] .* (R[valid_mask] ./ r_g)) / 
                     sum(T4_visc[valid_mask] .* (R[valid_mask] ./ r_g) .* (R[valid_mask] ./ r_g).^s)
        T4_visc .= power_norm .* (max.(R ./ r_g, 1e-25)).^s .* T4_visc
    end
    T4_visc[R .< R_in] .= 0.0
    
    # Lamppost irradiation term (X-ray heating from corona)
    T4_lamp = eta_x_f_col .* coeff .* (4/3) .* eps .* ((R ./ r_g).^2 .+ eps^2).^(-3/2)
    T4_lamp[R .< R_in] .= 0.0
    
    # Total effective temperature
    T0 = (T4_visc .+ T4_lamp).^0.25
    
    return T4_visc, T4_lamp, T0
end

"""
    get_characteristic_radius(params, λ; GR=true) -> R_c, power_norm

Find the characteristic radius R_c where k_B * T(R_c) ≈ h*c/λ.
Used to determine the spatial extent needed for the transfer function calculation.

# Arguments
- `params::AccretionDiskParams`: Disk parameters
- `λ::Float64`: Wavelength [Angstrom]
- `GR::Bool`: Use GR corrections

# Returns
- `R_c`: Characteristic radius [m]
- `power_norm`: Temperature profile normalization factor
"""
function get_characteristic_radius(params::AccretionDiskParams, λ::Float64; GR::Bool=true)
    M_bh = 10^params.log_mass * M_sun
    r_g = G_grav * M_bh / c_light^2
    
    # Create radial grid going out to 10,000 r_g
    R_1D = r_g .* range(1e-4, 10000, length=100000)
    
    # Get temperature profile
    _, _, T0 = temperature_profile(R_1D, params; GR=GR)
    
    # Convert wavelength to meters
    λ_m = λ * AA / (1 + params.redshift)  # Redshift correction
    
    # Find R_c where k_B * T ≈ h*c/λ
    target_T = h_planck * c_light / (k_B * λ_m)
    
    diff = abs.(T0 .- target_T)
    alpha = ISCO_radius(params.spin)
    R_in = alpha * r_g
    diff[R_1D .< 1.5 * R_in] .= 1e10  # Exclude region too close to ISCO
    
    min_idx = argmin(diff)
    R_c = R_1D[min_idx]
    
    return R_c
end

"""
    generate_transfer_function(params::AccretionDiskParams, λ_array;
                               kernel_num_days=500, kernel_resolution=0.1,
                               Nsrc=1000, GR=true) -> τ, Ψ

Generate the accretion disk transfer function Ψ(τ, λ) for given wavelengths.

The transfer function describes how the disk response is distributed in time delay τ
for each wavelength λ. The integrated response at wavelength λ is:

    L(t, λ) = ∫ Ψ(τ, λ) × C(t - τ) dτ

where C is the driving continuum (X-ray) light curve.

# Arguments
- `params::AccretionDiskParams`: Accretion disk parameters
- `λ_array::Vector{Float64}`: Wavelengths [Angstrom]
- `kernel_num_days::Float64`: Maximum time delay to compute [days]
- `kernel_resolution::Float64`: Time resolution [days]
- `Nsrc::Int`: Grid resolution (Nsrc × Nsrc pixels)
- `GR::Bool`: Include GR effects (Kerr redshift/beaming)

# Returns
- `τ::Vector{Float64}`: Time delay array [days]
- `Ψ::Matrix{Float64}`: Transfer function [n_τ × n_λ], reference-band
  normalized: the u band (column 1) sums to 1 and every other band keeps its
  physical response amplitude ratio relative to u. Forward convolution must
  use this amplitude-bearing response directly.
"""
function generate_transfer_function(params::AccretionDiskParams, λ_array::AbstractVector;
                                    kernel_num_days::Float64=500.0,
                                    kernel_resolution::Float64=0.1,
                                    Nsrc::Int=1000,
                                    GR::Bool=true)
    
    n_λ = length(λ_array)
    
    # Derived quantities
    M_bh = 10^params.log_mass * M_sun
    eddington_ratio = 10^params.log_eddington_ratio
    a = params.spin
    z = params.redshift
    
    alpha = ISCO_radius(a)
    r_g = G_grav * M_bh / c_light^2
    R_in = alpha * r_g
    
    eps = params.height + alpha
    Height = eps * r_g
    
    eta = 1.0 - sqrt(1.0 - 2.0 / (3.0 * alpha))
    M_dot_Edd = 4π * G_grav * M_bh * m_p / (σ_T * c_light * eta)
    M_dot = eddington_ratio * M_dot_Edd
    eta_x_f_col = params.f_lamp * eta / eddington_ratio
    
    s = 3 - 4 * params.beta
    
    # Get characteristic radius using reddest wavelength
    λ_red = maximum(λ_array)
    R_c = get_characteristic_radius(params, λ_red; GR=GR)
    pix_scale = 100 * R_c / Nsrc
    
    # Redshift wavelengths
    λ_m = λ_array .* AA ./ (1 + z)  # Convert to meters with cosmological redshift
    
    # Transfer function time grid
    ti_tau = 0.0
    dt_tau = kernel_resolution
    tf_tau = kernel_num_days
    n_tau = Int(floor((tf_tau - ti_tau) / dt_tau))
    τ = range(ti_tau, tf_tau, length=n_tau) |> collect
    
    # Inclination angle
    theta_inc = params.inclination * π / 180.0
    
    # Create 2D spatial grid
    edges = range(-Nsrc/2, Nsrc/2, length=Nsrc+1) |> collect
    bins = 0.5 .* (edges[2:end] .+ edges[1:end-1])
    d_bins = edges[2:end] .- edges[1:end-1]
    
    # Meshgrid
    x_mesh = repeat(bins, 1, Nsrc)
    y_mesh = repeat(bins', Nsrc, 1)
    dx_mesh = repeat(d_bins, 1, Nsrc)
    dy_mesh = repeat(d_bins', Nsrc, 1)
    
    # Convert to physical coordinates
    R_2D = sqrt.(x_mesh.^2 .+ y_mesh.^2) .* pix_scale
    dA_2D = dx_mesh .* dy_mesh .* pix_scale^2
    phi_2D = atan.(y_mesh, x_mesh)
    
    # ISCO mask
    ISCO_mask = R_2D .<= R_in
    
    # Gravitational redshift (Kerr)
    if GR
        z_kerr = compute_kerr_redshift(R_2D ./ r_g, phi_2D, theta_inc, a)
        z_kerr[ISCO_mask] .= 0.0
    else
        z_kerr = zeros(size(R_2D))
    end
    
    # Solid angle element
    dOmega = dA_2D .* cos(theta_inc)
    
    # Time delay from disk geometry (light travel time)
    # τ = (sqrt(R² + H²) + H*cos(i) - R*cos(φ)*sin(i)) / c
    tau_2D = (sqrt.(R_2D.^2 .+ Height^2) .+ Height .* cos(theta_inc) .- 
              R_2D .* cos.(phi_2D) .* sin(theta_inc)) ./ c_light
    tau_2D = tau_2D ./ seconds_per_day  # Convert to days
    tau_2D = tau_2D .* (1 + z)  # Cosmological time dilation
    tau_2D = tau_2D .- minimum(tau_2D)  # Shift to start at zero
    
    # Temperature profile
    coeff = 3.0 * c_light^2 / (8π * σ_sb * r_g) * (M_sun / r_g) * (M_dot / M_sun)
    
    if GR
        x = sqrt.(max.(R_2D ./ r_g, 1e-25))
        x0 = sqrt(R_in / r_g)
        
        x1 = 2 * cos(acos(a)/3 - π/3)
        x2 = 2 * cos(acos(a)/3 + π/3)
        x3 = -2 * cos(acos(a)/3)
        
        denom = max.(x.^7 .- 3 .* x.^5 .+ 2 .* a .* x.^4, 1e-25)
        
        T4_visc = coeff ./ denom .* (
            x .- x0 .- (3/2) * a .* log.(max.(x ./ x0, 1e-25)) .-
            3 * (x1 - a)^2 / (x1 * (x1 - x2) * (x1 - x3)) .* log.(max.((x .- x1) ./ (x0 - x1), 1e-25)) .-
            3 * (x2 - a)^2 / (x2 * (x2 - x1) * (x2 - x3)) .* log.(max.((x .- x2) ./ (x0 - x2), 1e-25)) .-
            3 * (x3 - a)^2 / (x3 * (x3 - x1) * (x3 - x2)) .* log.(max.((x .- x3) ./ (x0 - x3), 1e-25))
        )
    else
        T4_visc = coeff .* (1.0 .- sqrt.(R_in ./ max.(R_2D, 1e-25))) .* (r_g ./ max.(R_2D, 1e-25)).^3
    end
    T4_visc[ISCO_mask] .= 0.0
    
    # Power normalization
    valid = .!ISCO_mask
    if any(valid)
        power_norm = sum(T4_visc[valid] .* (R_2D[valid] ./ r_g)) / 
                     sum(T4_visc[valid] .* (R_2D[valid] ./ r_g) .* (R_2D[valid] ./ r_g).^s)
        T4_visc .= power_norm .* (max.(R_2D ./ r_g, 1e-25)).^s .* T4_visc
    end
    T4_visc[ISCO_mask] .= 0.0
    
    # Lamppost term
    T4_lamp = eta_x_f_col .* coeff .* (4/3) .* eps .* ((R_2D ./ r_g).^2 .+ eps^2).^(-3/2)
    T4_lamp[ISCO_mask] .= 0.0
    
    # Total temperature
    T0 = (T4_visc .+ T4_lamp).^0.25
    
    # Temperature response ratio (lamppost fraction)
    Ratio_T4 = T4_lamp ./ (T4_visc .+ T4_lamp .+ 1e-25)
    Ratio_T4[ISCO_mask] .= 0.0
    
    # Initialize output transfer function
    Ψ = zeros(n_tau, n_λ)
    
    # Loop over wavelengths
    for (i_λ, λ_m_i) in enumerate(λ_m)
        # Dimensionless frequency ratio
        xi0 = h_planck * c_light / (k_B * λ_m_i) ./ (T0 .+ 1e-25)
        xi0[ISCO_mask] .= 0.0
        
        # dB/dT - temperature derivative of Planck function (response to heating)
        # Includes GR beaming correction in sinh term
        dB_dT = (2 * h_planck * c_light / λ_m_i) ./ (λ_m_i^2 .* (T0 .+ 1e-25)) .* xi0 ./ 
                (2 .* sinh.(clamp.(xi0 ./ 2 .* (1.0 .+ z_kerr), -85.0, 85.0))).^2
        dB_dT[ISCO_mask] .= 0.0
        
        # Flux response weight — absolute, NOT normalized per band. The total
        # per-band response Σ dB0_nu·dΩ carries the physical inter-band TF
        # amplitude ratio; dividing it out here (the pre-2026-07-11 behavior)
        # flattened every band's integral to 1 and made the final
        # reference-band normalization a no-op. See
        # ../RUBIN_CRITICAL_NORMALIZATION_FIX.md.
        dB0_nu = dB_dT .* T0 ./ 4 .* Ratio_T4
        Weight = dB0_nu .* dOmega

        # Mask outside disk radius
        Weight[R_2D .> Nsrc/2 * pix_scale] .= 0.0
        
        # Bin weighted time delays into transfer function histogram
        for (ix, iy) in Iterators.product(1:Nsrc, 1:Nsrc)
            if Weight[ix, iy] > 0 && !ISCO_mask[ix, iy]
                τ_val = tau_2D[ix, iy]
                bin_idx = Int(floor(τ_val / dt_tau)) + 1
                if 1 <= bin_idx <= n_tau
                    Ψ[bin_idx, i_λ] += Weight[ix, iy]
                end
            end
        end
    end
    
    # Reference-band normalization: divide all bands by the u-band (column 1)
    # sum. The u band sums to 1.0 while other bands keep their physical response
    # amplitude ratios (typically larger integrals for broader red-band TFs).
    # The additive fractional-flux forward model uses this same normalization.
    ref_total = sum(Ψ[:, 1])
    if ref_total > 0
        Ψ ./= ref_total
    end

    return τ, Ψ
end

"""
    mean_time_delay(τ, Ψ) -> τ_mean

Compute the mean time delay for each wavelength from the transfer function.

# Arguments
- `τ::Vector{Float64}`: Time delay array [days]
- `Ψ::Matrix{Float64}`: Transfer function [n_τ × n_λ]

# Returns
- `τ_mean::Vector{Float64}`: Mean time delay for each wavelength [days]
"""
function mean_time_delay(τ::AbstractVector, Ψ::AbstractMatrix)
    n_λ = size(Ψ, 2)
    τ_mean = zeros(n_λ)
    for i in 1:n_λ
        # Normalize per band so the mean is correct for reference-band-normalized
        # TFs (band sums ≠ 1) as well as unit-sum kernels.
        total = sum(Ψ[:, i])
        τ_mean[i] = total > 0 ? sum(τ .* Ψ[:, i]) / total : 0.0
    end
    return τ_mean
end

"""
    generate_ad_training_samples(n_samples::Int;
                                 λ_array=[3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
                                 kernel_num_days=200.0,
                                 kernel_resolution=0.5,
                                 Nsrc=500,
                                 param_ranges=Dict())

Generate training samples of accretion disk transfer functions with randomized parameters.

# Arguments
- `n_samples::Int`: Number of samples to generate
- `λ_array::Vector{Float64}`: Wavelengths [Angstrom]
- `kernel_num_days::Float64`: Maximum time delay [days]
- `kernel_resolution::Float64`: Time resolution [days]
- `Nsrc::Union{Int, Function}`: Spatial grid resolution - either a fixed Int or a function(params::AccretionDiskParams) -> Int
- `param_ranges::Dict`: Override parameter ranges

# Default parameter ranges
- log_mass: [6, 10]
- log_eddington_ratio: [-2, 0]
- spin: [-0.99, 0.99]
- inclination: [5, 85] degrees
- height: [2, 50] r_g
- beta: [0.5, 1.0]
- redshift: [0, 3]
- f_lamp: [0.001, 0.1]

# Returns
- `Ψ_samples::Array{Float64, 3}`: Transfer functions [n_τ × n_λ × n_samples]
- `params_samples::Vector{AccretionDiskParams}`: Parameter values for each sample
- `τ::Vector{Float64}`: Time delay array [days]
"""
function generate_ad_training_samples(n_samples::Int;
                                      λ_array::Vector{Float64}=[3000.0, 4000.0, 5000.0, 6000.0, 7000.0],
                                      kernel_num_days::Float64=200.0,
                                      kernel_resolution::Float64=0.5,
                                      Nsrc::Union{Int, Function}=500,
                                      param_ranges::Dict=Dict())
    
    # Default parameter ranges
    ranges = Dict(
        :log_mass => (6.0, 10.0),
        :log_eddington_ratio => (-2.0, 0.0),
        :spin => (-0.99, 0.99),
        :inclination => (5.0, 85.0),
        :height => (2.0, 50.0),
        :beta => (0.5, 1.0),
        :redshift => (0.0, 3.0),
        :f_lamp => (0.001, 0.1)
    )
    
    # Override with user-specified ranges
    merge!(ranges, param_ranges)
    
    # Sample function
    sample_param(key) = ranges[key][1] + rand() * (ranges[key][2] - ranges[key][1])
    
    # Initialize output arrays
    n_tau = Int(floor(kernel_num_days / kernel_resolution))
    Ψ_samples = zeros(n_tau, length(λ_array), n_samples)
    params_samples = Vector{AccretionDiskParams}(undef, n_samples)
    τ = nothing
    
    println("Generating $n_samples accretion disk transfer function samples...")
    
    for i in 1:n_samples
        if i % 10 == 0 || i == 1
            print("\r  Sample $i / $n_samples")
        end
        
        # Generate random parameters
        params = AccretionDiskParams(
            log_mass = sample_param(:log_mass),
            log_eddington_ratio = sample_param(:log_eddington_ratio),
            spin = sample_param(:spin),
            inclination = sample_param(:inclination),
            height = sample_param(:height),
            beta = sample_param(:beta),
            redshift = sample_param(:redshift),
            f_lamp = sample_param(:f_lamp)
        )
        
        try
            # Determine Nsrc - either fixed value or computed from function
            nsrc_value = Nsrc isa Function ? Nsrc(params) : Nsrc
            
            # Generate transfer function
            τ_i, Ψ_i = generate_transfer_function(params, λ_array;
                                                   kernel_num_days=kernel_num_days,
                                                   kernel_resolution=kernel_resolution,
                                                   Nsrc=nsrc_value,
                                                   GR=true)
            
            Ψ_samples[:, :, i] = Ψ_i
            params_samples[i] = params
            τ = τ_i
        catch e
            @warn "Failed to generate sample $i: $e"
            # Use zero transfer function for failed samples
            params_samples[i] = params
        end
    end
    println("\nDone!")
    
    return Ψ_samples, params_samples, τ
end

"""
    convolve_with_driving(C::Vector{Float64}, Ψ::Matrix{Float64}) -> L

Convolve a driving light curve with the transfer function to produce reprocessed light curves.

# Arguments
- `C::Vector{Float64}`: Driving (X-ray) light curve
- `Ψ::Matrix{Float64}`: Transfer function [n_τ × n_λ]

# Returns
- `L::Matrix{Float64}`: Reprocessed light curves [n_t × n_λ]
"""
function convolve_with_driving(C::Vector{Float64}, Ψ::Matrix{Float64})
    n_t = length(C)
    n_λ = size(Ψ, 2)
    n_τ = size(Ψ, 1)
    
    L = zeros(n_t, n_λ)
    
    for i_λ in 1:n_λ
        # Perform convolution and truncate to original length
        conv_result = DSP.conv(C, Ψ[:, i_λ])
        L[:, i_λ] = conv_result[1:n_t]
    end
    
    return L
end

# ============================================================================
# BLR Contamination Functions
# ============================================================================

# ----------------------------------------------------------------------------
# Korista & Goad 2019 diffuse-BLR continuum fraction curve
# ----------------------------------------------------------------------------
# Loaded once at module init from DCBLR/KoristaGoad2019DCBLRFluxFraction_extracted.csv
# Column 1: rest-frame wavelength [Å], 1000–10000
# Column 2: diffuse fraction F_BLR / F_total at that wavelength
#
# We clamp out-of-range queries to the table boundaries (Flat() + explicit
# clamp). The training pipeline caps redshift so this never matters in
# practice (REDSHIFT_MAX = 2.6 keeps observer u-band rest-frame ≥ 1019 Å),
# but the clamp prevents crashes if the cap is ever lifted.
const _DCBLR_CSV_PATH = joinpath(@__DIR__, "../../DCBLR/KoristaGoad2019DCBLRFluxFraction_extracted.csv")

const KORISTA_GOAD_2019_CURVE = let
    raw = readdlm(_DCBLR_CSV_PATH, ',', skipstart=1)
    λ = Float64.(raw[:, 1])
    f = Float64.(raw[:, 2])
    # The CSV preserves two physical discontinuities (Balmer @ 3647 Å, Paschen
    # @ 8221 Å) as duplicate wavelengths. Interpolations.jl requires strictly
    # increasing x, so nudge each duplicate up by 0.01 Å to preserve the jump.
    for i in 2:length(λ)
        if λ[i] <= λ[i-1]
            λ[i] = λ[i-1] + 0.01
        end
    end
    linear_interpolation(λ, f, extrapolation_bc=Flat())
end

@inline dcblr_fraction(λ_rest::Float64) =
    KORISTA_GOAD_2019_CURVE(clamp(λ_rest, 1000.0, 10000.0))

"""
    BLRContaminationParams

Parameters for BLR (Broad Line Region) contamination model.
Based on the BroadLineRegions.jl package implementation.

# Fields
- `model_type::Symbol`: Type of BLR model (:disk_wind or :clouds)
- `inclination::Float64`: Viewing inclination angle [degrees]
- `r_mean::Float64`: Mean radius of BLR [r_s units]
- `mass_factor::Float64`: Mass scaling factor relative to 10^8 M_sun

## DiskWind-specific parameters:
- `r_factor::Float64`: Radius factor (rMax/rMin ratio)
- `f1, f2, f3, f4::Float64`: Velocity component fractions
- `S_alpha::Float64`: Power-law source function slope

## Cloud-specific parameters:
- `n_clouds::Int64`: Number of clouds
- `theta_o::Float64`: Opening angle [degrees]
- `theta_e::Float64`: Escape/elliptical angle [degrees]
- `beta::Float64`: Radial distribution shape parameter
- `F_min::Float64`: Minimum radius fraction
- `kappa::Float64`: Angular momentum parameter
- `xi::Float64`: Back-side cloud fraction
- `gamma::Float64`: Disk concentration parameter
- `f_ellipse::Float64`: Elliptical orbit fraction
- `f_flow::Float64`: Inflow fraction

## Chromatic contamination amplitude:
- `blr_amplitude::Float64`: Random amplitude A ∈ [0, 1] that scales the
  Korista & Goad 2019 diffuse-BLR fraction curve. Per-band weights
  computed as f_b = clamp(A * KG19(λ_obs[b]/(1+z)) * exp(σ*ε_b), 0, 1).
- `blr_fractions::Vector{Float64}`: Realized per-band f_b vector (after
  jitter and clamp), populated by `BLR_contaminate`. Empty until then.
"""
@kwdef struct BLRContaminationParams
    model_type::Symbol = :disk_wind           # :disk_wind or :clouds
    inclination::Float64 = 30.0               # degrees
    r_mean::Float64 = 1000.0                  # r_s units (μ for clouds)
    mass_factor::Float64 = 1.0                # relative to 10^8 M_sun
    blr_amplitude::Float64 = 0.3              # K&G19 curve scale A ∈ [0, 1]
    blr_fractions::Vector{Float64} = Float64[] # realized per-band f_b
    redshift::Float64 = 0.0                   # cosmological redshift (for time dilation)
    # DiskWind parameters
    r_factor::Float64 = 10.0                  # rFac
    f1::Float64 = 0.25                        # radial velocity component
    f2::Float64 = 0.25                        # azimuthal velocity component  
    f3::Float64 = 0.25                        # polar velocity component
    f4::Float64 = 0.25                        # turbulent component
    S_alpha::Float64 = 1.0                    # power-law source function
    # Cloud parameters
    n_clouds::Int64 = 1_000_000                 # number of clouds
    theta_o::Float64 = 45.0                   # opening angle [degrees]
    theta_e::Float64 = 45.0                   # escape/elliptical angle [degrees]
    beta::Float64 = 1.0                       # radial distribution shape
    F_min::Float64 = 0.5                      # minimum radius fraction
    kappa::Float64 = 0.0                      # angular momentum parameter
    xi::Float64 = 0.5                         # back-side cloud fraction
    gamma::Float64 = 1.0                      # disk concentration
    f_ellipse::Float64 = 0.5                  # elliptical orbit fraction
    f_flow::Float64 = 0.5                     # inflow fraction
    sigma_rho_r::Float64 = 0.3                # radial velocity dispersion
    sigma_rho_c::Float64 = 0.3                # circular velocity dispersion
    sigma_theta_r::Float64 = 0.3              # radial angle dispersion
    sigma_theta_c::Float64 = 0.3              # circular angle dispersion
    sigma_turb::Float64 = 0.3                 # turbulent dispersion
end

"""
    generate_random_BLR_params(ad_params::AccretionDiskParams;
                               model_type::Symbol=:random,
                               rng::AbstractRNG=Random.GLOBAL_RNG) -> BLRContaminationParams

Generate random BLR parameters that are physically consistent with the AD parameters.
The BLR radius is scaled to produce delays at longer times than the AD.

# Arguments
- `ad_params::AccretionDiskParams`: The accretion disk parameters to base BLR on
- `model_type::Symbol`: `:disk_wind`, `:clouds`, or `:random` (randomly choose)
- `rng::AbstractRNG`: RNG for ALL parameter draws. Pass an explicit, seeded RNG:
  the default global RNG is never seeded by the generation pipelines, which makes
  BLR samples non-reproducible.

# Returns
- `BLRContaminationParams`: Randomly generated BLR parameters
"""
function generate_random_BLR_params(ad_params::AccretionDiskParams;
                                    model_type::Symbol=:random,
                                    rng::AbstractRNG=Random.GLOBAL_RNG)
    # Choose model type randomly if not specified
    if model_type == :random
        model_type = rand(rng, [:disk_wind, :clouds])
    end
    
    # Mass factor determines physical scaling
    mass_factor = 10^(ad_params.log_mass - 8.0)  # relative to 10^8 M_sun
    
    # BLR physical radius scales as R_BLR ~ sqrt(L) ~ sqrt(M) (R-L relation)
    # But r_s ~ M, so r_mean in r_s units scales as R_BLR/r_s ~ sqrt(M)/M = 1/sqrt(M)
    # For 10^8 M_sun: base r_mean of 1000-2500 r_s → 11-28 light-days (reasonable BLR)
    # Scale with 1/sqrt(mass_factor) to maintain physical BLR delays across masses
    base_r_mean = rand(rng, Uniform(1000.0, 2500.0))
    r_mean = base_r_mean / sqrt(mass_factor)
    
    # Inclination should be similar to AD (correlated viewing geometry)
    # Use σ=5° to keep inclinations "roughly the same" as AD
    blr_inclination = ad_params.inclination + rand(rng, Normal(0, 5))
    blr_inclination = clamp(blr_inclination, 5.0, 85.0)
    
    # BLR amplitude: random scale factor on the K&G19 curve, A ∈ [0, 1].
    # Per-band fractions f_b = A * KG19(λ_rest_b) are computed inside
    # BLR_contaminate, which has access to the wavelength array.
    blr_amplitude = rand(rng, Uniform(0.0, 1.0))

    if model_type == :disk_wind
        return BLRContaminationParams(
            model_type = :disk_wind,
            inclination = blr_inclination,
            r_mean = r_mean,
            # Limit r_factor to 2-20 to prevent inner BLR edge from overlapping with AD delays
            # (r_factor=100 would put inner radius at r_mean/10, causing early BLR response)
            r_factor = rand(rng, Uniform(2.0, 20.0)),
            mass_factor = mass_factor,
            redshift = ad_params.redshift,
            f1 = rand(rng, Uniform(0.0, 1.0)),
            f2 = rand(rng, Uniform(0.0, 1.0)),
            f3 = rand(rng, Uniform(0.0, 1.0)),
            f4 = rand(rng, Uniform(0.0, 1.0)),
            S_alpha = rand(rng, Uniform(0.0, 2.0)),
            blr_amplitude = blr_amplitude
        )
    else  # :clouds
        return BLRContaminationParams(
            model_type = :clouds,
            inclination = blr_inclination,
            r_mean = r_mean,
            mass_factor = mass_factor,
            redshift = ad_params.redshift,
            n_clouds = rand(rng, [50_000, 100_000, 200_000]),
            theta_o = rand(rng, Uniform(10.0, 80.0)),
            theta_e = rand(rng, Uniform(0.0, 90.0)),
            beta = rand(rng, Uniform(0.5, 2.5)),
            # Increase F_min minimum from 0.1 to 0.4 to prevent clouds at very small radii
            # (F_min=0.1 would allow clouds at 10% of r_mean, overlapping with AD response)
            F_min = rand(rng, Uniform(0.4, 0.9)),
            kappa = rand(rng, Uniform(-0.5, 0.5)),
            xi = rand(rng, Uniform(0.0, 1.0)),
            gamma = rand(rng, Uniform(0.5, 3.0)),
            f_ellipse = rand(rng, Uniform(0.0, 1.0)),
            f_flow = rand(rng, Uniform(0.0, 1.0)),
            sigma_rho_r = rand(rng, Uniform(0.1, 1.0)),
            sigma_rho_c = rand(rng, Uniform(0.1, 1.0)),
            sigma_theta_r = rand(rng, Uniform(0.1, 1.0)),
            sigma_theta_c = rand(rng, Uniform(0.1, 1.0)),
            sigma_turb = rand(rng, Uniform(0.1, 1.0)),
            blr_amplitude = blr_amplitude
        )
    end
end

"""
    generate_BLR_transfer_function(blr_params::BLRContaminationParams, 
                                   τ_array::Vector{Float64};
                                   rng::AbstractRNG=Random.GLOBAL_RNG) -> Vector{Float64}

Generate a 1D BLR transfer function Ψ_BLR(τ) for the given parameters and time delays.
Uses the BroadLineRegions.jl package to create either a DiskWind or Cloud model.

# Arguments
- `blr_params::BLRContaminationParams`: BLR parameters
- `τ_array::Vector{Float64}`: Time delay array [days]
- `rng::AbstractRNG`: RNG for the *gas* realization. The `:clouds` model draws
  per-cloud positions/rotations (and turbulent velocities) from this RNG, so two
  calls with identical parameters but different RNG state give different Ψ_BLR.
  Pass a freshly seeded `MersenneTwister` for reproducibility. Do **not** pass
  `rng=:philox` down to `BLR.cloudModel`: that is a different generator and would
  change the realized gas distribution. The `:disk_wind` model is deterministic
  (no random draws), so `rng` is unused there.

# Returns
- `Ψ_BLR::Vector{Float64}`: BLR transfer function at each delay (normalized)
"""
function generate_BLR_transfer_function(blr_params::BLRContaminationParams,
                                        τ_array::Vector{Float64};
                                        rng::AbstractRNG=Random.GLOBAL_RNG)
    # Physical constants for unit conversion
    M_ref = 1e8 * M_sun  # Reference mass: 10^8 M_sun in kg
    M = M_ref * blr_params.mass_factor
    r_s = 2.0 * G_grav * M / c_light^2  # Schwarzschild radius [m]
    r_s_day = r_s / c_light / seconds_per_day  # r_s in light-days
    
    # τ_array is in observer-frame days. Convert to rest-frame before r_s conversion.
    # This applies the same (1+z) time dilation as the AD transfer function.
    z = blr_params.redshift
    τ_rest = τ_array ./ (1 + z)  # Convert observer-frame to rest-frame
    
    # Convert rest-frame τ to r_s units for BroadLineRegions
    τ_rs = τ_rest ./ r_s_day
    Δτ = length(τ_rs) > 1 ? τ_rs[2] - τ_rs[1] : 1.0
    τ_edges = vcat([max(τ_rs[1] - Δτ/2, 0.0)], τ_rs .+ Δτ/2)
    
    # Ensure edges are non-negative
    τ_edges = max.(τ_edges, 0.0)
    
    if blr_params.model_type == :disk_wind
        try
            # Create DiskWind model following genDiskWindSamples pattern.
            # This branch is fully deterministic — the DiskWindModel constructor makes
            # no random draws — so `rng` is intentionally unused here.
            m = BLR.DiskWindModel(
                blr_params.r_mean,
                blr_params.r_factor,
                blr_params.S_alpha,
                blr_params.inclination * π / 180.0;  # Convert to radians
                nr = 1024,
                nϕ = 512,
                scale = :log,
                f1 = blr_params.f1,
                f2 = blr_params.f2,
                f3 = blr_params.f3,
                f4 = blr_params.f4,
                I = BLR.DiskWindIntensity,  # Add intensity function (matches fakeDataGen.jl)
                τ = 5.0,
                reflect = false
            )
            
            Ψ_BLR = BLR.getΨt(m, τ_edges)
            
            # Handle any NaN or Inf values
            Ψ_BLR[isnan.(Ψ_BLR)] .= 0.0
            Ψ_BLR[isinf.(Ψ_BLR)] .= 0.0
            
            # Normalize to sum=1 (proper probability distribution)
            total = sum(Ψ_BLR)
            if total > 0
                Ψ_BLR ./= total
            end
            
            return Ψ_BLR
        catch e
            @warn "DiskWind model failed: $e, using Gaussian fallback"
            return _gaussian_blr_fallback(τ_array, blr_params)
        end
        
    else  # :clouds
        try
            # Create Cloud model following genCloudSamples pattern.
            # The cloud gas realization (per-cloud ϕ₀, θ, rotation, turbulence) is
            # drawn from `rng`; without passing it these came from the unseeded
            # task-local global RNG and were irreproducible. Keep this on the plain
            # AbstractRNG (legacy) path — `rng=:philox` is a different generator and
            # would change the physics, not just the reproducibility.
            m = BLR.cloudModel(
                blr_params.n_clouds;
                rng = rng,
                I = BLR.cloudIntensity,
                v = BLR.vCloudTurbulentEllipticalFlow,
                i = blr_params.inclination * π / 180.0,
                θₒ = blr_params.theta_o * π / 180.0,
                β = blr_params.beta,
                F = blr_params.F_min,
                μ = blr_params.r_mean,
                κ = blr_params.kappa,
                ξ = blr_params.xi,
                γ = blr_params.gamma,
                fEllipse = blr_params.f_ellipse,
                fFlow = blr_params.f_flow,
                θₑ = blr_params.theta_e * π / 180.0,
                σρᵣ = blr_params.sigma_rho_r,
                σρc = blr_params.sigma_rho_c,
                σΘᵣ = blr_params.sigma_theta_r,
                σΘc = blr_params.sigma_theta_c,
                σₜ = blr_params.sigma_turb,
                τ = 0.0
            )
            
            Ψ_BLR = BLR.getΨt(m, τ_edges)
            
            # Handle any NaN or Inf values
            Ψ_BLR[isnan.(Ψ_BLR)] .= 0.0
            Ψ_BLR[isinf.(Ψ_BLR)] .= 0.0
            
            # Normalize to sum=1 (proper probability distribution)
            total = sum(Ψ_BLR)
            if total > 0
                Ψ_BLR ./= total
            end
            
            return Ψ_BLR
        catch e
            @warn "Cloud model failed: $e, using Gaussian fallback"
            return _gaussian_blr_fallback(τ_array, blr_params)
        end
    end
end

"""
    _gaussian_blr_fallback(τ_array::Vector{Float64}, blr_params::BLRContaminationParams)

Generate a simple Gaussian transfer function as fallback when BLR model fails.
The Gaussian is centered at a delay corresponding to the mean BLR radius.
"""
function _gaussian_blr_fallback(τ_array::Vector{Float64}, blr_params::BLRContaminationParams)
    # Estimate mean delay from BLR radius
    M_ref = 1e8 * M_sun
    M = M_ref * blr_params.mass_factor
    r_s = 2.0 * G_grav * M / c_light^2
    r_s_day = r_s / c_light / seconds_per_day
    
    # Mean delay in rest-frame days, then apply (1+z) for observer frame
    z = blr_params.redshift
    τ_mean_rest = blr_params.r_mean * r_s_day  # Rest-frame delay [days]
    τ_mean = τ_mean_rest * (1 + z)  # Observer-frame delay [days]
    τ_width = τ_mean * 0.3  # Width ~30% of mean
    
    Ψ = exp.(-0.5 .* ((τ_array .- τ_mean) ./ max(τ_width, 0.1)).^2)
    
    # Normalize to sum=1 (proper probability distribution)
    total = sum(Ψ)
    if total > 0
        Ψ ./= total
    end
    
    return Ψ
end

"""
    BLR_contaminate(τ_AD::Vector{Float64}, Ψ_AD::Matrix{Float64},
                    ad_params::AccretionDiskParams;
                    λ_array::Vector{Float64},
                    blr_params::Union{BLRContaminationParams, Nothing}=nothing,
                    model_type::Symbol=:random,
                    jitter_sigma::Float64=0.05,
                    rng::AbstractRNG=Random.GLOBAL_RNG,
                    params_rng::Union{Nothing,AbstractRNG}=nothing,
                    kernel_rng::Union{Nothing,AbstractRNG}=nothing)
        -> (Ψ_contaminated::Matrix{Float64}, blr_params::BLRContaminationParams)

Add chromatic BLR contamination to an accretion disk transfer function.

The BLR transfer function shape (1D, generated by BroadLineRegions.jl) is the
same for all wavelengths, but its **relative contribution** varies per band
following the Korista & Goad (2019) diffuse-BLR continuum-fraction curve.
For each observer-frame wavelength `λ_obs[b]` we evaluate

    f_b = clamp(A * KG19(λ_obs[b] / (1+z)) * exp(σ * ε_b), 0, 1)

where `A = blr_params.blr_amplitude` ∈ [0, 1] is a per-TF random scale,
`σ = jitter_sigma` adds small per-band log-normal scatter to discourage
the CNN from memorizing the literal K&G19 shape, and `ε_b ~ N(0, 1)`.

The blended unit-area shape mixture is

    Ψ_shape[:, b] = (1 - f_b) * Ψ_AD_norm[:, b] + f_b * Ψ_BLR_norm

This return value does not carry the physical inter-band areas. Forward-model
callers must rebuild the amplitude-bearing combined response with
`T_b = A_b / (1-f_b)`, scale each shape by `T_b`, and apply one u-band anchor.

# Arguments
- `τ_AD::Vector{Float64}`: Time delay array from AD transfer function [days]
- `Ψ_AD::Matrix{Float64}`: AD transfer function [n_τ × n_λ]
- `ad_params::AccretionDiskParams`: AD parameters used to generate Ψ_AD
- `λ_array::Vector{Float64}`: Observer-frame wavelengths [Å], length n_λ
- `blr_params::Union{BLRContaminationParams, Nothing}`: BLR parameters (if nothing, randomly generated)
- `model_type::Symbol`: BLR model type if generating random params (:disk_wind, :clouds, :random)
- `jitter_sigma::Float64`: Per-band log-normal jitter on f_b (default 0.05)
- `rng::AbstractRNG`: RNG for the per-band chromatic jitter draws (6 `randn` calls)
- `params_rng::Union{Nothing,AbstractRNG}`: separate RNG used *only* for the
  `generate_random_BLR_params` draws. Defaults to `nothing`, i.e. reuse `rng`.
- `kernel_rng::Union{Nothing,AbstractRNG}`: separate RNG used *only* for the
  `generate_BLR_transfer_function` gas realization (`:clouds` cloud positions).
  Defaults to `nothing`, i.e. reuse `rng`. Callers that also store a diagnostic
  `Ψ_BLR` from their own `generate_BLR_transfer_function` call MUST pass a fresh
  `MersenneTwister(seed)` here and another `MersenneTwister(seed)` with the *same*
  seed there, otherwise the stored kernel is a different cloud realization than
  the one baked into the light curves.

# Why two RNGs
The ~21 BLR parameter draws should come from a *keyed* side RNG derived from
`(seed, sample_idx, :blr_params)`, not from the caller's sequential per-sample
stream: adding or removing a parameter draw would otherwise shift every
subsequent draw in that sample (driving lightcurve, cadence, noise, ...) and
desynchronize the whole dataset. The 6 jitter draws deliberately stay on the
caller's `rng` so that the existing draw order — and therefore all previously
generated data — is preserved bit-for-bit.

# Returns
- `Ψ_contaminated::Matrix{Float64}`: Combined AD + BLR unit-area shape mixture;
  not directly suitable for the amplitude-bearing forward model
- `blr_params::BLRContaminationParams`: BLR params with `blr_fractions` populated with the realized per-band f_b

# Physics caveat
K&G19 give the **DC** fraction `F_BLR/F_total(λ)`, not a responsivity-weighted
fraction. The diffuse-continuum responsivity η = d log F_BLR / d log F_cont
is typically <1, so face-value K&G slightly over-weights the *variable* BLR.
This is absorbed into the random amplitude `A`.

# Example
```julia
λ = [3671.0, 4827.0, 6223.0, 7546.0, 8691.0, 9712.0]  # LSST ugrizy
τ, Ψ_AD = generate_transfer_function(ad_params, λ)
Ψ_contam, blr_params = BLR_contaminate(τ, Ψ_AD, ad_params; λ_array=λ)
@assert length(blr_params.blr_fractions) == 6
```
"""
function BLR_contaminate(τ_AD::Vector{Float64}, Ψ_AD::Matrix{Float64},
                         ad_params::AccretionDiskParams;
                         λ_array::Vector{Float64},
                         blr_params::Union{BLRContaminationParams, Nothing}=nothing,
                         model_type::Symbol=:random,
                         jitter_sigma::Float64=0.05,
                         rng::AbstractRNG=Random.GLOBAL_RNG,
                         params_rng::Union{Nothing,AbstractRNG}=nothing,
                         kernel_rng::Union{Nothing,AbstractRNG}=nothing)

    # Generate random BLR parameters if not provided.
    # Parameter draws use `params_rng` when supplied (a keyed per-sample side RNG),
    # leaving the caller's `rng` stream untouched; see "Why two RNGs" above.
    if isnothing(blr_params)
        blr_params = generate_random_BLR_params(ad_params; model_type=model_type,
                                                rng=something(params_rng, rng))
    end

    # Generate BLR transfer function (1D - same for all wavelengths).
    # The gas realization uses `kernel_rng` when supplied so that a caller storing a
    # diagnostic Ψ_BLR can reproduce *this* realization exactly (see `kernel_rng` doc).
    Ψ_BLR_1D = generate_BLR_transfer_function(blr_params, τ_AD;
                                              rng=something(kernel_rng, rng))

    # Get dimensions
    n_τ = size(Ψ_AD, 1)
    n_λ = size(Ψ_AD, 2)
    @assert length(λ_array) == n_λ "λ_array length ($(length(λ_array))) must match Ψ_AD column count ($n_λ)"

    # Ensure Ψ_BLR has correct length (may differ due to edge handling)
    if length(Ψ_BLR_1D) != n_τ
        old_indices = range(1, length(Ψ_BLR_1D), length=length(Ψ_BLR_1D))
        new_indices = range(1, length(Ψ_BLR_1D), length=n_τ)
        itp = linear_interpolation(old_indices, Ψ_BLR_1D, extrapolation_bc=0.0)
        Ψ_BLR_1D = itp.(new_indices)
    end

    # Per-band normalize Ψ_AD (PDF form for proper probability weighting)
    Ψ_AD_norm = copy(Ψ_AD)
    for i_λ in 1:n_λ
        total = sum(Ψ_AD_norm[:, i_λ])
        if total > 0
            Ψ_AD_norm[:, i_λ] ./= total
        end
    end

    total_blr = sum(Ψ_BLR_1D)
    Ψ_BLR_norm = total_blr > 0 ? Ψ_BLR_1D ./ total_blr : Ψ_BLR_1D

    # Compute chromatic per-band BLR fraction f_b from K&G19, then blend.
    A = blr_params.blr_amplitude
    z = blr_params.redshift
    blr_fractions = Vector{Float64}(undef, n_λ)
    Ψ_contaminated = zeros(n_τ, n_λ)

    for i_λ in 1:n_λ
        λ_rest = λ_array[i_λ] / (1 + z)
        f_raw  = A * dcblr_fraction(λ_rest)
        f_b    = clamp(f_raw * exp(jitter_sigma * randn(rng)), 0.0, 1.0)
        blr_fractions[i_λ] = f_b

        Ψ_contaminated[:, i_λ] = (1.0 - f_b) .* Ψ_AD_norm[:, i_λ] .+ f_b .* Ψ_BLR_norm
    end

    # Rebuild blr_params with the realized per-band fractions stored on it
    # (struct is immutable, so we construct a new one with the same fields).
    blr_params = BLRContaminationParams(
        model_type    = blr_params.model_type,
        inclination   = blr_params.inclination,
        r_mean        = blr_params.r_mean,
        mass_factor   = blr_params.mass_factor,
        blr_amplitude = blr_params.blr_amplitude,
        blr_fractions = blr_fractions,
        redshift      = blr_params.redshift,
        r_factor      = blr_params.r_factor,
        f1            = blr_params.f1,
        f2            = blr_params.f2,
        f3            = blr_params.f3,
        f4            = blr_params.f4,
        S_alpha       = blr_params.S_alpha,
        n_clouds      = blr_params.n_clouds,
        theta_o       = blr_params.theta_o,
        theta_e       = blr_params.theta_e,
        beta          = blr_params.beta,
        F_min         = blr_params.F_min,
        kappa         = blr_params.kappa,
        xi            = blr_params.xi,
        gamma         = blr_params.gamma,
        f_ellipse     = blr_params.f_ellipse,
        f_flow        = blr_params.f_flow,
        sigma_rho_r   = blr_params.sigma_rho_r,
        sigma_rho_c   = blr_params.sigma_rho_c,
        sigma_theta_r = blr_params.sigma_theta_r,
        sigma_theta_c = blr_params.sigma_theta_c,
        sigma_turb    = blr_params.sigma_turb,
    )

    return Ψ_contaminated, blr_params
end

end # module

# ================================
# Standalone usage (not in module)
# ================================

# Quick test function
function test_ad_transfer()
   # using .ADtransfer
    
    # Create test parameters
    params = AccretionDiskParams(
        log_mass = 8.0,
        log_eddington_ratio = -1.0,
        spin = 0.5,
        inclination = 30.0,
        height = 10.0,
        beta = 0.75,
        redshift = 0.5,
        f_lamp = 0.01
    )
    
    # Test wavelengths (optical bands approximately)
    λ_array = [3500.0, 4700.0, 6200.0, 7500.0, 9000.0]  # u, g, r, i, z roughly
    
    println("Testing Novikov-Thorne accretion disk transfer function...")
    println("Parameters:")
    println("  log(M/M_sun) = $(params.log_mass)")
    println("  log(L/L_Edd/η) = $(params.log_eddington_ratio)")
    println("  spin a = $(params.spin)")
    println("  inclination = $(params.inclination)°")
    println("  corona height = $(params.height) r_g")
    println("  β = $(params.beta)")
    println("  z = $(params.redshift)")
    println("  f_lamp = $(params.f_lamp)")
    println()
    
    # Generate transfer function
    @time τ, Ψ = generate_transfer_function(params, λ_array;
                                             kernel_num_days=100.0,
                                             kernel_resolution=0.2,
                                             Nsrc=500,
                                             GR=true)
    
    # Compute mean time delays
    τ_mean = mean_time_delay(τ, Ψ)
    
    println("\nMean time delays:")
    for (i, λ) in enumerate(λ_array)
        println("  λ = $(λ) Å: τ_mean = $(round(τ_mean[i], digits=2)) days")
    end
    
    return τ, Ψ, τ_mean
end
