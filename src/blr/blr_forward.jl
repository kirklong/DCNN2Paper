module BLRForward

using DSP
using Distributions
using JLD2
using Random
using Statistics

using ..BLRCommon
using ..BLRCampaigns
using ..BLRTransferFunctions

include(joinpath(@__DIR__, "../shared/driving.jl"))

export generate_driver, convolve_response, render_line_flux, sample_at_epochs,
       generate_observation, crossing_schedule, physical_split,
       replica_regimes, observation_count, observation_id_start,
       read_tf_pool, write_crossed_dataset, write_crossed_parts,
       merge_crossed_parts

const KAPPA_LOG10_SIGMA = 0.3
const KAPPA_BOUNDS = (0.25, 4.0)

function _sample_kappa(rng)
    return clamp(10.0^(KAPPA_LOG10_SIGMA * randn(rng)), KAPPA_BOUNDS...)
end

"""Generate a two-sided padded, mean-zero fractional-flux AGN driver."""
function generate_driver(rng::AbstractRNG; g::BLRGrid=PAPER_GRID,
                         pad_days::Real=300.0, future_pad_days::Real=0.0)
    pad_days >= 0 || error("pad_days must be nonnegative")
    future_pad_days >= 0 || error("future_pad_days must be nonnegative")
    pad_points = ceil(Int, pad_days / g.dt)
    future_pad_points = ceil(Int, future_pad_days / g.dt)
    n_points = g.nT + pad_points + future_pad_points
    log_mass = rand(rng, Uniform(6.5, 9.0))
    mass = 10.0^log_mass
    absolute_mag = estimate_Mi_from_MBH(mass)

    if rand(rng) < 0.5
        tau = clamp(macleod2010_tau(mass, absolute_mag, 4000.0) *
                    10.0^(0.2 * randn(rng)), 10.0, 2_000.0)
        sf_inf = clamp(macleod2010_SF_inf(mass, absolute_mag, 4000.0) *
                       10.0^(0.15 * randn(rng)), 0.03, 0.6)
        _, mag = generate_drw_lightcurve(n_points, g.dt, tau;
                                         mean_mag=0.0, std_mag=sf_inf / sqrt(2),
                                         extra_time_factor=2, rng=rng)
        params = (psd_type="drw", log_mass=log_mass, tau=tau, sf_inf=sf_inf)
    else
        _, log_nu_b, _ = break_frequency_from_mass(log_mass; M_i=absolute_mag)
        log_nu_b = clamp(log_nu_b + 0.2 * randn(rng), -4.0, -1.5)
        alpha_low = 1.0
        alpha_high = 2.0 + rand(rng)
        std_mag = rand(rng, Uniform(0.05, 0.30))
        _, mag = generate_broken_powerlaw_lightcurve(
            n_points, g.dt, alpha_low, alpha_high, 10.0^log_nu_b;
            mean_mag=0.0, std_mag=std_mag, extra_time_factor=2, rng=rng,
        )
        params = (psd_type="broken_powerlaw", log_mass=log_mass,
                  log_nu_b=log_nu_b, alpha_low=alpha_low,
                  alpha_high=alpha_high, std_mag=std_mag)
    end

    relative_flux = 10.0 .^ (-0.4 .* Float64.(mag))
    delta = relative_flux ./ mean(relative_flux) .- 1.0
    grid_range = pad_points+1:pad_points+g.nT
    return (delta_full=delta, delta_grid=delta[grid_range],
            pad_points=pad_points, future_pad_points=future_pad_points,
            params=params)
end

"""
Convolve a two-sided padded fractional driver with a `(velocity, lag)` response.

The signed convention is `line(t) = integral Psi(tau) driver(t - tau) d tau`:
positive delays use the leading driver pad and negative delays use the trailing pad.
"""
function convolve_response(delta_full::AbstractVector, psi_response::AbstractMatrix,
                           pad_points::Int; g::BLRGrid=PAPER_GRID,
                           tau_native=nothing)
    size(psi_response, 1) == N_V || error("Expected $N_V response rows")
    pad_points >= 0 || error("pad_points must be nonnegative")
    tau = isnothing(tau_native) ?
        collect(range(0.0; step=g.dt, length=size(psi_response, 2))) :
        Float64.(tau_native)
    length(tau) == size(psi_response, 2) || error("Response/lag-grid mismatch")
    all(diff(tau) .> 0) || error("Response lag grid must be increasing")
    length(tau) == 1 || isapprox(tau[2] - tau[1], g.dt; atol=1e-10) ||
        error("Response lag spacing must match the driver spacing")
    lag_offset = tau[1] / g.dt
    isapprox(lag_offset, round(lag_offset); atol=1e-10) ||
        error("First response lag must lie on the driver grid")
    first_lag_step = round(Int, lag_offset)
    future_points = max(0, -first_lag_step)
    length(delta_full) >= g.nT + pad_points + future_points ||
        error("Driver is too short for the requested negative-lag support")
    raw = zeros(Float64, g.nT, N_V)
    first_index = pad_points + 1 - first_lag_step
    last_index = pad_points + g.nT
    last_index -= first_lag_step
    for v in 1:N_V
        full = DSP.conv(Float64.(delta_full), Float64.(view(psi_response, v, :)))
        raw[:, v] .= full[first_index:last_index] .* g.dt
    end
    return raw
end

"""
Add the response to the normalized mean profile using one shared positivity cap. Returns
`(flux, kappa_requested, kappa_final, positivity_limited)`.
"""
function render_line_flux(raw_response::AbstractMatrix, mean_profile::AbstractVector,
                          kappa_requested::Real; floor_fraction::Real=0.05)
    size(raw_response, 2) == N_V || error("Expected $N_V velocity channels")
    length(mean_profile) == N_V || error("Mean-profile length mismatch")
    minimum(mean_profile) >= 0 || error("Mean profile must be non-negative")
    cap = Inf
    for v in 1:N_V, t in axes(raw_response, 1)
        raw_response[t, v] < 0 || continue
        local_cap = (1 - floor_fraction) * mean_profile[v] / (-raw_response[t, v])
        cap = min(cap, local_cap)
    end
    kappa_final = min(Float64(kappa_requested), cap)
    flux = reshape(Float64.(mean_profile), 1, :) .+ kappa_final .* raw_response
    floor = floor_fraction .* reshape(Float64.(mean_profile), 1, :)
    minimum(flux .- floor) >= -1e-10 || error("Shared positivity cap failed")
    return (flux=flux, kappa_requested=Float64(kappa_requested),
            kappa_final=kappa_final,
            positivity_limited=kappa_final < Float64(kappa_requested) - 1e-12)
end

function sample_at_epochs(series::AbstractVector, epochs::AbstractVector;
                          g::BLRGrid=PAPER_GRID)
    return vec(sample_at_epochs(reshape(series, :, 1), epochs; g=g))
end

function sample_at_epochs(series::AbstractMatrix, epochs::AbstractVector;
                          g::BLRGrid=PAPER_GRID)
    size(series, 1) == g.nT || error("Series length does not match grid")
    sampled = zeros(Float64, length(epochs), size(series, 2))
    for (e, epoch) in enumerate(epochs)
        position = Float64(epoch) / g.dt + 1
        left = clamp(floor(Int, position), 1, g.nT)
        right = clamp(left + 1, 1, g.nT)
        fraction = clamp(position - left, 0.0, 1.0)
        sampled[e, :] .= (1 - fraction) .* series[left, :] .+
                         fraction .* series[right, :]
    end
    return sampled
end

function generate_observation(tf, tf_id::Int, observation_id::Int, regime::Symbol,
                              seed::Int; g::BLRGrid=PAPER_GRID)
    rng = MersenneTwister(seed + observation_id * 1_000_003 + tf_id * 10_007)
    campaign = simulate_campaign(rng, regime, tf.tau99)
    driver = generate_driver(
        rng; g=g, pad_days=max(0.0, maximum(tf.tau_native)),
        future_pad_days=max(0.0, -minimum(tf.tau_native)))
    raw = convolve_response(
        driver.delta_full, tf.psi_response, driver.pad_points;
        g=g, tau_native=tf.tau_native)
    rendered = render_line_flux(raw, tf.mean_profile, _sample_kappa(rng))

    true_line = sample_at_epochs(rendered.flux, campaign.spec_epochs; g=g)
    true_continuum_grid = 1.0 .+ driver.delta_grid
    minimum(true_continuum_grid) > 0 || error("Fractional driver produced non-positive continuum")
    true_continuum = sample_at_epochs(true_continuum_grid, campaign.cont_epochs; g=g)
    line_observed = apply_line_errors(rng, true_line, tf.mean_profile, campaign)
    continuum_observed = apply_continuum_errors(rng, true_continuum, campaign)
    estimated_profile = estimate_mean_profile(line_observed.flux, line_observed.sigma)

    return (
        observation_id=observation_id,
        tf_id=tf_id,
        family=tf.family,
        subtype=String(get(tf.params, :subtype, tf.family)),
        negative_mass_fraction=Float64(get(tf.params, :negative_mass_fraction, 0.0)),
        has_negative_lag=Bool(get(tf.params, :has_negative_lag, false)),
        tf_params=tf.params,
        tier=tf.tier,
        regime=regime,
        tau99=tf.tau99,
        mass_fraction=tf.mass_fraction,
        psi_target=tf.psi_target,
        psi_response=tf.psi_response,
        tau_native=tf.tau_native,
        true_mean_profile=tf.mean_profile,
        estimated_mean_profile=Float32.(estimated_profile),
        baseline_days=campaign.baseline_days,
        campaign=campaign,
        driver_grid=Float32.(driver.delta_grid),
        driver_params=driver.params,
        spec_epochs=campaign.spec_epochs,
        spec_flux=Float32.(line_observed.flux),
        spec_sigma=Float32.(line_observed.sigma),
        spec_flux_noiseless=Float32.(true_line),
        spec_calibration_draws=Float32.(line_observed.calibration_draws),
        cont_epochs=campaign.cont_epochs,
        cont_flux=Float32.(continuum_observed.flux),
        cont_sigma=Float32.(continuum_observed.sigma),
        cont_flux_noiseless=Float32.(true_continuum),
        kappa_requested=rendered.kappa_requested,
        kappa_final=rendered.kappa_final,
        positivity_limited=rendered.positivity_limited,
    )
end

function replica_regimes(tier::Symbol)
    tier == :short && return (:dense_daily, :dense_daily, :dense_daily, :dense_daily,
                              :seasonal_weekly, :seasonal_weekly)
    tier == :long && return (:seasonal_weekly, :seasonal_weekly,
                             :seasonal_weekly, :seasonal_weekly)
    error("Unknown TF tier $tier")
end

observation_count(n_maps::Int, n_short::Int) = 6n_short + 4(n_maps - n_short)

function observation_id_start(tf_id::Int, n_short::Int)
    tf_id >= 1 || error("tf_id must be positive")
    return tf_id <= n_short ? 6(tf_id - 1) + 1 :
           6n_short + 4(tf_id - n_short - 1) + 1
end

function crossing_schedule(tf_draws)
    schedule = NamedTuple[]
    for (tf_id, tf) in enumerate(tf_draws)
        regimes = replica_regimes(tf.tier)
        first_id = isempty(schedule) ? 1 : schedule[end].observation_id + 1
        for (realization, regime) in enumerate(regimes)
            observation_id = first_id + realization - 1
            push!(schedule, (observation_id=observation_id, tf_id=tf_id,
                             realization=realization, regime=regime))
        end
    end
    return schedule
end

function physical_split(tf_draws; seed::Int=42, train_fraction::Float64=0.70,
                        validation_fraction::Float64=0.15)
    split = fill(:test, length(tf_draws))
    groups = Dict{Tuple{Symbol,Symbol,Symbol,Bool},Vector{Int}}()
    for (i, tf) in enumerate(tf_draws)
        subtype = if hasproperty(tf, :parametric_subtype)
            Symbol(tf.parametric_subtype)
        elseif hasproperty(tf, :params)
            Symbol(get(tf.params, :subtype, tf.family))
        else
            Symbol(tf.family)
        end
        negative = if hasproperty(tf, :negative_lag)
            Bool(tf.negative_lag)
        elseif hasproperty(tf, :params)
            Bool(get(tf.params, :has_negative_lag, false))
        else
            false
        end
        push!(get!(groups, (tf.family, tf.tier, subtype, negative), Int[]), i)
    end
    rng = MersenneTwister(seed + 99)
    # Dict iteration order is not an artifact contract. Sorting the strata makes
    # the seeded split identical across fresh Julia processes and cluster workers.
    for key in sort(collect(keys(groups)); by=string)
        ids = groups[key]
        shuffle!(rng, ids)
        n = length(ids)
        n_train = floor(Int, train_fraction * n)
        n_validation = floor(Int, validation_fraction * n)
        split[ids[1:n_train]] .= :train
        split[ids[n_train+1:n_train+n_validation]] .= :validation
    end
    return split
end

function read_tf_pool(path::AbstractString, ids::AbstractVector{<:Integer})
    return jldopen(path, "r") do f
        n_maps = Int(f["n_maps"])
        normalized = Int.(ids)
        all(id -> 1 <= id <= n_maps, normalized) ||
            error("Requested TF IDs must lie in 1:$n_maps")
        [(
            psi_target=Float32.(f["tf_pool/$i/psi_target"]),
            psi_response=Float32.(f["tf_pool/$i/psi_response"]),
            mean_profile=Float32.(f["tf_pool/$i/mean_profile"]),
            tau_native=Float64.(f["tf_pool/$i/tau_native"]),
            family=Symbol(f["tf_pool/$i/family"]),
            tier=Symbol(f["tf_pool/$i/tier"]),
            tau99=Float64(f["tf_pool/$i/tau99"]),
            mass_fraction=Float64(f["tf_pool/$i/mass_fraction"]),
            params=f["tf_pool/$i/params"],
        ) for i in normalized]
    end
end

function read_tf_pool(path::AbstractString)
    n_maps = jldopen(path, "r") do f
        Int(f["n_maps"])
    end
    return read_tf_pool(path, collect(1:n_maps))
end

function _write_observation(path, observation, split_name; contract=nothing)
    partial = path * ".partial.$(getpid())"
    jldopen(partial, "w") do f
        for key in keys(observation)
            f[String(key)] = getproperty(observation, key)
        end
        f["split"] = String(split_name)
        if !isnothing(contract)
            for key in keys(contract)
                f["contract/$(String(key))"] = getproperty(contract, key)
            end
        end
    end
    mv(partial, path; force=true)
    return path
end

function _validate_tf_split(tf_draws, tf_split)
    length(tf_split) == length(tf_draws) ||
        error("Physical split has $(length(tf_split)) entries for $(length(tf_draws)) maps")
    normalized = Symbol.(tf_split)
    allowed = (:train, :validation, :test)
    all(in(allowed), normalized) ||
        error("Crossed-dataset split entries must be train, validation, or test")
    return normalized
end

function _validate_tf_split_count(n_tf::Int, tf_split)
    length(tf_split) == n_tf ||
        error("Physical split has $(length(tf_split)) entries for $n_tf maps")
    normalized = Symbol.(tf_split)
    all(in((:train, :validation, :test)), normalized) ||
        error("Crossed-dataset split entries must be train, validation, or test")
    return normalized
end

function _pool_contract(path::AbstractString)
    return jldopen(path, "r") do f
        (n_maps=Int(f["n_maps"]), n_short=Int(f["n_short"]),
         pool_seed=Int(f["seed"]))
    end
end

function _observation_contract(pool_path::AbstractString, pool_sha256::AbstractString,
                               pool, seed::Int, g::BLRGrid)
    return (schema_version="blr_observation_part_v2", seed=seed,
            n_maps=pool.n_maps, n_short=pool.n_short, pool_seed=pool.pool_seed,
            pool_path=abspath(pool_path), pool_sha256=String(pool_sha256),
            nT=g.nT, dt=g.dt, nT_out=g.nT_out, dt_out=g.dt_out,
            nT_neg=g.nT_neg)
end

function _validate_observation_part(path::AbstractString, observation_id::Int,
                                    tf_id::Int, split_name::Symbol, contract)
    jldopen(path, "r") do f
        Int(f["observation_id"]) == observation_id ||
            error("Observation part $path has the wrong global observation ID")
        Int(f["tf_id"]) == tf_id || error("Observation part $path has the wrong TF ID")
        Symbol(f["split"]) == split_name || error("Observation part $path has the wrong split")
        for key in keys(contract)
            storage_key = "contract/$(String(key))"
            haskey(f, storage_key) ||
                error("Observation part $path predates the resumable part contract")
            f[storage_key] == getproperty(contract, key) ||
                error("Observation part $path has incompatible $key metadata")
        end
    end
    return true
end

"""Generate all cadence/noise replicas for a deterministic subset of global TF IDs."""
function write_crossed_parts(outpath::AbstractString, pool_path::AbstractString,
                             tf_ids::AbstractVector{<:Integer}, tf_split;
                             seed::Int=42, g::BLRGrid=PAPER_GRID,
                             pool_sha256::AbstractString="")
    pool = _pool_contract(pool_path)
    split = _validate_tf_split_count(pool.n_maps, tf_split)
    ids = Int.(tf_ids)
    length(unique(ids)) == length(ids) || error("Observation shard contains duplicate TF IDs")
    all(id -> 1 <= id <= pool.n_maps, ids) ||
        error("Observation shard TF IDs must lie in 1:$(pool.n_maps)")
    contract = _observation_contract(pool_path, pool_sha256, pool, seed, g)
    part_dir = outpath * ".parts"
    mkpath(part_dir)
    draws = read_tf_pool(pool_path, ids)
    for (tf_id, tf) in zip(ids, draws)
        expected_tier = tf_id <= pool.n_short ? :short : :long
        tf.tier == expected_tier || error("Pool tier/order mismatch at TF $tf_id")
        first_id = observation_id_start(tf_id, pool.n_short)
        for (offset, regime) in enumerate(replica_regimes(tf.tier))
            observation_id = first_id + offset - 1
            part = joinpath(part_dir, "obs_$(lpad(observation_id, 6, '0')).jld2")
            if isfile(part)
                _validate_observation_part(part, observation_id, tf_id,
                                           split[tf_id], contract)
                continue
            end
            observation = generate_observation(tf, tf_id, observation_id, regime,
                                               seed; g=g)
            _write_observation(part, observation, split[tf_id]; contract=contract)
        end
    end
    return outpath
end

function _validate_crossed_header(outpath::AbstractString, contract, n_observations::Int)
    jldopen(outpath, "r") do f
        String(f["schema_version"]) == "blr_crossed_compact_v2" ||
            error("Crossed dataset $outpath has an incompatible schema")
        Int(f["n_observations"]) == n_observations ||
            error("Crossed dataset $outpath has the wrong observation count")
        for key in keys(contract)
            f["contract/$(String(key))"] == getproperty(contract, key) ||
                error("Crossed dataset $outpath has incompatible $key metadata")
        end
    end
    return true
end

"""Verify every expected observation part and merge in global observation-ID order."""
function merge_crossed_parts(outpath::AbstractString, pool_path::AbstractString,
                             tf_split; seed::Int=42, g::BLRGrid=PAPER_GRID,
                             pool_sha256::AbstractString="")
    pool = _pool_contract(pool_path)
    split = _validate_tf_split_count(pool.n_maps, tf_split)
    contract = _observation_contract(pool_path, pool_sha256, pool, seed, g)
    n_observations = observation_count(pool.n_maps, pool.n_short)
    if isfile(outpath)
        _validate_crossed_header(outpath, contract, n_observations)
        return outpath
    end
    part_dir = outpath * ".parts"
    expected = [joinpath(part_dir, "obs_$(lpad(i, 6, '0')).jld2")
                for i in 1:n_observations]
    missing = findall(path -> !isfile(path), expected)
    isempty(missing) || error("Refusing incomplete observation merge: $(length(missing)) parts missing; first global ID $(first(missing))")
    for tf_id in 1:pool.n_maps
        first_id = observation_id_start(tf_id, pool.n_short)
        for offset in eachindex(replica_regimes(tf_id <= pool.n_short ? :short : :long))
            observation_id = first_id + offset - 1
            _validate_observation_part(expected[observation_id], observation_id,
                                       tf_id, split[tf_id], contract)
        end
    end

    partial = outpath * ".partial"
    rm(partial; force=true)
    jldopen(partial, "w") do f
        f["schema_version"] = "blr_crossed_compact_v2"
        f["seed"] = seed
        f["n_tf"] = pool.n_maps
        f["n_observations"] = n_observations
        f["time_grid"] = time_grid(g)
        f["lag_grid"] = lag_grid(g)
        f["velocity_grid"] = velocity_grid()
        f["tf_split"] = String.(split)
        for key in keys(contract)
            f["contract/$(String(key))"] = getproperty(contract, key)
        end
        for observation_id in 1:n_observations
            jldopen(expected[observation_id], "r") do pf
                prefix = "observations/$observation_id"
                for key in keys(pf)
                    key == "contract" && continue
                    f["$prefix/$key"] = pf[key]
                end
            end
        end
    end
    mv(partial, outpath; force=true)
    return outpath
end

function write_crossed_dataset(outpath::AbstractString, tf_draws;
                               seed::Int=42, g::BLRGrid=PAPER_GRID,
                               tf_split=nothing)
    schedule = crossing_schedule(tf_draws)
    split = isnothing(tf_split) ? physical_split(tf_draws; seed=seed) :
            _validate_tf_split(tf_draws, tf_split)
    part_dir = outpath * ".parts"
    mkpath(part_dir)
    for item in schedule
        part = joinpath(part_dir, "obs_$(lpad(item.observation_id, 6, '0')).jld2")
        isfile(part) && continue
        observation = generate_observation(tf_draws[item.tf_id], item.tf_id,
                                           item.observation_id, item.regime, seed; g=g)
        _write_observation(part, observation, split[item.tf_id])
    end

    jldopen(outpath, "w") do f
        f["schema_version"] = "blr_crossed_compact_v1"
        f["seed"] = seed
        f["n_tf"] = length(tf_draws)
        f["n_observations"] = length(schedule)
        f["time_grid"] = time_grid(g)
        f["lag_grid"] = lag_grid(g)
        f["velocity_grid"] = velocity_grid()
        f["tf_split"] = String.(split)
        for item in schedule
            part = joinpath(part_dir, "obs_$(lpad(item.observation_id, 6, '0')).jld2")
            jldopen(part, "r") do pf
                prefix = "observations/$(item.observation_id)"
                for key in keys(pf)
                    f["$prefix/$key"] = pf[key]
                end
            end
        end
    end
    return outpath
end

end # module
