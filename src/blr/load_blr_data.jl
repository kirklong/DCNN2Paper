module BLRData

using HDF5
using JLD2
using Random
using SHA
using Statistics

using ..BLRCommon
using ..BLRCampaigns

export source_sha256, observation_to_tensors, build_tensor_cache,
       cache_metadata, split_indices, load_batch, each_blr_batch,
       ResidentBLRSplit, ResidentBLRData, load_resident_blr_data,
       audit_tensor_sample, audit_blr_cache

"""One cache split held in CPU memory for reuse across epochs and ensemble members."""
struct ResidentBLRSplit
    X::Array{Float32,3}
    Y_tf::Array{Float32,3}
    Y_drv::Array{Float32,3}
    source_indices::Vector{Int}
end

"""
Training and validation tensors resident in CPU memory.

The held-out test split is deliberately represented only by its cache indices: production
training must not spend roughly 17 GiB of host RAM on tensors it is not allowed to inspect.
"""
struct ResidentBLRData
    train::ResidentBLRSplit
    validation::ResidentBLRSplit
    test_indices::Vector{Int}
end

source_sha256(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

function _weighted_mean_spectrum(flux, sigma)
    mean_spectrum = zeros(Float64, size(flux, 2))
    for v in axes(flux, 2)
        weights = @. 1 / max(Float64(sigma[:, v])^2, eps(Float64))
        mean_spectrum[v] = sum(weights .* Float64.(flux[:, v])) / sum(weights)
    end
    mean_spectrum .= max.(mean_spectrum, eps(Float64))
    return mean_spectrum
end

function _weighted_mean(flux, sigma)
    weights = @. 1 / max(Float64(sigma)^2, eps(Float64))
    return sum(weights .* Float64.(flux)) / sum(weights)
end

function _target_on_output_grid(psi_native, tau_native; g::BLRGrid=PAPER_GRID)
    out = zeros(Float32, N_V, g.nT_out)
    tau_out = lag_grid(g)
    for (j, tau) in enumerate(tau_out)
        tau < first(tau_native) && continue
        tau > last(tau_native) && continue
        position = (tau - first(tau_native)) / (tau_native[2] - tau_native[1]) + 1
        left = clamp(floor(Int, position), 1, length(tau_native))
        right = clamp(left + 1, 1, length(tau_native))
        fraction = position - left
        out[:, j] .= (1 - fraction) .* psi_native[:, left] .+
                     fraction .* psi_native[:, right]
    end
    normalize_psi!(out)
    return psi_vt_to_timechan(out)
end

function observation_to_tensors(observation; g::BLRGrid=PAPER_GRID)
    spec_flux = Float64.(observation.spec_flux)
    spec_sigma = Float64.(observation.spec_sigma)
    mean_spectrum = _weighted_mean_spectrum(spec_flux, spec_sigma)
    integrated_mean = sum(mean_spectrum)
    estimated_profile = mean_spectrum ./ integrated_mean
    centered_line = (spec_flux .- reshape(mean_spectrum, 1, :)) ./ integrated_mean
    normalized_line_sigma = spec_sigma ./ integrated_mean
    line_grid, line_sigma_grid, spec_mask = grid_observations(
        observation.spec_epochs, centered_line, normalized_line_sigma,
        observation.baseline_days; g=g, interpolate_short=true,
    )

    cont_flux = Float64.(observation.cont_flux)
    cont_sigma = Float64.(observation.cont_sigma)
    continuum_mean = _weighted_mean(cont_flux, cont_sigma)
    centered_cont = cont_flux ./ continuum_mean .- 1
    normalized_cont_sigma = cont_sigma ./ continuum_mean
    cont_grid, cont_sigma_grid, cont_mask = grid_observations(
        observation.cont_epochs, centered_cont, normalized_cont_sigma,
        observation.baseline_days; g=g, interpolate_short=true,
    )

    window = campaign_window_mask(observation.baseline_days, g)
    x = assemble_input_channels(line_grid, line_sigma_grid, spec_mask,
                                cont_grid, cont_sigma_grid, cont_mask,
                                window, estimated_profile)
    y_tf = _target_on_output_grid(Float32.(observation.psi_target),
                                  Float64.(observation.tau_native); g=g)
    driver = Float32.(observation.driver_grid)
    valid = window .== 1
    driver .-= mean(driver[valid])
    driver[.!valid] .= 0
    y_drv = hcat(driver, window)
    return (X=x, Y_tf=y_tf, Y_drv=Float32.(y_drv))
end

function _read_observation(f, i)
    prefix = "observations/$i"
    names = (
        :spec_flux, :spec_sigma, :spec_epochs, :cont_flux, :cont_sigma, :cont_epochs,
        :baseline_days, :psi_target, :tau_native, :driver_grid, :tf_id, :family,
        :tier, :regime, :split, :campaign,
    )
    values = map(names) do name
        f["$prefix/$(String(name))"]
    end
    base = NamedTuple{names}(Tuple(values))
    subtype = haskey(f, "$prefix/subtype") ? f["$prefix/subtype"] : String(base.family)
    negative_mass_fraction = haskey(f, "$prefix/negative_mass_fraction") ?
        Float64(f["$prefix/negative_mass_fraction"]) : 0.0
    has_negative_lag = haskey(f, "$prefix/has_negative_lag") ?
        Bool(f["$prefix/has_negative_lag"]) : false
    return merge(base, (; subtype, negative_mass_fraction, has_negative_lag))
end

function _family_code(value)
    name = Symbol(value)
    name == :parametric && return UInt8(1)
    name == :diskwind && return UInt8(2)
    name == :cloud && return UInt8(3)
    name == :hybrid && return UInt8(4)
    error("Unknown TF family '$value'")
end

const _SUBTYPE_CODES = Dict(
    :ridge=>UInt8(1), :parametric=>UInt8(1),
    :gaussian_ellipse=>UInt8(2),
    :exponential_ellipse=>UInt8(3), :separable_exponential=>UInt8(4),
    :gaussian_blobs=>UInt8(5), :diskwind=>UInt8(6), :cloud=>UInt8(7),
    :hybrid=>UInt8(8))

function _subtype_code(value)
    name = Symbol(value)
    haskey(_SUBTYPE_CODES, name) || error("Unknown TF subtype '$value'")
    return _SUBTYPE_CODES[name]
end
_tier_code(value) = value == :short ? UInt8(1) : UInt8(2)
_regime_code(value) = value == :dense_daily ? UInt8(1) : UInt8(2)
function _split_code(value)
    name = Symbol(value)
    name == :unused && return UInt8(0)
    name == :train && return UInt8(1)
    name == :validation && return UInt8(2)
    name == :test && return UInt8(3)
    error("Unknown physical split '$value'")
end

function _validate_tf_split_override(source, tf_split_override)
    isnothing(tf_split_override) && return nothing
    n_tf = Int(source["n_tf"])
    length(tf_split_override) == n_tf ||
        error("Split override has $(length(tf_split_override)) entries for $n_tf maps")
    normalized = Symbol.(tf_split_override)
    all(in((:unused, :train, :validation, :test)), normalized) ||
        error("Split override entries must be unused, train, validation, or test")
    return normalized
end

_split_digest(split) = bytes2hex(SHA.sha256(join(String.(split), '\n')))

function build_tensor_cache(source_path::AbstractString, cache_path::AbstractString;
                            g::BLRGrid=PAPER_GRID, deflate::Int=3,
                            tf_split_override=nothing)
    source_hash = source_sha256(source_path)
    jldopen(source_path, "r") do source
        split_override = _validate_tf_split_override(source, tf_split_override)
        n = Int(source["n_observations"])
        h5open(cache_path, "w") do cache
            xset = create_dataset(cache, "X", Float32, (g.nT, N_INPUT, n);
                                  chunk=(g.nT, N_INPUT, 1), deflate=deflate)
            yset = create_dataset(cache, "Y_tf", Float32, (g.nT_out, N_V, n);
                                  chunk=(g.nT_out, N_V, 1), deflate=deflate)
            dset = create_dataset(cache, "Y_drv", Float32, (g.nT, 2, n);
                                  chunk=(g.nT, 2, 1), deflate=deflate)
            tf_ids = zeros(Int32, n)
            family_codes = zeros(UInt8, n)
            subtype_codes = zeros(UInt8, n)
            negative_mass_fractions = zeros(Float32, n)
            # HDF5 requires a strided buffer; `falses(n)` is a packed BitVector.
            negative_lag_flags = zeros(UInt8, n)
            tier_codes = zeros(UInt8, n)
            regime_codes = zeros(UInt8, n)
            split_codes = zeros(UInt8, n)
            baselines = zeros(Float32, n)
            line_snr = zeros(Float32, n)

            for i in 1:n
                observation = _read_observation(source, i)
                tensors = observation_to_tensors(observation; g=g)
                xset[:, :, i] = tensors.X
                yset[:, :, i] = tensors.Y_tf
                dset[:, :, i] = tensors.Y_drv
                tf_ids[i] = observation.tf_id
                family_codes[i] = _family_code(Symbol(observation.family))
                subtype_codes[i] = _subtype_code(Symbol(observation.subtype))
                negative_mass_fractions[i] = observation.negative_mass_fraction
                negative_lag_flags[i] = UInt8(observation.has_negative_lag)
                tier_codes[i] = _tier_code(Symbol(observation.tier))
                regime_codes[i] = _regime_code(Symbol(observation.regime))
                split_name = isnothing(split_override) ? Symbol(observation.split) :
                             split_override[observation.tf_id]
                split_codes[i] = _split_code(split_name)
                baselines[i] = observation.baseline_days
                line_snr[i] = observation.campaign.line_core_snr
            end
            cache["tf_id"] = tf_ids
            cache["family_code"] = family_codes
            cache["subtype_code"] = subtype_codes
            cache["negative_mass_fraction"] = negative_mass_fractions
            cache["has_negative_lag"] = negative_lag_flags
            cache["tier_code"] = tier_codes
            cache["regime_code"] = regime_codes
            cache["split_code"] = split_codes
            cache["baseline_days"] = baselines
            cache["line_core_snr"] = line_snr
            attrs(cache)["schema_version"] = "blr_tensor_cache_v2"
            attrs(cache)["source_path"] = abspath(source_path)
            attrs(cache)["source_sha256"] = source_hash
            attrs(cache)["nT"] = g.nT
            attrs(cache)["n_input"] = N_INPUT
            attrs(cache)["nT_out"] = g.nT_out
            attrs(cache)["n_velocity"] = N_V
            attrs(cache)["split_policy"] = isnothing(split_override) ? "source" : "tf_override"
            if !isnothing(split_override)
                attrs(cache)["tf_split_sha256"] = _split_digest(split_override)
            end
        end
    end
    return cache_path
end

function cache_metadata(cache_path::AbstractString; verify_source::Bool=true)
    return h5open(cache_path, "r") do f
        source_path = String(attrs(f)["source_path"])
        source_hash = String(attrs(f)["source_sha256"])
        if verify_source
            isfile(source_path) || error("Cache source does not exist: $source_path")
            source_sha256(source_path) == source_hash || error("Cache source hash mismatch")
        end
        return (
            schema_version=String(attrs(f)["schema_version"]),
            source_path=source_path,
            source_sha256=source_hash,
            n_observations=size(f["X"], 3),
            nT=Int(attrs(f)["nT"]),
            n_input=Int(attrs(f)["n_input"]),
            nT_out=Int(attrs(f)["nT_out"]),
        )
    end
end

function split_indices(cache_path::AbstractString, split::Symbol)
    code = split == :unused ? UInt8(0) : split == :train ? UInt8(1) :
           split == :validation ? UInt8(2) : split == :test ? UInt8(3) :
           error("Unknown split $split")
    return h5open(cache_path, "r") do f
        findall(==(code), read(f["split_code"]))
    end
end

function load_batch(cache_path::AbstractString, indices::AbstractVector{<:Integer})
    isempty(indices) && error("Cannot load an empty batch")
    return h5open(cache_path, "r") do f
        x = Array{Float32}(undef, size(f["X"], 1), size(f["X"], 2), length(indices))
        y = Array{Float32}(undef, size(f["Y_tf"], 1), size(f["Y_tf"], 2), length(indices))
        d = Array{Float32}(undef, size(f["Y_drv"], 1), size(f["Y_drv"], 2), length(indices))
        for (j, i) in enumerate(indices)
            x[:, :, j] = f["X"][:, :, i]
            y[:, :, j] = f["Y_tf"][:, :, i]
            d[:, :, j] = f["Y_drv"][:, :, i]
        end
        return (x, y, d)
    end
end

function _allocate_resident_split(f, source_indices::Vector{Int})
    n = length(source_indices)
    return ResidentBLRSplit(
        Array{Float32}(undef, size(f["X"], 1), size(f["X"], 2), n),
        Array{Float32}(undef, size(f["Y_tf"], 1), size(f["Y_tf"], 2), n),
        Array{Float32}(undef, size(f["Y_drv"], 1), size(f["Y_drv"], 2), n),
        source_indices,
    )
end

"""
Load the training and validation cache splits once, keeping the HDF5 file open throughout.

Arrays are allocated directly at their final split sizes so the production run never
materializes a second full-cache copy. The 100k signed-hybrid design holds about 189 GiB of
train/validation tensors; the held-out test tensors remain on disk. Rows are visited in
source order, keeping the compressed one-sample chunks sequential during this one-time load.
"""
function load_resident_blr_data(cache_path::AbstractString)
    return h5open(cache_path, "r") do f
        split_codes = read(f["split_code"])
        train_indices = findall(==(UInt8(1)), split_codes)
        validation_indices = findall(==(UInt8(2)), split_codes)
        test_indices = findall(==(UInt8(3)), split_codes)

        train = _allocate_resident_split(f, train_indices)
        validation = _allocate_resident_split(f, validation_indices)
        train_position = zeros(Int, length(split_codes))
        validation_position = zeros(Int, length(split_codes))
        train_position[train_indices] .= eachindex(train_indices)
        validation_position[validation_indices] .= eachindex(validation_indices)

        println("Loading BLR train/validation tensors into CPU memory once ...")
        flush(stdout)
        for source_index in eachindex(split_codes)
            destination = if split_codes[source_index] == UInt8(1)
                train
            elseif split_codes[source_index] == UInt8(2)
                validation
            else
                continue
            end
            destination_index = split_codes[source_index] == UInt8(1) ?
                train_position[source_index] : validation_position[source_index]
            destination.X[:, :, destination_index] = f["X"][:, :, source_index]
            destination.Y_tf[:, :, destination_index] = f["Y_tf"][:, :, source_index]
            destination.Y_drv[:, :, destination_index] = f["Y_drv"][:, :, source_index]
        end
        resident_gib = (sizeof(train.X) + sizeof(train.Y_tf) + sizeof(train.Y_drv) +
                        sizeof(validation.X) + sizeof(validation.Y_tf) +
                        sizeof(validation.Y_drv)) / 2.0^30
        println("BLR tensors resident: train=$(length(train_indices)), " *
                "validation=$(length(validation_indices)), " *
                "test-on-disk=$(length(test_indices)), " *
                "host=$(round(resident_gib; digits=2)) GiB")
        flush(stdout)
        return ResidentBLRData(train, validation, test_indices)
    end
end

function each_blr_batch(split::ResidentBLRSplit;
                        batch_size::Int=8, shuffle::Bool=false, seed::Int=42)
    batch_size > 0 || error("batch_size must be positive")
    indices = collect(axes(split.X, 3))
    shuffle && Random.shuffle!(MersenneTwister(seed), indices)
    return ((split.X[:, :, batch_indices], split.Y_tf[:, :, batch_indices],
             split.Y_drv[:, :, batch_indices])
            for i in 1:batch_size:length(indices)
            for batch_indices in (indices[i:min(i + batch_size - 1, end)],))
end

function each_blr_batch(cache_path::AbstractString, split::Symbol;
                        batch_size::Int=8, shuffle::Bool=false, seed::Int=42)
    indices = split_indices(cache_path, split)
    shuffle && Random.shuffle!(MersenneTwister(seed), indices)
    return (load_batch(cache_path, indices[i:min(i + batch_size - 1, end)])
            for i in 1:batch_size:length(indices))
end

function audit_tensor_sample(x, y_tf, y_drv; atol::Real=1e-5)
    validate_input_contract(x; atol=atol)
    size(y_tf) == (PAPER_GRID.nT_out, N_V) || error("Y_tf shape mismatch")
    size(y_drv) == (PAPER_GRID.nT, 2) || error("Y_drv shape mismatch")
    all(isfinite, y_tf) && all(isfinite, y_drv) || error("Targets contain non-finite values")
    isapprox(sum(y_tf), Y_SCALE; rtol=2e-5) || error("Target is not globally normalized")
    channel_mass = vec(sum(y_tf; dims=1))
    std(channel_mass) / max(mean(channel_mass), eps()) > 1e-3 ||
        error("Target appears independently normalized by velocity channel")
    window = view(x, :, WINDOW_MASK_CH)
    y_drv[:, 2] == window || error("Driving validity does not match campaign window")
    maximum(abs, y_drv[window .== 0, 1]; init=0.0) <= atol ||
        error("Driving target is non-zero after the campaign baseline")
    return true
end

function audit_blr_cache(cache_path::AbstractString; verify_source::Bool=true,
                         metric_splits=(:train, :validation, :test))
    metadata = cache_metadata(cache_path; verify_source=verify_source)
    metadata.nT == PAPER_GRID.nT || error("Cache time-grid mismatch")
    metadata.n_input == N_INPUT || error("Cache input-channel mismatch")
    metadata.nT_out == PAPER_GRID.nT_out || error("Cache lag-grid mismatch")

    metric_codes = Set(_split_code(split) for split in metric_splits)
    return h5open(cache_path, "r") do f
        n = size(f["X"], 3)
        tf_ids = read(f["tf_id"])
        splits = read(f["split_code"])
        all(in(UInt8(0):UInt8(3)), splits) || error("Cache contains an unknown split code")
        seen = Dict{Int32,UInt8}()
        correlations = Float64[]
        for i in 1:n
            x = f["X"][:, :, i]
            y = f["Y_tf"][:, :, i]
            d = f["Y_drv"][:, :, i]
            audit_tensor_sample(x, y, d)
            if haskey(seen, tf_ids[i]) && seen[tf_ids[i]] != splits[i]
                error("Physical tf_id $(tf_ids[i]) leaks across splits")
            end
            seen[tf_ids[i]] = splits[i]
            if splits[i] in metric_codes
                target_mass = vec(sum(y; dims=1))
                input_rms = vec(std(x[:, LINE_FLUX_CH]; dims=1))
                push!(correlations, cor(target_mass, input_rms))
            end
        end
        finite_correlations = filter(isfinite, correlations)
        isempty(finite_correlations) && error("No finite ratio-observability correlations")
        median(finite_correlations) > 0.3 ||
            error("Median input-response ratio correlation is too small")
        return (n_observations=n, n_tf=length(seen),
                median_ratio_correlation=median(finite_correlations))
    end
end

end # module
