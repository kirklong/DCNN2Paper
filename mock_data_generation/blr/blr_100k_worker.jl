#!/usr/bin/env julia

module BLR100KWorker

using HDF5
using JLD2
using SHA

include(joinpath(@__DIR__, "../../src/blr/blr_common.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_tf.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_campaigns.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_forward.jl"))
include(joinpath(@__DIR__, "../../src/blr/load_blr_data.jl"))

using .BLRCommon
using .BLRTransferFunctions
using .BLRForward
using .BLRData

export PRODUCTION_SEED, PRODUCTION_HYBRID_SEED,
       PRODUCTION_SPLIT_SHA256,
       PRODUCTION_N_BASE_MAPS, PRODUCTION_N_BASE_SHORT,
       PRODUCTION_N_HYBRID_MAPS, PRODUCTION_N_HYBRID_SHORT,
       PRODUCTION_N_MAPS, PRODUCTION_N_SHORT,
       PRODUCTION_N_OBSERVATIONS, PRODUCTION_N_CLOUDS_SHORT,
       PRODUCTION_N_CLOUDS_LONG, PRODUCTION_NR, PRODUCTION_NPHI,
       production_split, production_counts, write_generation_manifest,
       load_generation_manifest, validate_production_cache, main

const PRODUCTION_SEED = 271_828
const PRODUCTION_HYBRID_SEED = 314_159
const PRODUCTION_SPLIT_SHA256 =
    "0c840595b854eaaa8f505e6398026ef20e9339c7e3208713e6d49a714e57bcf3"
const PRODUCTION_BASE_SPLIT_SHA256 =
    "f5a627c270d3d9938951ecad1ae7cb44f330df81f0eeb85b358df44f69ee3cb5"
const PRODUCTION_N_BASE_MAPS = 14_062
const PRODUCTION_N_BASE_SHORT = 9_375
const PRODUCTION_N_HYBRID_MAPS = 4_688
const PRODUCTION_N_HYBRID_SHORT = 3_125
const PRODUCTION_N_MAPS = 18_750
const PRODUCTION_N_SHORT = 12_500
const PRODUCTION_N_OBSERVATIONS = 100_000
const PRODUCTION_N_CLOUDS_SHORT = DEFAULT_N_CLOUDS_SHORT
const PRODUCTION_N_CLOUDS_LONG = DEFAULT_N_CLOUDS_LONG
const PRODUCTION_NR = DEFAULT_DISKWIND_NR
const PRODUCTION_NPHI = DEFAULT_DISKWIND_NPHI
const PRODUCTION_MAX_ATTEMPTS = 240

_sha256(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

_split_digest(split) = bytes2hex(SHA.sha256(join(String.(split), '\n')))

function _validate_base_pool_metadata(pool_path::AbstractString)
    counts = BLRTransferFunctions._cloud_counts(
        n_clouds=nothing,
        n_clouds_short=PRODUCTION_N_CLOUDS_SHORT,
        n_clouds_long=PRODUCTION_N_CLOUDS_LONG,
    )
    contract = BLRTransferFunctions._part_contract(
        seed=PRODUCTION_SEED,
        n_maps=PRODUCTION_N_BASE_MAPS,
        n_short=PRODUCTION_N_BASE_SHORT,
        n_clouds_short=counts.short,
        n_clouds_long=counts.long,
        nr=PRODUCTION_NR,
        nphi=PRODUCTION_NPHI,
        max_attempts=PRODUCTION_MAX_ATTEMPTS,
        core_fraction=CLOUD_CORE_FRACTION,
        enforce_quality=true,
        min_retained_weight=CLOUD_MIN_RETAINED_WEIGHT,
        min_retained_per_support=CLOUD_MIN_RETAINED_PER_SUPPORT,
        max_split_distance=CLOUD_MAX_SPLIT_DISTANCE,
        support_fraction=CLOUD_SUPPORT_FRACTION,
        negative_fraction=PARAMETRIC_NEGATIVE_FRACTION,
    )
    BLRTransferFunctions._validate_tf_pool_header(pool_path, contract)
    return contract
end

function production_split(; n_maps::Int=PRODUCTION_N_MAPS,
                          n_short::Int=PRODUCTION_N_SHORT,
                          seed::Int=PRODUCTION_SEED)
    n_maps == PRODUCTION_N_MAPS || error("Production hybrid map count changed")
    n_short == PRODUCTION_N_SHORT || error("Production hybrid short-tier count changed")
    base_schedule = BLRTransferFunctions._pool_schedule(
        PRODUCTION_N_BASE_MAPS, PRODUCTION_N_BASE_SHORT)
    base_split = physical_split(base_schedule; seed=seed)
    hybrid_ids = BLRTransferFunctions._hybrid_source_ids(
        base_schedule, base_split; seed=PRODUCTION_HYBRID_SEED,
        n_hybrid_short=PRODUCTION_N_HYBRID_SHORT,
        n_hybrid_long=PRODUCTION_N_HYBRID_MAPS - PRODUCTION_N_HYBRID_SHORT)
    return vcat(base_split[1:PRODUCTION_N_BASE_SHORT],
                base_split[hybrid_ids.short],
                base_split[PRODUCTION_N_BASE_SHORT+1:end],
                base_split[hybrid_ids.long])
end

function production_counts(split=production_split();
                           n_short::Int=PRODUCTION_N_SHORT)
    map_count(name) = count(==(name), split)
    row_count(name) = sum(i <= n_short ? 6 : 4
                          for (i, value) in enumerate(split) if value == name)
    return (
        maps=(train=map_count(:train), validation=map_count(:validation),
              test=map_count(:test)),
        observations=(train=row_count(:train), validation=row_count(:validation),
                      test=row_count(:test)),
    )
end

function _validate_production_design(split)
    length(split) == PRODUCTION_N_MAPS || error("Production split map count changed")
    _split_digest(split) == PRODUCTION_SPLIT_SHA256 ||
        error("Production physical split changed")
    observation_count(PRODUCTION_N_MAPS, PRODUCTION_N_SHORT) ==
        PRODUCTION_N_OBSERVATIONS || error("Production crossing no longer yields 100,000 rows")
    counts = production_counts(split)
    counts.maps == (train=13_112, validation=2_799, test=2_839) ||
        error("Production map split changed: $(counts.maps)")
    counts.observations == (train=69_928, validation=14_932, test=15_140) ||
        error("Production observation split changed: $(counts.observations)")
    return counts
end

function _pool_metadata(pool_path::AbstractString)
    return jldopen(pool_path, "r") do f
        (schema_version=String(f["schema_version"]), seed=Int(f["seed"]),
         hybrid_seed=Int(f["hybrid_seed"]), n_maps=Int(f["n_maps"]),
         n_short=Int(f["n_short"]), n_base_maps=Int(f["n_base_maps"]),
         n_base_short=Int(f["n_base_short"]),
         n_hybrid_maps=Int(f["n_hybrid_maps"]),
         n_hybrid_short=Int(f["n_hybrid_short"]),
         base_pool_sha256=String(f["base_pool_sha256"]),
         base_split_sha256=String(f["base_split_sha256"]))
    end
end

function _validate_pool_metadata(pool_path::AbstractString)
    metadata = _pool_metadata(pool_path)
    expected = (schema_version="blr_tf_pool_hybrid_v3", seed=PRODUCTION_SEED,
                hybrid_seed=PRODUCTION_HYBRID_SEED,
                n_maps=PRODUCTION_N_MAPS, n_short=PRODUCTION_N_SHORT,
                n_base_maps=PRODUCTION_N_BASE_MAPS,
                n_base_short=PRODUCTION_N_BASE_SHORT,
                n_hybrid_maps=PRODUCTION_N_HYBRID_MAPS,
                n_hybrid_short=PRODUCTION_N_HYBRID_SHORT,
                base_pool_sha256=metadata.base_pool_sha256,
                base_split_sha256=PRODUCTION_BASE_SPLIT_SHA256)
    metadata == expected || error("TF pool metadata does not match the locked 100k design: $metadata")
    jldopen(pool_path, "r") do f
        Symbol.(f["tf_split"]) == production_split() ||
            error("Hybrid TF pool contains a different split")
        source_ids = Int.(f["source_base_ids"])
        partner_ids = Int.(f["partner_base_ids"])
        mixing_weights = Float64.(f["mixing_weights"])
        length(source_ids) == PRODUCTION_N_MAPS ||
            error("Hybrid TF pool lineage length changed")
        length(partner_ids) == length(mixing_weights) == PRODUCTION_N_MAPS ||
            error("Hybrid TF pool partner lineage length changed")
        base_schedule = BLRTransferFunctions._pool_schedule(
            PRODUCTION_N_BASE_MAPS, PRODUCTION_N_BASE_SHORT)
        base_split = physical_split(base_schedule; seed=PRODUCTION_SEED)
        hybrid_ids = BLRTransferFunctions._hybrid_source_ids(
            base_schedule, base_split; seed=PRODUCTION_HYBRID_SEED,
            n_hybrid_short=PRODUCTION_N_HYBRID_SHORT,
            n_hybrid_long=PRODUCTION_N_HYBRID_MAPS - PRODUCTION_N_HYBRID_SHORT)
        expected_sources = vcat(1:PRODUCTION_N_BASE_SHORT, hybrid_ids.short,
            PRODUCTION_N_BASE_SHORT+1:PRODUCTION_N_BASE_MAPS, hybrid_ids.long)
        source_ids == expected_sources ||
            error("Hybrid TF pool contains an invalid source-base ordering")
        original = vcat(1:PRODUCTION_N_BASE_SHORT,
                        PRODUCTION_N_SHORT+1:PRODUCTION_N_SHORT +
                            (PRODUCTION_N_BASE_MAPS - PRODUCTION_N_BASE_SHORT))
        hybrid = setdiff(1:PRODUCTION_N_MAPS, original)
        all(==(0), partner_ids[original]) ||
            error("Original TF entries unexpectedly contain hybrid partners")
        all(==(1.0), mixing_weights[original]) ||
            error("Original TF entries unexpectedly contain mixing weights")
        all(in(1:PRODUCTION_N_BASE_MAPS), partner_ids[hybrid]) ||
            error("Hybrid TF pool contains an invalid partner ID")
        all(source_ids[hybrid] .!= partner_ids[hybrid]) ||
            error("Hybrid TF pool contains a self-paired map")
        all(weight -> 0.2 <= weight <= 0.8, mixing_weights[hybrid]) ||
            error("Hybrid TF pool contains a mixing weight outside [0.2,0.8]")
        all((source_ids[hybrid] .<= PRODUCTION_N_BASE_SHORT) .==
            (partner_ids[hybrid] .<= PRODUCTION_N_BASE_SHORT)) ||
            error("Hybrid TF pool crosses a lag tier")
        all(base_split[source_ids[hybrid]] .== base_split[partner_ids[hybrid]]) ||
            error("Hybrid TF pool crosses a physical data split")
    end
    return metadata
end

function write_generation_manifest(path::AbstractString, pool_path::AbstractString)
    _validate_pool_metadata(pool_path)
    split = production_split()
    counts = _validate_production_design(split)
    pool_hash = _sha256(pool_path)
    if isfile(path)
        old = load_generation_manifest(path)
        old.pool_sha256 == pool_hash || error("Existing manifest describes a different TF pool")
        old.tf_split == split || error("Existing manifest contains a different physical split")
        return path
    end
    partial = path * ".partial"
    rm(partial; force=true)
    jldopen(partial, "w") do f
        f["schema_version"] = "blr_100k_signed_hybrid25_manifest_v1"
        f["seed"] = PRODUCTION_SEED
        f["hybrid_seed"] = PRODUCTION_HYBRID_SEED
        f["n_base_maps"] = PRODUCTION_N_BASE_MAPS
        f["n_base_short"] = PRODUCTION_N_BASE_SHORT
        f["n_hybrid_maps"] = PRODUCTION_N_HYBRID_MAPS
        f["n_hybrid_short"] = PRODUCTION_N_HYBRID_SHORT
        f["n_maps"] = PRODUCTION_N_MAPS
        f["n_short"] = PRODUCTION_N_SHORT
        f["n_observations"] = PRODUCTION_N_OBSERVATIONS
        f["tf_split"] = String.(split)
        f["tf_split_sha256"] = _split_digest(split)
        f["tf_pool_path"] = abspath(pool_path)
        f["tf_pool_sha256"] = pool_hash
        for name in (:train, :validation, :test)
            f["map_counts/$(String(name))"] = getproperty(counts.maps, name)
            f["observation_counts/$(String(name))"] = getproperty(counts.observations, name)
        end
    end
    mv(partial, path; force=true)
    return path
end

function load_generation_manifest(path::AbstractString)
    return jldopen(path, "r") do f
        String(f["schema_version"]) == "blr_100k_signed_hybrid25_manifest_v1" ||
            error("Unknown 100k manifest schema")
        Int(f["seed"]) == PRODUCTION_SEED || error("Manifest seed changed")
        Int(f["hybrid_seed"]) == PRODUCTION_HYBRID_SEED ||
            error("Manifest hybrid seed changed")
        Int(f["n_base_maps"]) == PRODUCTION_N_BASE_MAPS ||
            error("Manifest base-map count changed")
        Int(f["n_base_short"]) == PRODUCTION_N_BASE_SHORT ||
            error("Manifest base short-tier count changed")
        Int(f["n_hybrid_maps"]) == PRODUCTION_N_HYBRID_MAPS ||
            error("Manifest hybrid-map count changed")
        Int(f["n_hybrid_short"]) == PRODUCTION_N_HYBRID_SHORT ||
            error("Manifest hybrid short-tier count changed")
        Int(f["n_maps"]) == PRODUCTION_N_MAPS || error("Manifest map count changed")
        Int(f["n_short"]) == PRODUCTION_N_SHORT || error("Manifest short-tier count changed")
        Int(f["n_observations"]) == PRODUCTION_N_OBSERVATIONS ||
            error("Manifest observation count changed")
        split = Symbol.(f["tf_split"])
        _split_digest(split) == String(f["tf_split_sha256"]) ||
            error("Manifest physical-split digest mismatch")
        _validate_production_design(split)
        return (tf_split=split, tf_split_sha256=String(f["tf_split_sha256"]),
                pool_path=String(f["tf_pool_path"]),
                pool_sha256=String(f["tf_pool_sha256"]))
    end
end

function _cache_structure(cache_path::AbstractString)
    return h5open(cache_path, "r") do f
        n = size(f["X"], 3)
        size(f["Y_tf"], 3) == n || error("Cache X/Y_tf row-count mismatch")
        size(f["Y_drv"], 3) == n || error("Cache X/Y_drv row-count mismatch")
        n == PRODUCTION_N_OBSERVATIONS || error("Cache has $n rows, expected 100,000")
        tf_ids = read(f["tf_id"])
        split_codes = read(f["split_code"])
        length(tf_ids) == n == length(split_codes) || error("Cache metadata length mismatch")
        extrema(tf_ids) == (Int32(1), Int32(PRODUCTION_N_MAPS)) ||
            error("Cache TF-ID range is incomplete")
        family_codes = read(f["family_code"])
        subtype_codes = read(f["subtype_code"])
        negative_mass = read(f["negative_mass_fraction"])
        negative_flags = read(f["has_negative_lag"])
        all(length(values) == n for values in
            (family_codes, subtype_codes, negative_mass, negative_flags)) ||
            error("Cache morphology metadata length mismatch")
        seen = Dict{Int32,UInt8}()
        seen_family = Dict{Int32,UInt8}()
        seen_subtype = Dict{Int32,UInt8}()
        seen_negative = Dict{Int32,UInt8}()
        for i in eachindex(tf_ids)
            previous = get!(seen, tf_ids[i], split_codes[i])
            previous == split_codes[i] || error("Physical TF $(tf_ids[i]) leaks across splits")
            get!(seen_family, tf_ids[i], family_codes[i]) == family_codes[i] ||
                error("Physical TF $(tf_ids[i]) changes family across replicas")
            get!(seen_subtype, tf_ids[i], subtype_codes[i]) == subtype_codes[i] ||
                error("Physical TF $(tf_ids[i]) changes subtype across replicas")
            get!(seen_negative, tf_ids[i], negative_flags[i]) == negative_flags[i] ||
                error("Physical TF $(tf_ids[i]) changes lag-sign metadata across replicas")
            flag_matches_mass = negative_flags[i] == UInt8(1) ?
                negative_mass[i] >= NEGATIVE_LAG_MIN_MASS - 1e-6 :
                negative_mass[i] < NEGATIVE_LAG_MIN_MASS + 1e-6
            flag_matches_mass || error("Cache negative-lag flag/mass mismatch at row $i")
        end
        length(seen) == PRODUCTION_N_MAPS || error("Cache is missing physical maps")
        rows = (train=count(==(UInt8(1)), split_codes),
                validation=count(==(UInt8(2)), split_codes),
                test=count(==(UInt8(3)), split_codes))
        maps = (train=count(==(UInt8(1)), values(seen)),
                validation=count(==(UInt8(2)), values(seen)),
                test=count(==(UInt8(3)), values(seen)))
        expected = production_counts()
        rows == expected.observations || error("Cache observation split changed: $rows")
        maps == expected.maps || error("Cache map split changed: $maps")
        Set(family_codes) == Set(UInt8[1, 2, 3, 4]) ||
            error("Cache does not contain all four final TF families")
        family_maps = (parametric=count(==(UInt8(1)), values(seen_family)),
                       diskwind=count(==(UInt8(2)), values(seen_family)),
                       cloud=count(==(UInt8(3)), values(seen_family)),
                       hybrid=count(==(UInt8(4)), values(seen_family)))
        family_maps == (parametric=4_688, diskwind=4_687, cloud=4_687,
                        hybrid=4_688) ||
            error("Cache family balance changed: $family_maps")
        Set(subtype_codes) == Set(UInt8(1):UInt8(8)) ||
            error("Cache does not contain all morphology subtype codes")
        expected_negative = count(item -> item.negative_lag,
            BLRTransferFunctions._pool_schedule(
                PRODUCTION_N_BASE_MAPS, PRODUCTION_N_BASE_SHORT))
        actual_negative = count(id -> seen_family[id] == UInt8(1) &&
                                      seen_negative[id] == UInt8(1), keys(seen))
        actual_negative == expected_negative || error(
            "Cache has $actual_negative negative base parametric maps; " *
            "expected $expected_negative")
        return (rows=rows, maps=maps,
                source_path=String(attrs(f)["source_path"]),
                source_sha256=String(attrs(f)["source_sha256"]))
    end
end

"""Fast pre-training validation; `deep=true` also rehashes the crossed source."""
function validate_production_cache(cache_path::AbstractString,
                                   manifest_path::AbstractString; deep::Bool=false)
    manifest = load_generation_manifest(manifest_path)
    metadata = cache_metadata(cache_path; verify_source=deep)
    metadata.n_observations == PRODUCTION_N_OBSERVATIONS ||
        error("Cache metadata does not report 100,000 rows")
    metadata.schema_version == "blr_tensor_cache_v2" ||
        error("Production cache does not use the signed-morphology v2 schema")
    structure = _cache_structure(cache_path)
    source = abspath(structure.source_path)
    isfile(source) || error("Cache source does not exist: $source")
    jldopen(source, "r") do f
        Int(f["n_observations"]) == PRODUCTION_N_OBSERVATIONS ||
            error("Crossed source does not contain 100,000 rows")
        String(f["contract/pool_sha256"]) == manifest.pool_sha256 ||
            error("Crossed source points to a different TF pool")
    end
    return (metadata=metadata, structure=structure)
end

function _write_ready_report(path::AbstractString, pool_path::AbstractString,
                             crossed_path::AbstractString, cache_path::AbstractString,
                             manifest_path::AbstractString, audit;
                             pool_hash::AbstractString=_sha256(pool_path),
                             crossed_hash::AbstractString=_sha256(crossed_path))
    cache_hash = _sha256(cache_path)
    manifest_hash = _sha256(manifest_path)
    open(path, "w") do io
        println(io, "# DCNN2 BLR 100k signed-hybrid25 dataset ready")
        println(io)
        println(io, "- Schema: `blr_100k_signed_hybrid25_manifest_v1`")
        println(io, "- Seed: $PRODUCTION_SEED")
        println(io, "- Hybrid seed: $PRODUCTION_HYBRID_SEED")
        println(io, "- Base maps: $PRODUCTION_N_BASE_MAPS " *
                    "($PRODUCTION_N_BASE_SHORT short; " *
                    "$(PRODUCTION_N_BASE_MAPS - PRODUCTION_N_BASE_SHORT) long)")
        println(io, "- Hybrid maps: $PRODUCTION_N_HYBRID_MAPS " *
                    "($PRODUCTION_N_HYBRID_SHORT short; " *
                    "$(PRODUCTION_N_HYBRID_MAPS - PRODUCTION_N_HYBRID_SHORT) long; " *
                    "$(round(100 * PRODUCTION_N_HYBRID_MAPS / PRODUCTION_N_MAPS; digits=3))% of final maps)")
        println(io, "- Final maps: $PRODUCTION_N_MAPS " *
                    "($PRODUCTION_N_SHORT short; " *
                    "$(PRODUCTION_N_MAPS - PRODUCTION_N_SHORT) long)")
        println(io, "- Final family maps: 4,688 parametric / 4,687 DiskWind / " *
                    "4,687 cloud / 4,688 hybrid")
        println(io, "- Parametric subtypes: $(join(String.(PARAMETRIC_SUBTYPES), ", "))")
        println(io, "- Negative-lag fraction: $(100 * PARAMETRIC_NEGATIVE_FRACTION)% of base parametric maps")
        println(io, "- Cloud prior: `$CLOUD_PRIOR_VERSION` (core fraction $CLOUD_CORE_FRACTION)")
        println(io, "- Cloud particles: $PRODUCTION_N_CLOUDS_SHORT short / $PRODUCTION_N_CLOUDS_LONG long")
        println(io, "- Disk-wind quadrature: $PRODUCTION_NR x $PRODUCTION_NPHI ($(PRODUCTION_NR * PRODUCTION_NPHI) points)")
        println(io, "- Physical anti-aliasing: `$PHYSICAL_ANTIALIAS_VERSION` " *
                    "with family/tier-specific conservative mixing")
        println(io, "  - DiskWind short/long (velocity, lag): " *
                    "$(PHYSICAL_ANTIALIAS_SETTINGS.diskwind_short) / " *
                    "$(PHYSICAL_ANTIALIAS_SETTINGS.diskwind_long)")
        println(io, "  - Cloud short/long (velocity, lag): " *
                    "$(PHYSICAL_ANTIALIAS_SETTINGS.cloud_short) / " *
                    "$(PHYSICAL_ANTIALIAS_SETTINGS.cloud_long)")
        println(io, "- Observations: $PRODUCTION_N_OBSERVATIONS")
        counts = production_counts()
        println(io, "- Split rows: $(counts.observations.train) train / " *
                    "$(counts.observations.validation) validation / " *
                    "$(counts.observations.test) test")
        println(io, "- Median train/validation observability correlation: $(audit.median_ratio_correlation)")
        println(io)
        println(io, "## SHA-256")
        println(io)
        println(io, "- `$pool_hash  $(basename(pool_path))`")
        println(io, "- `$crossed_hash  $(basename(crossed_path))`")
        println(io, "- `$cache_hash  $(basename(cache_path))`")
        println(io, "- `$manifest_hash  $(basename(manifest_path))`")
    end
    return path
end

function _finalize(pool_path, crossed_path, manifest_path, cache_path, report_path)
    manifest = load_generation_manifest(manifest_path)
    _sha256(pool_path) == manifest.pool_sha256 || error("TF pool changed after manifest creation")
    merge_crossed_parts(crossed_path, pool_path, manifest.tf_split;
                        seed=PRODUCTION_SEED, pool_sha256=manifest.pool_sha256)
    if !isfile(cache_path)
        partial = cache_path * ".partial"
        rm(partial; force=true)
        build_tensor_cache(crossed_path, partial)
        mv(partial, cache_path; force=true)
    end
    validation = validate_production_cache(cache_path, manifest_path; deep=true)
    audit = audit_blr_cache(cache_path; verify_source=false,
                            metric_splits=(:train, :validation))
    audit.n_observations == PRODUCTION_N_OBSERVATIONS || error("Cache audit count changed")
    _write_ready_report(report_path, pool_path, crossed_path, cache_path,
                        manifest_path, audit; pool_hash=manifest.pool_sha256,
                        crossed_hash=validation.structure.source_sha256)
    println("DATASET READY: $cache_path")
    println("REPORT: $report_path")
    return cache_path
end

function _usage()
    println("Usage: julia --project=. mock_data_generation/blr/blr_100k_worker.jl MODE ARGS...")
    println("  tf-range BASE_POOL START_TF STOP_TF")
    println("  tf-merge BASE_POOL")
    println("  hybridize BASE_POOL FINAL_POOL")
    println("  manifest POOL MANIFEST")
    println("  obs-range POOL CROSSED MANIFEST START_TF STOP_TF")
    println("  obs-merge POOL CROSSED MANIFEST")
    println("  finalize POOL CROSSED MANIFEST CACHE REPORT")
    println("  validate-cache CACHE MANIFEST [--deep]")
end

function main(args=ARGS)
    isempty(args) && (_usage(); return 1)
    mode = first(args)
    rest = args[2:end]
    if mode == "tf-range"
        length(rest) == 3 || error("tf-range requires POOL START_TF STOP_TF")
        lo, hi = parse.(Int, rest[2:3])
        write_tf_pool_parts(rest[1], PRODUCTION_N_BASE_MAPS, collect(lo:hi);
                            seed=PRODUCTION_SEED, n_short=PRODUCTION_N_BASE_SHORT,
                            n_clouds_short=PRODUCTION_N_CLOUDS_SHORT,
                            n_clouds_long=PRODUCTION_N_CLOUDS_LONG, nr=PRODUCTION_NR,
                            nphi=PRODUCTION_NPHI,
                            max_attempts=PRODUCTION_MAX_ATTEMPTS)
    elseif mode == "tf-merge"
        length(rest) == 1 || error("tf-merge requires POOL")
        merge_tf_pool_parts(rest[1], PRODUCTION_N_BASE_MAPS;
                            seed=PRODUCTION_SEED, n_short=PRODUCTION_N_BASE_SHORT,
                            n_clouds_short=PRODUCTION_N_CLOUDS_SHORT,
                            n_clouds_long=PRODUCTION_N_CLOUDS_LONG, nr=PRODUCTION_NR,
                            nphi=PRODUCTION_NPHI,
                            max_attempts=PRODUCTION_MAX_ATTEMPTS)
        _validate_base_pool_metadata(rest[1])
    elseif mode == "hybridize"
        length(rest) == 2 || error("hybridize requires BASE_POOL FINAL_POOL")
        _validate_base_pool_metadata(rest[1])
        base_schedule = BLRTransferFunctions._pool_schedule(
            PRODUCTION_N_BASE_MAPS, PRODUCTION_N_BASE_SHORT)
        base_split = physical_split(base_schedule; seed=PRODUCTION_SEED)
        write_hybridized_pool(rest[2], rest[1], base_split;
                              seed=PRODUCTION_HYBRID_SEED,
                              n_hybrid_short=PRODUCTION_N_HYBRID_SHORT,
                              n_hybrid_long=PRODUCTION_N_HYBRID_MAPS -
                                            PRODUCTION_N_HYBRID_SHORT)
        _validate_pool_metadata(rest[2])
    elseif mode == "manifest"
        length(rest) == 2 || error("manifest requires POOL MANIFEST")
        write_generation_manifest(rest[2], rest[1])
    elseif mode == "obs-range"
        length(rest) == 5 || error("obs-range requires POOL CROSSED MANIFEST START_TF STOP_TF")
        manifest = load_generation_manifest(rest[3])
        lo, hi = parse.(Int, rest[4:5])
        write_crossed_parts(rest[2], rest[1], collect(lo:hi), manifest.tf_split;
                            seed=PRODUCTION_SEED, pool_sha256=manifest.pool_sha256)
    elseif mode == "obs-merge"
        length(rest) == 3 || error("obs-merge requires POOL CROSSED MANIFEST")
        manifest = load_generation_manifest(rest[3])
        merge_crossed_parts(rest[2], rest[1], manifest.tf_split;
                            seed=PRODUCTION_SEED, pool_sha256=manifest.pool_sha256)
    elseif mode == "finalize"
        length(rest) == 5 || error("finalize requires POOL CROSSED MANIFEST CACHE REPORT")
        _finalize(rest...)
    elseif mode == "validate-cache"
        length(rest) in (2, 3) || error("validate-cache requires CACHE MANIFEST [--deep]")
        deep = length(rest) == 3 && rest[3] == "--deep"
        validate_production_cache(rest[1], rest[2]; deep=deep)
        println("PRODUCTION CACHE VALID: $(rest[1])")
    else
        error("Unknown mode '$mode'")
    end
    return 0
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    exit(BLR100KWorker.main())
end
