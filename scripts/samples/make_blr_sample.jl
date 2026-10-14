#!/usr/bin/env julia
#
# Draw a small (~10 MB), stratified random sample of held-out TEST observations from
# the BLR crossed dataset, then build the matching model-ready tensor cache.
#
# Outputs (in OUT_DIR):
#   blr_test_sample_crossed.jld2   — compact crossed format (blr_crossed_compact_v2),
#                                    observations renumbered 1..N; each keeps its
#                                    original `observation_id` and `tf_id`
#   blr_test_sample_tensor_cache.h5 — `build_tensor_cache` of the file above
#   blr_test_sample_stats.txt       — pool vs. sample summary
#
# Strata are (subtype, campaign regime), allocated proportionally (largest remainder),
# using the split/subtype/regime codes stored in the full tensor cache.
#
# Usage (from the repository root):
#   julia --project=. scripts/samples/make_blr_sample.jl CROSSED.jld2 CACHE.h5 OUT_DIR \
#       [--target_mb 10] [--seed 2026]

using HDF5
using JLD2
using Printf
using Random
using Statistics

include(joinpath(@__DIR__, "../../src/blr/blr_common.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_campaigns.jl"))
include(joinpath(@__DIR__, "../../src/blr/load_blr_data.jl"))
using .BLRData

function option(args, name, default)
    i = findfirst(==(name), args)
    (isnothing(i) || i == length(args)) && return default
    return args[i + 1]
end

function allocate(sizes::Vector{Int}, n::Int)
    quota = sizes ./ sum(sizes) .* n
    alloc = min.(floor.(Int, quota), sizes)
    for j in sortperm(quota .- alloc; rev=true)
        sum(alloc) >= n && break
        alloc[j] < sizes[j] && (alloc[j] += 1)
    end
    return alloc
end

const SUBTYPES = Dict(1=>"ridge", 2=>"gaussian_ellipse", 3=>"exponential_ellipse",
                      4=>"separable_exponential", 5=>"gaussian_blobs", 6=>"diskwind",
                      7=>"cloud", 8=>"hybrid")

function copy_group!(fout, fin, path)
    for k in keys(fin[path])
        v = fin["$path/$k"]
        v isa JLD2.Group ? copy_group!(fout, fin, "$path/$k") : (fout["$path/$k"] = v)
    end
end

function write_crossed(fin, idx, path, meta)
    isfile(path) && rm(path)
    jldopen(path, "w") do fout
        for k in keys(fin)
            k in ("observations", "contract", "n_observations") && continue
            fout[k] = fin[k]
        end
        copy_group!(fout, fin, "contract")
        fout["n_observations"] = length(idx)
        for (k, v) in meta
            fout["paper_sample/$k"] = v
        end
        for (j, i) in enumerate(idx), field in keys(fin["observations/$i"])
            fout["observations/$j/$field"] = fin["observations/$i/$field"]
        end
    end
    return filesize(path)
end

function describe(io, label, idx, codes)
    q(x) = join([@sprintf("%.3g", quantile(x, p)) for p in (0.1, 0.5, 0.9)], " / ")
    @printf(io, "%-7s N=%d\n", label, length(idx))
    for s in sort(collect(keys(SUBTYPES)))
        @printf(io, "   %-22s %.3f\n", SUBTYPES[s], mean(codes.subtype[idx] .== s))
    end
    @printf(io, "   dense_daily fraction   %.3f\n", mean(codes.regime[idx] .== 1))
    @printf(io, "   short-tier fraction    %.3f\n", mean(codes.tier[idx] .== 1))
    @printf(io, "   has negative lag       %.3f\n", mean(codes.neg[idx] .== 1))
    @printf(io, "   baseline [d] q10/50/90 %s\n", q(codes.baseline[idx]))
    @printf(io, "   line-core SNR q10/50/90 %s\n", q(codes.snr[idx]))
end

function main(args)
    if length(args) < 3 || "--help" in args
        println("Usage: julia --project=. scripts/samples/make_blr_sample.jl CROSSED.jld2 CACHE.h5 OUT_DIR " *
                "[--target_mb 10] [--seed 2026]")
        return 0
    end
    crossed_path, cache_path, out_dir = args[1], args[2], args[3]
    target_bytes = parse(Float64, option(args, "--target_mb", "10")) * 1e6
    seed = parse(Int, option(args, "--seed", "2026"))
    mkpath(out_dir)

    codes = h5open(cache_path, "r") do f
        (split=read(f["split_code"]), subtype=read(f["subtype_code"]),
         regime=read(f["regime_code"]), tier=read(f["tier_code"]),
         neg=read(f["has_negative_lag"]), baseline=read(f["baseline_days"]),
         snr=read(f["line_core_snr"]))
    end
    pool = findall(==(UInt8(3)), codes.split)
    println("Test pool: $(length(pool)) observations")

    labels = [(codes.subtype[i], codes.regime[i]) for i in pool]
    strata = sort(unique(labels))
    rng = MersenneTwister(seed)
    members = [shuffle(rng, pool[labels .== Ref(s)]) for s in strata]
    pick(n) = sort(reduce(vcat, [m[1:a] for (m, a) in zip(members, allocate(length.(members), n))]))

    crossed_out = joinpath(out_dir, "blr_test_sample_crossed.jld2")
    cache_out = joinpath(out_dir, "blr_test_sample_tensor_cache.h5")
    meta = Dict{String,Any}("sample_of" => basename(crossed_path), "split" => "test",
                            "test_pool_size" => length(pool), "seed" => seed,
                            "strata" => "subtype x regime, proportional allocation")
    keep = jldopen(crossed_path, "r") do fin
        n_pilot = 10
        bytes = write_crossed(fin, pick(n_pilot), crossed_out, meta)
        n = n_pilot
        keep = pick(n)
        for _ in 1:4   # rescale N until the file is within 5% of the target
            n = clamp(round(Int, n * target_bytes / bytes), 1, length(pool))
            keep = pick(n)
            bytes = write_crossed(fin, keep, crossed_out,
                                  merge(meta, Dict("source_observation_index" => keep)))
            abs(bytes / target_bytes - 1) < 0.05 && break
        end
        all(fin["observations/$i/split"] == "test" for i in keep) ||
            error("Sampled an observation whose source split is not test")
        @printf("Wrote %s: %d observations, %.2f MB\n", crossed_out, n, bytes / 1e6)
        keep
    end

    build_tensor_cache(crossed_out, cache_out)
    # Store a repository-relative source path instead of this machine's absolute path.
    h5open(cache_out, "r+") do f
        HDF5.delete_attribute(f, "source_path")
        attrs(f)["source_path"] = joinpath("data", "blr", "samples", basename(crossed_out))
    end
    @printf("Wrote %s: %.2f MB\n", cache_out, filesize(cache_out) / 1e6)

    stats_path = joinpath(out_dir, "blr_test_sample_stats.txt")
    open(stats_path, "w") do io
        println(io, "Sample: $(basename(crossed_out)) (source: $(basename(crossed_path)), test split)")
        println(io, "Sampling seed: $seed; strata: subtype x regime (proportional)")
        println(io)
        describe(io, "pool", pool, codes)
        describe(io, "sample", keep, codes)
    end
    print(read(stats_path, String))
    return 0
end

main(ARGS)
