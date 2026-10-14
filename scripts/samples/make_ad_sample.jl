#!/usr/bin/env julia
#
# Draw a small (~10 MB), stratified random sample of VALIDATION examples from a full
# Rubin-format AD dataset, preserving each sample's original ID and the file layout
# that `loadRubinData` expects.
#
# The validation split is the one every AD ensemble was trained against:
# `MersenneTwister(seed + 99)` shuffles the sorted sample positions and everything past
# `floor(n * train_frac)` is held out (identical to src/ad/load_rubin_data.jl). Inputs
# that are already a test-split subset (metadata `test_split_seed`) are used as-is.
#
# Strata are (shape_type, has_blr), allocated proportionally (largest remainder), so the
# AD / Gaussian / exponential and BLR-contaminated fractions match the validation pool.
# `--reliable_templates DIR` drops samples whose per-band mean magnitudes came from an
# unreliable challenge template (a band with < 3 real detections or median error
# > 0.2 mag); this removes the ~18% of WFD samples with an unphysically bright y band.
#
# Usage:
#   julia --project=. scripts/samples/make_ad_sample.jl IN.jld2 OUT.jld2 \
#       [--target_mb 10] [--seed 2026] [--split_seed 42] [--train_frac 0.8] \
#       [--reliable_templates data/reference/challenge/WFD/WFD_10year]
#
# Load the output with `loadRubinData(OUT; trainFrac=1.0, shuffle=false, ...)`.

using JLD2
using Printf
using Random
using Statistics

numeric_sort(xs) = sort(xs; by = x -> parse(Int, x))

function option(args, name, default)
    i = findfirst(==(name), args)
    (isnothing(i) || i == length(args)) && return default
    return args[i + 1]
end

const BANDS = ("u", "g", "r", "i", "z", "y")

function template_reliable(dir, tid; min_points=3, max_median_err=0.2)
    all(BANDS) do bn
        f = joinpath(dir, "$(tid)_$(bn)band.txt")
        isfile(f) || return false
        rows = [split(l) for l in eachline(f) if !isempty(strip(l)) && !startswith(strip(l), "#")]
        rows = filter(r -> length(r) >= 3, rows)
        mag = [parse(Float64, r[2]) for r in rows]
        err = [parse(Float64, r[3]) for r in rows]
        good = isfinite.(mag) .& (mag .> 0)
        count(good) >= min_points && median(err[good]) <= max_median_err
    end
end

"""Allocate `n` draws across strata proportionally to `sizes` (largest remainder)."""
function allocate(sizes::Vector{Int}, n::Int)
    quota = sizes ./ sum(sizes) .* n
    alloc = min.(floor.(Int, quota), sizes)
    for j in sortperm(quota .- alloc; rev=true)
        sum(alloc) >= n && break
        alloc[j] < sizes[j] && (alloc[j] += 1)
    end
    return alloc
end

function mean_delay(τ, ψ)
    w = max.(ψ, 0.0)
    s = sum(w)
    return s > 0 ? sum(τ .* w) / s : NaN
end

function describe(f, keys_, label, io)
    st = [String(f["samples/$k/shape_type"]) for k in keys_]
    blr = [Bool(f["samples/$k/has_blr"]) for k in keys_]
    z = [Float64(f["samples/$k/redshift"]) for k in keys_]
    lm = [Float64(f["samples/$k/log_mass"]) for k in keys_]
    lag_u = [mean_delay(f["samples/$k/τ_tf"], f["samples/$k/Ψ_AD"][:, 1]) for k in keys_]
    lag_y = [mean_delay(f["samples/$k/τ_tf"], f["samples/$k/Ψ_AD"][:, 6]) for k in keys_]
    q(x) = join([@sprintf("%.3g", quantile(filter(isfinite, x), p)) for p in (0.1, 0.5, 0.9)], " / ")
    @printf(io, "%-10s N=%-6d", label, length(keys_))
    for t in ("ad", "gaussian", "exponential")
        @printf(io, " %s=%.2f", t, count(==(t), st) / length(st))
    end
    @printf(io, " has_blr=%.2f\n", mean(blr))
    @printf(io, "%-10s   redshift q10/50/90: %s | log_mass: %s\n", "", q(z), q(lm))
    @printf(io, "%-10s   mean delay u [d]: %s | y [d]: %s\n", "", q(lag_u), q(lag_y))
    if haskey(f["samples/$(first(keys_))"], "sample_obs_span_days")
        span = [Float64(f["samples/$k/sample_obs_span_days"]) / 365.25 for k in keys_]
        @printf(io, "%-10s   observed span [yr]: %s\n", "", q(span))
    end
end

function write_subset(fin, keep, output_path, extra_meta)
    isfile(output_path) && rm(output_path)
    jldopen(output_path, "w") do fout
        fout["times"] = read(fin, "times")
        haskey(fin, "λ_array") && (fout["λ_array"] = read(fin, "λ_array"))
        skip = Set(["n_samples", "n_blr", "n_ad_only"])
        for key in keys(fin["metadata"])
            key in skip && continue
            fout["metadata/$key"] = read(fin, "metadata/$key")
        end
        n_blr = count(k -> Bool(fin["samples/$k/has_blr"]), keep)
        fout["metadata/n_samples"] = length(keep)
        fout["metadata/n_blr"] = n_blr
        fout["metadata/n_ad_only"] = length(keep) - n_blr
        for (k, v) in extra_meta
            fout["metadata/$k"] = v
        end
        if haskey(fin, "crossed_metadata")
            for key in keys(fin["crossed_metadata"])
                fout["crossed_metadata/$key"] = read(fin, "crossed_metadata/$key")
            end
        end
        for sk in keep, field in keys(fin["samples/$sk"])
            fout["samples/$sk/$field"] = read(fin, "samples/$sk/$field")
        end
    end
    return filesize(output_path)
end

function main(args)
    if length(args) < 2 || "--help" in args
        println("Usage: julia --project=. scripts/samples/make_ad_sample.jl IN.jld2 OUT.jld2 " *
                "[--target_mb 10] [--seed 2026] [--split_seed 42] [--train_frac 0.8] " *
                "[--reliable_templates DIR]")
        return 0
    end
    input_path, output_path = args[1], args[2]
    target_bytes = parse(Float64, option(args, "--target_mb", "10")) * 1e6
    seed       = parse(Int, option(args, "--seed", "2026"))
    split_seed = parse(Int, option(args, "--split_seed", "42"))
    train_frac = parse(Float64, option(args, "--train_frac", "0.8"))
    template_dir = option(args, "--reliable_templates", "")

    jldopen(input_path, "r") do fin
        sample_keys = numeric_sort(collect(keys(fin["samples"])))
        already_split = haskey(fin["metadata"], "test_split_seed")
        pool = if already_split
            Int(read(fin, "metadata/test_split_seed")) == split_seed ||
                error("Input test split used a different seed")
            sample_keys
        else
            n = length(sample_keys)
            perm = Random.shuffle(MersenneTwister(split_seed + 99), 1:n)
            sample_keys[sort(perm[floor(Int, n * train_frac)+1:end])]
        end
        n_val = length(pool)
        println("Validation pool: $n_val samples ", already_split ? "(pre-split input)" : "(split computed here)")

        n_unreliable = 0
        if !isempty(template_dir)
            ok = [template_reliable(template_dir, String(fin["samples/$k/rubin_mean_mag_template_id"])) for k in pool]
            n_unreliable = count(!, ok)
            pool = pool[ok]
            @printf("Reliable mean-mag templates: %d / %d kept\n", length(pool), n_val)
        end

        # Stratified random order: shuffle within each stratum once, then any N is a
        # proportional prefix of those orders.
        stratum(k) = (String(fin["samples/$k/shape_type"]), Bool(fin["samples/$k/has_blr"]))
        labels = stratum.(pool)
        strata = sort(unique(labels))
        rng = MersenneTwister(seed)
        members = [shuffle(rng, pool[labels .== Ref(s)]) for s in strata]
        pick(n) = numeric_sort(reduce(vcat, [m[1:a] for (m, a) in
                                             zip(members, allocate(length.(members), n))]))

        meta = Dict{String,Any}(
            "paper_sample_of" => basename(input_path),
            "paper_sample_split" => "validation: MersenneTwister(split_seed + 99) shuffle, train_frac tail",
            "paper_sample_split_seed" => split_seed,
            "paper_sample_train_frac" => train_frac,
            "paper_sample_validation_pool_size" => n_val,
            "paper_sample_seed" => seed,
            "paper_sample_strata" => "shape_type x has_blr, proportional allocation",
            "paper_sample_unreliable_templates_excluded" => n_unreliable,
        )

        # Size a pilot, then scale N to the byte target.
        n_pilot = min(10, length(pool))
        bytes = write_subset(fin, pick(n_pilot), output_path, meta)
        n = n_pilot
        keep = pick(n)
        for _ in 1:4   # rescale N until the file is within 5% of the target
            n = clamp(round(Int, n * target_bytes / bytes), 1, length(pool))
            keep = pick(n)
            bytes = write_subset(fin, keep, output_path, meta)
            abs(bytes / target_bytes - 1) < 0.05 && break
        end
        @printf("Wrote %s: %d samples, %.2f MB\n", output_path, length(keep), bytes / 1e6)

        stats_path = replace(output_path, r"\.jld2$" => "_stats.txt")
        open(stats_path, "w") do io
            println(io, "Sample: $(basename(output_path))  (source: $(basename(input_path)))")
            println(io, "Validation pool: $n_val; unreliable-template samples excluded: $n_unreliable")
            println(io, "Sampling seed: $seed; strata: shape_type x has_blr (proportional)")
            println(io)
            describe(fin, pool, "pool", io)
            describe(fin, keep, "sample", io)
        end
        print(read(stats_path, String))
    end
    return 0
end

main(ARGS)
