#!/usr/bin/env julia
#
# Extract exactly the TEST split of a Rubin-format JLD2 into a smaller file,
# preserving each sample's original ID.
#
# Why this exists: loadRubinData builds X for every sample in the file before
# splitting, so evaluating a 50k dataset at nT=3653 costs ~8.8 GB for X plus an
# equal-sized copy for the split — about 19 GB peak, which does not fit in 30 GB
# of RAM alongside everything else. Cutting to the 20% test split first makes the
# same evaluation cost under 2 GB.
#
# The selection depends only on (n_samples, seed, train_frac, max_samples), all of
# which are identical across the 1yr/3yr/10yr/cont files built from one parent, so
# every file subset with the same flags yields the SAME physical objects in the
# same sorted-ID order. That is what makes cross-model comparison valid.
#
# Load the output with `trainFrac=1.0, shuffle=false` so the samples come back in
# sorted-ID order and nothing is held out a second time.
#
# Usage:
#   julia --project=. mock_data_generation/ad/subset_test_split.jl IN.jld2 OUT.jld2 \
#       [--seed 42] [--train_frac 0.8] [--max_samples N]

using JLD2
using Random

numeric_sort(xs) = sort(xs; by = x -> parse(Int, x))

function option(args, name, default)
    i = findfirst(==(name), args)
    (isnothing(i) || i == length(args)) && return default
    return args[i + 1]
end

function main(args)
    if length(args) < 2 || "--help" in args
        println("Usage: julia --project=. mock_data_generation/ad/subset_test_split.jl IN.jld2 OUT.jld2 " *
                "[--seed 42] [--train_frac 0.8] [--max_samples N]")
        return 0
    end
    input_path, output_path = args[1], args[2]
    seed       = parse(Int,     option(args, "--seed", "42"))
    train_frac = parse(Float64, option(args, "--train_frac", "0.8"))
    max_s      = parse(Int,     option(args, "--max_samples", "0"))

    isfile(input_path) || error("Input not found: $input_path")

    jldopen(input_path, "r") do fin
        sample_keys = numeric_sort(collect(keys(fin["samples"])))
        n = length(sample_keys)

        # Identical to load_rubin_data.jl: MersenneTwister(seed + 99), shuffle the
        # 1..n POSITIONS, take the tail beyond floor(n * train_frac).
        rng  = MersenneTwister(seed + 99)
        perm = Random.shuffle(rng, 1:n)
        ntr  = floor(Int, n * train_frac)
        test_positions = sort(perm[ntr+1:end])

        if max_s > 0 && max_s < length(test_positions)
            # Evenly spaced in sorted order — deterministic, no RNG, and stable if
            # max_samples changes only at the margins.
            step = length(test_positions) / max_s
            test_positions = [test_positions[max(1, min(length(test_positions),
                                round(Int, (i - 0.5) * step)))] for i in 1:max_s]
            unique!(test_positions)
        end

        keep = sample_keys[test_positions]
        println("Input samples:  $n")
        println("Test split:     $(length(test_positions)) samples (seed=$seed, train_frac=$train_frac)")
        println("Keeping IDs:    $(first(keep, 5))... $(last(keep, 2))")

        isfile(output_path) && rm(output_path)
        jldopen(output_path, "w") do fout
            fout["times"] = read(fin, "times")
            haskey(fin, "λ_array") && (fout["λ_array"] = read(fin, "λ_array"))
            for key in keys(fin["metadata"])
                key == "n_samples" && continue
                fout["metadata/$key"] = read(fin, "metadata/$key")
            end
            fout["metadata/n_samples"] = length(keep)
            fout["metadata/test_split_subset_of"] = abspath(input_path)
            fout["metadata/test_split_seed"] = seed
            fout["metadata/test_split_train_frac"] = train_frac
            if haskey(fin, "crossed_metadata")
                for key in keys(fin["crossed_metadata"])
                    fout["crossed_metadata/$key"] = read(fin, "crossed_metadata/$key")
                end
            end
            for (i, sk) in enumerate(keep)
                for field in keys(fin["samples/$sk"])
                    fout["samples/$sk/$field"] = read(fin, "samples/$sk/$field")
                end
                i % 1000 == 0 && println("  copied $i / $(length(keep))")
            end
        end
        println("Wrote $output_path  ($(round(filesize(output_path)/1e9, digits=2)) GB)")
    end
    return 0
end

main(ARGS)
