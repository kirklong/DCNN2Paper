"""
    merge_rubin_jld2.jl

    Merge N shard JLD2 files into one combined file, renumbering samples
    sequentially from 1 to total_samples in the order the shard files are given.

    Usage:
        julia mock_data_generation/ad/merge_rubin_jld2.jl output.jld2 part_0.jld2 part_1.jld2 ...
"""

using JLD2

if length(ARGS) < 2
    println("""
    Usage: julia mock_data_generation/ad/merge_rubin_jld2.jl output.jld2 part_0.jld2 part_1.jld2 ...

    Merges shard JLD2 files produced by generate_rubin_observations.jl into
    a single combined dataset with sequentially renumbered samples.
    """)
    exit(1)
end

# Wrap in a function so that closures (jldopen do-blocks) can mutate local
# variables without hitting Julia's script-scope / soft-scope restrictions.
function merge_shards(output_path::String, input_paths::Vector{String})
    println("Merging $(length(input_paths)) shard(s) into $output_path")

    # --- Read metadata from first shard ---
    meta = jldopen(input_paths[1], "r") do f
        Dict(k => f["metadata/$k"] for k in keys(f["metadata"]))
    end
    get(meta, "forward_response_model", nothing) == "additive_fractional_flux_v1" ||
        error("First shard predates the amplitude fix or has an unsupported forward response")
    get(meta, "default_target_tf", nothing) == "pure" ||
        error("First shard does not declare pure Ψ_AD as the default target")

    # --- Compute total sample count across all shards ---
    total_samples = 0
    for p in input_paths
        jldopen(p, "r") do f
            haskey(f, "metadata/forward_response_model") ||
                error("Shard predates the amplitude fix: $p")
            String(f["metadata/forward_response_model"]) == meta["forward_response_model"] ||
                error("Forward-response metadata mismatch in shard: $p")
            String(f["metadata/target_normalization"]) == meta["target_normalization"] ||
                error("Target-normalization metadata mismatch in shard: $p")
            String(f["metadata/default_target_tf"]) == meta["default_target_tf"] ||
                error("Default-target metadata mismatch in shard: $p")
            collect(f["metadata/response_kappa_bounds"]) == collect(meta["response_kappa_bounds"]) ||
                error("Response-kappa bounds mismatch in shard: $p")
            Float64(f["metadata/response_min_flux"]) == Float64(meta["response_min_flux"]) ||
                error("Response flux-floor mismatch in shard: $p")
            total_samples += f["metadata/n_samples"]
        end
    end
    println("  Total samples: $total_samples")

    # --- Compute aggregate counts across all shards ---
    total_n_blr     = 0
    total_n_ad_only = 0
    total_n_failed  = 0
    for p in input_paths
        jldopen(p, "r") do f
            total_n_blr     += f["metadata/n_blr"]
            total_n_ad_only += f["metadata/n_ad_only"]
            if haskey(f, "metadata/n_failed")
                total_n_failed += f["metadata/n_failed"]
            end
        end
    end

    # Patch meta in-place with aggregate values before writing (avoids duplicate key error)
    meta["n_samples"]   = total_samples
    meta["n_blr"]       = total_n_blr
    meta["n_ad_only"]   = total_n_ad_only
    meta["n_failed"]    = total_n_failed
    meta["shard_files"] = collect(input_paths)

    # --- Write merged output ---
    new_idx = 0
    jldopen(output_path, "w") do out
        # Write all metadata in one pass (no duplicate writes)
        for (k, v) in meta
            out["metadata/$k"] = v
        end

        # Copy shared arrays from first shard
        jldopen(input_paths[1], "r") do f
            out["times"]   = f["times"]
            out["λ_array"] = f["λ_array"]

            # Copy crossed-design metadata if present (provenance)
            if haskey(f, "crossed_metadata")
                for k in keys(f["crossed_metadata"])
                    out["crossed_metadata/$k"] = f["crossed_metadata/$k"]
                end
            end
        end

        # --- Merge samples, renumbered 1..total_samples in shard order ---
        for path in input_paths
            jldopen(path, "r") do f
                shard_keys = sort(collect(keys(f["samples"])), by=x -> parse(Int, x))
                for old_key in shard_keys
                    new_idx += 1
                    prefix = "samples/$new_idx"
                    for k in keys(f["samples/$old_key"])
                        out["$prefix/$k"] = f["samples/$old_key/$k"]
                    end
                end
            end
            println("  Merged: $path (running total: $new_idx samples)")
        end

        if new_idx != total_samples
            @warn "Sample count mismatch: expected $total_samples, merged $new_idx"
        end
    end

    fsize = filesize(output_path)
    unit  = fsize > 1e9 ? "$(round(fsize/1e9, digits=2)) GB" : "$(round(fsize/1e6, digits=1)) MB"
    println("Merged $new_idx samples into $output_path ($unit)")
end

merge_shards(ARGS[1], collect(ARGS[2:end]))
