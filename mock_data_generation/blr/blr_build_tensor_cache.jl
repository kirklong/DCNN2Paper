#!/usr/bin/env julia

include(joinpath(@__DIR__, "../../src/blr/blr_common.jl"))
include(joinpath(@__DIR__, "../../src/blr/blr_campaigns.jl"))
include(joinpath(@__DIR__, "../../src/blr/load_blr_data.jl"))
using .BLRData

length(ARGS) == 2 || error("Usage: blr_build_tensor_cache.jl CROSSED.jld2 CACHE.h5")
build_tensor_cache(ARGS[1], ARGS[2])
println("BLR tensor cache written: $(ARGS[2])")
