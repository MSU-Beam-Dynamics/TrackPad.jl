# Metal acceptance test.
#
#     julia --project=test/metal -e 'using Pkg; Pkg.instantiate()'
#     julia --project=test/metal test/metal/runtests.jl
#
# The first part compiles the packed kernels for Metal with validation on. It
# needs no Apple hardware and runs on Linux, so CI can do it. That matters
# because Metal has no Float64: a single one, in any branch of the element
# dispatch, makes the whole kernel fail to compile, for every lattice. The CPU
# and CUDA backends accept the same code silently. The second part tracks on the
# GPU, when there is one.

using Test
using TrackPad
using StaticArrays
using Metal
import GPUCompiler

const DevMat{T} = Metal.MtlDeviceArray{T,2,1}
const DevVec{T} = Metal.MtlDeviceArray{T,1,1}

function linepass_kernel(coords::DevMat{Float32}, etypes::DevVec{Int32},
                         fparams::DevMat{Float32}, iparams::DevMat{Int32},
                         n_elems::Int32, beti::Float32)
    q = TrackPad._gpu_track_all(ntuple(k -> @inbounds(coords[1, k]), Val(6))...,
                                etypes, fparams, iparams, n_elems, beti)
    Base.Cartesian.@nexprs 6 k -> (@inbounds coords[1, k] = q[k])
    return
end

function sweep_kernel(coords::DevMat{Float32}, etypes::DevVec{Int32},
                      fparams::DevMat{Float32}, iparams::DevMat{Int32},
                      variation_index::DevMat{Int32}, varied::DevVec{Int32},
                      values::DevMat{Float32}, n_elems::Int32, beti::Float32)
    params = TrackPad._SweepParameterView(fparams, variation_index, values, Int32(1))
    q = TrackPad._gpu_track_all_sweep(ntuple(k -> @inbounds(coords[1, k]), Val(6))...,
                                      etypes, params, iparams, varied, n_elems, beti)
    Base.Cartesian.@nexprs 6 k -> (@inbounds coords[1, k] = q[k])
    return
end

function spin_kernel(coords::DevMat{Float32}, spins::DevMat{Float32}, etypes::DevVec{Int32},
                     fparams::DevMat{Float32}, iparams::DevMat{Int32}, n_elems::Int32,
                     sc::TrackPad.SpinContext)
    q = TrackPad._identity_rotation(sc.beti)
    r, q = TrackPad._gpu_spin_turn(TrackPad._load(coords, 1, Val(6)), q, etypes, fparams,
                                   iparams, n_elems, sc)
    TrackPad._store!(coords, 1, r)
    TrackPad._store!(spins, 1, TrackPad._rotate_vector(q, TrackPad._load(spins, 1, Val(3))))
    return
end

# "" when `f(::types...)` compiles to valid Metal IR, else what is wrong.
function metal_errors(f, types)
    source = GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(types),
                                        Base.get_world_counter())
    target = GPUCompiler.MetalCompilerTarget(; macos=v"14", metal=v"3.1", air=v"2.6")
    config = GPUCompiler.CompilerConfig(target, Metal.MetalCompilerParams();
                                        kernel=true, validate=true)
    try
        GPUCompiler.JuliaContext() do _
            GPUCompiler.compile(:llvm, GPUCompiler.CompilerJob(source, config))
        end
        return ""
    catch err
        err isa GPUCompiler.InvalidIRError || rethrow()
        return first(sprint(showerror, err), 2000)
    end
end

@testset "Packed kernels compile for Metal" begin
    # The check itself works: Float64 arithmetic is refused.
    bad(c::DevMat{Float32}) = (@inbounds c[1, 1] = Float32(Float64(c[1, 1]) * 1.1); return)
    @test occursin("double", metal_errors(bad, (DevMat{Float32},)))

    @test metal_errors(linepass_kernel,
        (DevMat{Float32}, DevVec{Int32}, DevMat{Float32}, DevMat{Int32}, Int32, Float32)) == ""
    @test metal_errors(sweep_kernel,
        (DevMat{Float32}, DevVec{Int32}, DevMat{Float32}, DevMat{Int32}, DevMat{Int32},
         DevVec{Int32}, DevMat{Float32}, Int32, Float32)) == ""
    @test metal_errors(spin_kernel,
        (DevMat{Float32}, DevMat{Float32}, DevVec{Int32}, DevMat{Float32}, DevMat{Int32}, Int32,
         TrackPad.SpinContext{Float32,Nothing,Nothing})) == ""
end

if Metal.functional()
    include(joinpath(@__DIR__, "..", "verify_gpu.jl"))      # element list, initial coordinates

    @testset "Metal tracking matches the Float32 CPU backend" begin
        T = Float32
        beam = Beam(T(3e9))
        elements = AbstractElement[supported_gpu_elements(T, beam.energy)...,
            StrongThinGaussianBeam(T(1e-7), T(1.2e-4), T(4e-5)),
            StrongThinGaussianBeam(T(1e-7), T(1e-4), T(1e-4))]
        coords0 = initial_coordinates(T, 4096)
        for elems in (elements, ([e] for e in elements)...)
            lat = Lattice(AbstractElement[elems...])
            expected = track!(copy(coords0), GPULattice(lat, beam; dtype=T))
            device = MtlArray(coords0)
            track!(device, gpu_adapt(lat, beam, MetalBackend()))
            @test isapprox(Array(device), expected; rtol=2e-5, atol=2e-6)

            spins0 = repeat(T[0.6 0.8 0.0], size(coords0, 1))
            _, spins = track_spin!(copy(coords0), copy(spins0), GPULattice(lat, beam; dtype=T))
            device, spins_device = track_spin!(MtlArray(coords0), MtlArray(spins0),
                                               gpu_adapt(lat, beam, MetalBackend()))
            @test isapprox(Array(device), expected; rtol=2e-5, atol=2e-6)
            @test isapprox(Array(spins_device), spins; atol=1e-4)
        end

        for elems in (returning_line(T), elements)
            lat = Lattice(AbstractElement[elems...]; periodic=true)
            coords = extreme_coordinates(T, 2000)
            expected = track!(copy(coords), GPULattice(lat, beam; dtype=T); nturns=2)
            device = track!(MtlArray(coords), gpu_adapt(lat, beam, MetalBackend()); nturns=2)
            # a particle within rounding of a limit may fall on either side
            @test count(isnan.(Array(device)) .!= isnan.(expected)) <= 12
        end
    end
else
    @info "No Metal device: the kernels were compiled but not run"
end
