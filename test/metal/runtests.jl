# Metal acceptance test.
#
#     julia --project=test/metal -e 'using Pkg; Pkg.instantiate()'
#     julia --project=test/metal test/metal/runtests.jl
#
# The first part compiles the packed kernels for Metal with validation on. It
# needs no Apple hardware and runs on Linux, so CI can do it. That matters
# because Metal has no Float64: a single one, in any branch of the element
# dispatch, makes the whole kernel fail to compile, for every lattice. The CPU
# and CUDA backends accept the same code silently. The second part tracks a bunch
# with space charge on JLArrays, which behave like GPU arrays (no scalar indexing,
# reductions and copies through the GPU interface) but live on the host. The last
# part tracks on the GPU, when there is one.

using Test
using TrackPad
using StaticArrays
using Metal
using JLArrays
using Random
import GPUCompiler

JLArrays.allowscalar(false)
# JLArrays runs kernels synchronously, and older releases do not say so.
if !hasmethod(TrackPad.KernelAbstractions.synchronize, Tuple{JLBackend})
    TrackPad.KernelAbstractions.synchronize(::JLBackend) = nothing
end

const DevMat{T} = Metal.MtlDeviceArray{T,2,1}
const DevVec{T} = Metal.MtlDeviceArray{T,1,1}

function linepass_kernel(coords::DevMat{Float32}, etypes::DevVec{Int32},
                         fparams::DevMat{Float32}, iparams::DevMat{Int32},
                         n_elems::Int32, beti::Float32)
    q = TrackPad._gpu_track_all(ntuple(k -> @inbounds(coords[1, k]), Val(6))...,
                                etypes, fparams, iparams, Int32(1), n_elems, beti)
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
end

# A ring with self-consistent and frozen space charge, and a bunch for it that
# includes a dead particle and one outside the pipe.
function space_charge_case(::Type{T}) where T
    beam = Beam(kinetic=400e6, mass=M_PROTON)
    coords = randn(MersenneTwister(1), 5000, 6) .* [1.5e-3 1e-4 0.6e-3 1e-4 0.2 1e-3]
    coords[3, :] .= NaN
    coords[4, 1] = 0.05
    sc = SpaceCharge25D(2.0, 2e11; pipe_radius=0.04)
    ring = Lattice(AbstractElement[Drift(1.0), sc, Quadrupole(0.3, 1.2), sc,
                                   freeze_space_charge(sc, coords, beam)]; periodic=true)
    return GPULattice(ring, beam; dtype=T), T.(coords)
end

# Largest difference of each coordinate, relative to its range; NaN rows must agree.
function bunch_difference(a, b)
    @test isequal(isnan.(a), isnan.(b))
    alive = vec(.!any(isnan, b; dims=2))
    return maximum(maximum(abs, a[alive, :] - b[alive, :]; dims=1) ./ maximum(abs, b[alive, :]; dims=1))
end

@testset "Space charge on device arrays (emulated)" begin
    for (T, tol) in ((Float64, 1e-12), (Float32, 1e-5))
        gl, coords = space_charge_case(T)
        expected = track!(copy(coords), gl; nturns=3)
        device = JLArray(coords)
        track!(device, TrackPad.Adapt.adapt(JLArray, gl); nturns=3)
        @test bunch_difference(Array(device), expected) < tol
    end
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
        end

        gl, coords = space_charge_case(T)
        expected = track!(copy(coords), gl; nturns=3)
        device = MtlArray(coords)
        track!(device, gpu_adapt(gl, MetalBackend()); nturns=3)
        @test bunch_difference(Array(device), expected) < 1e-5
    end
else
    @info "No Metal device: the kernels were compiled but not run"
end
