using Test
using TrackPad
using StaticArrays

function initial_coordinates(::Type{T}, n::Int) where T
    coords = zeros(T, n, 6)
    for i in 1:n
        scale = T(i) / T(n)
        coords[i, 1] = T(8e-4) * (T(2) * scale - one(T))
        coords[i, 2] = T(2e-4) * sin(T(i))
        coords[i, 3] = T(6e-4) * cos(T(i))
        coords[i, 4] = T(-1.5e-4) * scale
        coords[i, 5] = T(3e-4) * (scale - T(0.5))
        coords[i, 6] = T(4e-4) * (T(0.5) - scale)
    end
    return coords
end

function scalar_reference(lat::Lattice, beam::Beam{T}, coords::Matrix{T}, nturns::Int=1) where T
    result = copy(coords)
    for i in axes(result, 1)
        r = SVector{6,T}(result[i, :]...)
        for _ in 1:nturns
            r = linepass(lat, r, beam)
        end
        result[i, :] .= r
    end
    return result
end

function supported_gpu_elements(::Type{T}, energy::T) where T
    z4 = zeros(T, 4)
    return [
        Marker(),
        Drift(T(0.35)),
        Quadrupole(T(0.2), T(0.7); num_int_steps=4),
        Sextupole(T(0.15), T(1.1); num_int_steps=4),
        Octupole(T(0.1), T(-1.3); num_int_steps=4),
        SBend(T(0.4), T(0.03), T(0.01), T(0.012); num_int_steps=4),
        # a combined-function bend, so the curved-frame multipole kick
        # (`_curved_multipole_field`) is covered on both backends
        SBend(T(0.4), T(0.12), T(0.01), T(0.012); num_int_steps=4,
              polynom_b=T[0, 0.9, 1.4, 0], polynom_a=T[0, 0.3, 0, 0]),
        RFCavity(T(0.1), T(2e5), T(80e6), T(2e-4); energy=energy),
        RFCavity(T(0.1), T(2e5), T(80e6), T(2e-4); energy=energy, charge=T(-1)),
        RFCavity(T(0.1), T(2e6), T(80e6), T(2e-4); energy=energy, philag=T(1),
                 fringe_entrance=1, fringe_exit=1),
        Corrector(T(0.12), T(2e-5), T(-3e-5)),
        Solenoid(T(0.18), T(0.25)),
        ThinMultipole(zero(T), z4, T[0, 0.02, -0.03, 0.01]; max_order=3),
    ]
end

@testset "GPU encoding and CPU backend parity" begin
    T = Float64
    beam = Beam(T(3e9))
    coords0 = initial_coordinates(T, 32)

    for elem in supported_gpu_elements(T, beam.energy)
        lat = Lattice([elem])
        expected = scalar_reference(lat, beam, coords0)
        actual = copy(coords0)
        batch_linepass!(actual, GPULattice(lat, beam; dtype=T))
        @test isapprox(actual, expected; rtol=2e-13, atol=2e-14)
    end

    ring = Lattice(supported_gpu_elements(T, beam.energy); periodic=true)
    expected = scalar_reference(ring, beam, coords0, 3)
    actual = copy(coords0)
    track!(actual, GPULattice(ring, beam; dtype=T); nturns=3)
    @test isapprox(actual, expected; rtol=3e-12, atol=3e-13)
    # the positional spelling is the same call
    actual_pos = copy(coords0)
    batch_linepass!(actual_pos, GPULattice(ring, beam; dtype=T), 3)
    @test actual_pos == actual
    @test_throws ArgumentError track!(
        copy(coords0), GPULattice(Lattice([Drift(T(0.1))]), beam; dtype=T); nturns=2,
    )
    @test_throws ArgumentError batch_linepass!(
        copy(coords0), GPULattice(Lattice([Drift(T(0.1))]), beam; dtype=T), 2,
    )
    @test_throws ArgumentError cpu_batch_linepass!(
        copy(coords0), Lattice([Drift(T(0.1))]), beam, 2,
    )
    @test_throws ArgumentError batch_linepass!(actual, GPULattice(ring, beam; dtype=T), -1)
    @test_throws ArgumentError GPULattice(
        Lattice([SBend(T(0.4), T(0.03); rad=1)]), beam; dtype=T,
    )
    @test_throws ArgumentError GPULattice(
        Lattice([Quadrupole(T(0.2), T(0.7); rad=2)]), beam; dtype=T,
    )
end

@testset "GPU parameter sweep parity" begin
    T = Float64
    beam = Beam(T(3e9))
    strengths = collect(T, range(T(0.4), T(0.8); length=12))
    xkicks = collect(T, range(T(-2e-5), T(3e-5); length=12))
    ykicks = collect(T, range(T(1e-5), T(-4e-5); length=12))
    base = Lattice([
        Quadrupole(T(0.3), strengths[1]; num_int_steps=4),
        Corrector(T(0.1), xkicks[1], ykicks[1]),
        Drift(T(0.7)),
    ])
    gl = GPULattice(base, beam; dtype=T)
    sweep = ParamSweepLattice(gl, [
        (1, 2, strengths),
        (2, 2, xkicks),
        (2, 3, ykicks),
    ])
    input = initial_coordinates(T, length(strengths))
    actual = similar(input)
    param_sweep_linepass!(actual, input, sweep)

    @test sweep.fparams === gl.fparams
    @test ndims(sweep.fparams) == 2
    @test size(sweep.variation_index) == size(gl.fparams)
    @test sweep.varied_elements == Int32[1, 1, 0]
    @test size(sweep.variation_values) == (length(strengths), 3)
    @test sweep.n_variations == 3
    @test sweep.variation_index[1, 1] == 0
    @test sweep.variation_index[2, 1] == 1
    @test sweep.variation_index[2, 2] == 2
    @test sweep.variation_index[3, 2] == 3

    expected = similar(input)
    for i in eachindex(strengths)
        lat = Lattice([
            Quadrupole(T(0.3), strengths[i]; num_int_steps=4),
            Corrector(T(0.1), xkicks[i], ykicks[i]),
            Drift(T(0.7)),
        ])
        r = linepass(lat, SVector{6,T}(input[i, :]...), beam)
        expected[i, :] .= r
    end
    @test isapprox(actual, expected; rtol=2e-13, atol=2e-14)

    @test_throws DimensionMismatch param_sweep_linepass!(
        zeros(T, length(strengths) - 1, 6), input, sweep)
    @test_throws DimensionMismatch param_sweep_linepass!(
        actual, zeros(T, length(strengths), 5), sweep)
    @test_throws ArgumentError ParamSweepLattice(gl, [])
    @test_throws ArgumentError ParamSweepLattice(gl, [(1, 2, strengths)]; mode=:invalid)
    @test_throws DimensionMismatch ParamSweepLattice(
        gl, [(1, 2, strengths), (2, 2, xkicks[1:end-1])])
    @test_throws ArgumentError ParamSweepLattice(
        gl, [(1, 2, strengths), (1, 2, strengths)])
    @test_throws BoundsError ParamSweepLattice(gl, [(0, 2, strengths)])
    @test_throws BoundsError ParamSweepLattice(gl, [(1, 19, strengths)])
end

@testset "GPU Cartesian parameter sweep parity" begin
    T = Float64
    beam = Beam(T(3e9))
    qf_values = T[0.4, 0.6]
    qd_values = T[-0.7, -0.5, -0.3]
    base = Lattice([
        Quadrupole(T(0.2), first(qf_values); num_int_steps=4),
        Drift(T(0.4)),
        Quadrupole(T(0.2), first(qd_values); num_int_steps=4),
    ])
    gl = GPULattice(base, beam; dtype=T)
    sweep = ParamSweepLattice(
        gl,
        [(1, 2, qf_values), (3, 2, qd_values)];
        mode=:cartesian,
    )
    combinations = collect(Iterators.product(qf_values, qd_values))
    n = length(combinations)
    input = initial_coordinates(T, n)
    actual = similar(input)
    param_sweep_linepass!(actual, input, sweep)

    @test sweep.n_configs == n
    @test size(sweep.variation_values) == (n, 2)
    @test vec(sweep.variation_values[:, 1]) ==
        vec([values[1] for values in combinations])
    @test vec(sweep.variation_values[:, 2]) ==
        vec([values[2] for values in combinations])

    expected = similar(input)
    for (i, (qf, qd)) in enumerate(combinations)
        lat = Lattice([
            Quadrupole(T(0.2), qf; num_int_steps=4),
            Drift(T(0.4)),
            Quadrupole(T(0.2), qd; num_int_steps=4),
        ])
        expected[i, :] .= linepass(lat, SVector{6,T}(input[i, :]...), beam)
    end
    @test isapprox(actual, expected; rtol=2e-13, atol=2e-14)
end

# Every method reachable from the packed kernel's element dispatch, following the
# calls left after inlining. Returns the TrackPad methods that can call themselves.
function recursive_kernel_methods(::Type{T}, spin::Bool) where T
    children = Dict{Core.MethodInstance,Vector{Core.MethodInstance}}()
    function visit(mi)
        haskey(children, mi) && return
        callees = children[mi] = Core.MethodInstance[]
        for (code, _) in Base.code_typed_by_type(mi.specTypes), stmt in code.code
            call = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
            Meta.isexpr(call, :invoke) || continue
            target = call.args[1]
            target isa Core.CodeInstance && (target = target.def)
            target isa Core.MethodInstance && target.def.module === TrackPad &&
                push!(callees, target)
        end
        foreach(visit, callees)
    end
    argtypes = Tuple{typeof(TrackPad._gpu_apply_elem),T,T,T,T,T,T,
                     Vector{Int32},Matrix{T},Matrix{Int32},Int32,T,
                     spin ? SVector{4,T} : Nothing,
                     spin ? TrackPad.SpinContext{T,Nothing,Nothing} : Nothing}
    root = Base.method_instance(TrackPad._gpu_apply_elem, Base.tuple_type_tail(argtypes))
    visit(root)
    function reaches(from, goal, seen=Set{Core.MethodInstance}())
        any(children[from]) do next
            next === goal && return true
            next in seen && return false
            push!(seen, next)
            reaches(next, goal, seen)
        end
    end
    return [mi.def.name for mi in keys(children) if reaches(mi, mi)], length(children)
end

# With recursion in a kernel NVIDIA's compiler under-reports the stack it needs,
# and a Float64 run on CUDA dies with ERROR_ILLEGAL_ADDRESS.
@testset "No recursion in the packed GPU kernel" begin
    for T in (Float32, Float64), spin in (false, true)
        recursive, visited = recursive_kernel_methods(T, spin)
        @test visited > 1
        @test isempty(recursive)
    end
end

# Particles inside and outside the loss limits, without momentum and with NaN.
function extreme_coordinates(::Type{T}, n::Int) where T
    special = T[
        0 0 0 0 0 -0.21;  0.1 0 0.1 0 0 -0.21;  0 0 0 0 0 -3;  0 0 0 0 0 -0.999
        0.5 0.9 0.5 0.9 0 0;  0 1.2 0 0 0 0;  1.5 -1 0 0 0 0;  0 0 0 -1.2 0 0
        NaN 0 0 0 0 0;  0 NaN 0 0 0 0;  0 0 NaN 0 0 0;  0 0 0 NaN 0 0;  0 0 0 0 0 NaN]
    spread = T[T(1.7) * sin(T(7 * i + 3 * j * j)) * (iseven(j) ? T(0.5) : one(T)) *
               (i % 3 == 0 ? T(0.05) : one(T)) for i in 1:n, j in 1:6]
    return vcat(special, spread)
end

# A particle that is lost in the first drift and would be back on the axis, with
# no angle, at the end.
returning_line(::Type{T}) where T = AbstractElement[
    Corrector(zero(T), T(0.5), zero(T)), Drift(T(3)), Corrector(zero(T), -one(T), zero(T)),
    Drift(T(3)), Corrector(zero(T), T(0.5), zero(T))]

same_losses(a, b) = isnan.(a) == isnan.(b) && all(i -> allequal(isnan.(a[i, :])), axes(a, 1))

@testset "The packed kernel loses the particles the CPU loses" begin
    for T in (Float64, Float32)
        beam = Beam(T(3e9))
        line = Lattice(returning_line(T))
        start = T[1e-3 0 0 0 0 0; -0.9 0 0 0 0 0; -1.9 0 0 0 0 0]
        out = track!(copy(start), GPULattice(line, beam; dtype=T))
        @test all(isnan, out[1, :]) && all(isnan, out[3, :])
        @test out[2, 1] ≈ T(-0.9)
        @test isequal(isnan.(out), isnan.(track!(copy(start), line, beam)))

        # the same in a parameter sweep, for a varied and an unvaried element
        sweep = ParamSweepLattice(GPULattice(line, beam; dtype=T), [(2, 1, T[3, 1.5, 3])])
        swept = param_sweep_linepass!(similar(start), start[[1, 1, 2], :], sweep)
        @test all(isnan, swept[1, :]) && !any(isnan, swept[2:3, :])
    end

    # every element, for electrons and for protons slow enough to be stopped
    T = Float64
    for beam in (Beam(3e9), Beam(kinetic=20e6, mass=M_PROTON, charge=1.0))
        elements = vcat(supported_gpu_elements(T, beam.energy),
                        [StrongThinGaussianBeam(-1e-6, 1e-4, 1e-4),
                         StrongThinGaussianBeam(-1e-6, 2e-4, 1e-4)])
        for e in elements
            lat = Lattice(AbstractElement[Marker(), e, Drift(0.5)]; periodic=true)
            coords = extreme_coordinates(T, 200)
            for nturns in (1, 2)
                cpu = track!(copy(coords), lat, beam; nturns=nturns)
                packed = track!(copy(coords), GPULattice(lat, beam; dtype=T); nturns=nturns)
                @test same_losses(cpu, packed)
                kept = .!isnan.(cpu)
                @test packed[kept] ≈ cpu[kept] rtol=1e-10
            end
        end
    end
end

@testset "Array shapes are checked before a kernel runs" begin
    beam = Beam(3e9)
    gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.3, 1.0)]; periodic=true), beam; dtype=Float64)
    for shape in ((3, 5), (3, 7), (6, 3), (0, 5), (3, 0))
        @test_throws ArgumentError track!(zeros(shape), gl)
        @test_throws ArgumentError batch_linepass!(zeros(shape), gl, 2)
    end
    @test track!(zeros(0, 6), gl) == zeros(0, 6)
end

@testset "Unsupported GPU elements are rejected" begin
    beam = Beam(3e9)
    @test_throws ArgumentError GPULattice(Lattice([Wiggler(0.4; lw=0.1, Bmax=0.2)]), beam)
    @test_throws ArgumentError GPULattice(Lattice([ExactSBend(0.4, 0.03)]), beam)
    @test_throws ArgumentError GPULattice(Lattice([DriftSC(0.4)]), beam)
    @test_throws ArgumentError GPULattice(Lattice([Drift(0.4; t1=ones(6))]), beam)
end
