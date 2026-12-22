using Test
using TrackPad
using StaticArrays
using Enzyme
Base.include(@__MODULE__, joinpath(@__DIR__, "convention_helpers.jl"))

@testset "TrackPad Enzyme Compatibility" begin
    # `USE_EXACT_HAMILTONIAN` is a compile-time constant (default true); the
    # loss branches of the kernels are typed like their regular return, so the
    # exact-Hamiltonian drift is differentiated directly. The frozen JuTrack
    # finite-difference references were taken on the same convention, so they
    # only apply while that constant is true.
    @test TrackPad.USE_EXACT_HAMILTONIAN

    function enzyme_fwd_derivative(f::Function, x::Float64)
        mode = Enzyme.set_runtime_activity(Enzyme.Forward)
        out = Enzyme.autodiff(
            mode,
            Enzyme.Const(f),
            Enzyme.Duplicated,
            Enzyme.Duplicated(x, 1.0),
        )
        deriv = out isa Tuple ? out[1] : out
        while !(deriv isa Number)
            if deriv isa NamedTuple
                deriv = first(values(deriv))
            elseif deriv isa Tuple
                deriv = deriv[1]
            else
                error("Unexpected Enzyme derivative container: $(typeof(deriv))")
            end
        end
        return deriv
    end

    beam = Beam(3.0e9)
    d = Drift(1.0; name="D")
    r0 = @SVector [1e-3, 2e-4, 5e-4, -1e-4, 0.0, 0.0]

    function loss_static(k::Float64)
        q = Quadrupole(0.4, k; name="Q", num_int_steps=8)
        lat = Lattice([d, q, d])
        r = linepass(lat, r0, beam)
        return r[1]
    end

    k0 = 0.6
    h = 1e-6
    fd_static = (loss_static(k0 + h) - loss_static(k0 - h)) / (2h)
    # JuTrack: DRIFT(1.0), SBEND(len=0.4, angle=0, PolynomB=[0, k, 0, 0]),
    # DRIFT(1.0), same central difference in k about 0.6.
    fd_static_jt = jutrack_reference("enzyme/fd_static")
    grad_static = enzyme_fwd_derivative(loss_static, k0)
    @test isapprox(fd_static, fd_static_jt; atol=1e-9)
    @test isfinite(grad_static)
    @test isapprox(grad_static, fd_static_jt; rtol=1e-5, atol=1e-7)

    t = Time()
    q0 = Quadrupole(0.4, 0.6; name="QTD", num_int_steps=8)
    qtd = timed(q0; k1=0.6 + 0.15 * sin(t))
    lat_td = Lattice([d, qtd, d])

    function loss_time(real_time::Float64)
        lat_now = materialize_lattice(lat_td; time=real_time, turn=3)
        r = linepass(lat_now, r0, beam)
        return r[1]
    end

    t0 = 0.3
    fd_time = (loss_time(t0 + h) - loss_time(t0 - h)) / (2h)
    # Same JuTrack line, differenced in the time that sets k = 0.6 + 0.15 sin(t).
    fd_time_jt = jutrack_reference("enzyme/fd_time")
    grad_time = enzyme_fwd_derivative(loss_time, t0)
    @test isapprox(fd_time, fd_time_jt; atol=1e-9)
    @test isfinite(grad_time)
    @test abs(grad_time) > 1e-10
    @test sign(grad_time) == sign(fd_time_jt)
    ratio = abs(grad_time / fd_time_jt)
    @test 0.2 <= ratio <= 2.0
end

@testset "Batched Enzyme tracking derivatives" begin
    T = Float64
    beam = Beam(T(3e9))
    lat = Lattice([
        Drift(T(0.4)),
        Sextupole(T(0.2), T(1.1); num_int_steps=4),
        Quadrupole(T(0.3), T(0.7); num_int_steps=4),
        Drift(T(0.6)),
    ])
    gl = GPULattice(lat, beam; dtype=T)
    coordinates = T[
         8e-4   2e-4   6e-4  -1.5e-4   1e-4  -2e-4
        -5e-4  -1e-4   3e-4   1.0e-4  -2e-4   1e-4
         2e-4   0.5e-4 -4e-4  0.7e-4   0.0    3e-4
    ]
    original = copy(coordinates)
    n_particles = size(coordinates, 1)

    function tracked(input)
        output = copy(input)
        batch_linepass!(output, gl)
        return output
    end

    jacobian = zeros(T, n_particles, 6, 6)
    @test batch_jacobian!(jacobian, coordinates, gl) === jacobian
    @test coordinates == original
    @test all(isfinite, jacobian)

    jacobian_step = T(1e-6)
    for input_coordinate in 1:6
        plus = copy(coordinates)
        minus = copy(coordinates)
        plus[:, input_coordinate] .+= jacobian_step
        minus[:, input_coordinate] .-= jacobian_step
        finite_difference = (tracked(plus) .- tracked(minus)) ./ (2jacobian_step)
        @test isapprox(
            jacobian[:, :, input_coordinate],
            finite_difference;
            rtol=2e-7,
            atol=2e-9,
        )
    end

    vectors = T[
         0.7  -0.2   0.1   0.4  -0.3   0.2
        -0.4   0.6  -0.2   0.1   0.5  -0.3
         0.2   0.1   0.5  -0.6   0.3   0.4
    ]
    second_order_step = T(1e-5)
    product = zeros(T, n_particles, 6, 6)
    @test batch_hessian_vector_product!(
        product,
        coordinates,
        vectors,
        gl;
        step=second_order_step,
    ) === product
    @test coordinates == original
    @test all(isfinite, product)

    # Contract H*v with v and compare with a second directional difference
    # of the primal tracking map.
    primal_step = T(1e-4)
    plus = coordinates .+ primal_step .* vectors
    minus = coordinates .- primal_step .* vectors
    second_directional = (
        tracked(plus) .- T(2) .* tracked(coordinates) .+ tracked(minus)
    ) ./ primal_step^2
    contracted = dropdims(sum(product .* reshape(vectors, n_particles, 1, 6); dims=3); dims=3)
    @test isapprox(contracted, second_directional; rtol=2e-4, atol=2e-6)

    hessian = zeros(T, n_particles, 6, 6, 6)
    @test batch_hessian!(
        hessian,
        coordinates,
        gl;
        step=second_order_step,
    ) === hessian
    @test coordinates == original
    @test all(isfinite, hessian)
    @test hessian == permutedims(hessian, (1, 2, 4, 3))

    reconstructed = dropdims(
        sum(hessian .* reshape(vectors, n_particles, 1, 1, 6); dims=4);
        dims=4,
    )
    @test isapprox(reconstructed, product; rtol=2e-7, atol=2e-9)

    @test_throws DimensionMismatch batch_jacobian!(zeros(T, n_particles, 6, 5), coordinates, gl)
    @test_throws DimensionMismatch batch_hessian_vector_product!(
        product,
        coordinates,
        zeros(T, n_particles, 5),
        gl,
    )
    @test_throws ArgumentError batch_hessian!(hessian, coordinates, gl; step=0.0)
    @test_throws ArgumentError batch_hessian!(
        hessian,
        coordinates,
        gl;
        method=:nested_forward,
    )
end

@testset "Enzyme through space charge" begin
    using Random, LinearAlgebra
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    rng = MersenneTwister(11)
    X = randn(rng, 300, 6) .* [1.5e-3 1e-4 0.6e-3 1e-4 0.2 1e-3]
    sc = SpaceCharge25D(2.0, 2e11; pipe_radius = 0.04)
    line = Lattice(AbstractElement[Drift(1.0), sc, Quadrupole(0.3, 1.2), Drift(1.0)])
    flat = freeze_space_charge(line, X, proton)
    fr = flat.elements[2]
    mode = Enzyme.set_runtime_activity(Enzyme.Forward)
    unit(j, T = Float64) = SVector{6,T}(ntuple(k -> k == j ? one(T) : zero(T), 6))

    # Frozen moments: the 6x6 map of the line by forward mode equals the
    # Taylor map (whose field comes from the quadrature, < 1e-8 relative).
    orb = SVector(fr.xc + 1e-4, 1e-5, fr.yc - 2e-4, 0.0, fr.zc + 0.05, 1e-4)
    J = zeros(6, 6)
    for j in 1:6
        d = Enzyme.autodiff(mode, Enzyme.Const(r -> linepass(flat, r, proton)), Enzyme.Duplicated(orb, unit(j)))[1]
        J[:, j] = d
    end
    Jt = TrackPad._tpsa_linear(r -> linepass(flat, r, proton), orb)[2]
    @test norm(J - Jt) <= 1e-7 * norm(Jt)
    Js = [0 1 0 0 0 0; -1 0 0 0 0 0; 0 0 0 1 0 0; 0 0 -1 0 0 0; 0 0 0 0 0 1; 0 0 0 0 -1 0]
    @test norm(J' * Js * J - Js) <= 1e-10 * norm(J)^2

    # Derivative with respect to an element parameter (the strength K).
    function px_out(K)
        e = FrozenSpaceCharge25D(K, fr.sigx, fr.sigy, fr.sigz; xc = fr.xc, yc = fr.yc, zc = fr.zc, g = fr.g)
        lat = Lattice(AbstractElement[Drift(1.0), e, Drift(1.0)])
        return linepass(lat, orb, proton)[2]
    end
    dK = Enzyme.autodiff(mode, Enzyme.Const(px_out), Enzyme.Duplicated(fr.K, 1.0))[1]
    h = 1e-3 * fr.K
    @test isapprox(dK, (px_out(fr.K + h) - px_out(fr.K - h)) / 2h; rtol = 1e-8)

    # The collective element: moving one particle moves the bunch moments and
    # so every other particle's kick. Forward mode through track! on the whole
    # bunch, against central differences.
    f!(c) = (track!(c, line, proton); nothing)
    c = copy(X)
    dc = zeros(size(X))
    dc[5, 1] = 1.0
    Enzyme.autodiff(mode, Enzyme.Const(f!), Enzyme.Const, Enzyme.Duplicated(c, dc))
    hx = 1e-9
    Xp = copy(X); Xp[5, 1] += hx
    Xm = copy(X); Xm[5, 1] -= hx
    fd = (track(line, Xp, proton) - track(line, Xm, proton)) / 2hx
    @test norm(dc - fd) <= 1e-6 * norm(fd)
    @test abs(dc[6, 2]) > 0      # coupling to another particle through the moments

    # Batched derivatives track every row on its own: no bunch, no collective kick.
    @test_throws ArgumentError batch_jacobian!(zeros(300, 6, 6), X, GPULattice(line, proton; dtype=Float64))
    Jb = batch_jacobian!(zeros(1, 6, 6), Matrix(collect(orb)'), GPULattice(flat, proton; dtype=Float64))
    @test Jb[1, :, :] ≈ J rtol = 1e-10
end
