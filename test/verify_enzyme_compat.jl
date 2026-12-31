using Test
using TrackPad
using StaticArrays
using Enzyme
using PolySeries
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

# Enzyme rejects a function that captures arrays, so these are constants.
const THREADED_BUNCH = [1e-3 * sin(1.7i * j + 0.3j) for i in 1:9, j in 1:6]
const THREADED_WEIGHTS = [0.3 + sin(1.3i + j) for i in 1:9, j in 1:6]
threaded_ring(p) = Lattice(AbstractElement[
    Quadrupole(0.25, p[1]), Drift(1.0), Sextupole(0.1, p[3]),
    Quadrupole(0.25, p[2]), Drift(1.0)]; periodic=true)
threaded_sum(p, threaded) = sum(THREADED_WEIGHTS .* track!(
    copy(THREADED_BUNCH), threaded_ring(p), Beam(3e9); nturns=4, threaded=threaded))

@testset "Enzyme through threaded tracking" begin
    # The turn number must not be a counter that is updated around the threaded loop: Julia
    # keeps it in an untyped box, and Enzyme cannot compile that on Julia 1.13.
    p = [1.2, -1.2, 20.0]
    difference = map(1:3) do i
        h = 1e-3 * abs(p[i])
        value(s) = (q = copy(p); q[i] += s * h; threaded_sum(q, false))
        (8 * (value(1) - value(-1)) - (value(2) - value(-2))) / 12h
    end
    for mode in (Enzyme.Forward, Enzyme.Reverse)
        derivative = Enzyme.gradient(Enzyme.set_runtime_activity(mode),
                                     q -> threaded_sum(q, true), p)[1]
        @test collect(derivative) ≈ difference rtol=1e-8
    end
end

const REBUILT_POINT = SVector(1e-3, 2e-4, 5e-4, -1e-4, 1e-3, 2e-4)
function roll_matrix(angle)
    R = zeros(6, 6)
    R[1, 1] = R[2, 2] = R[3, 3] = R[4, 4] = cos(angle)
    R[1, 3] = R[2, 4] = sin(angle)
    R[3, 1] = R[4, 2] = -sin(angle)
    R[5, 5] = R[6, 6] = 1
    return SMatrix{6,6}(R)
end
const REBUILT_ROLL = roll_matrix(0.1)
const REBUILT_ROLLS = (Matrix(REBUILT_ROLL), Matrix(REBUILT_ROLL'))

@testset "Enzyme through elements that are rebuilt" begin
    # Time-dependent elements, for example, are replaced by those of the moment. In reverse mode
    # this was an error, or for "threaded, one magnet" a gradient of zero without an error.
    ramp(p) = Lattice(AbstractElement[
        timed(Quadrupole(0.25, 1.2); k1=p[1] * (1 + 0.1 * sin(Time()))), Drift(1.0),
        timed(SBend(1.0, 0.1); e1=p[2] * Time()), Drift(1.0)]; periodic=true)
    one_magnet(p) = Lattice(AbstractElement[
        timed(Quadrupole(0.25, 1.2); k1=p[1] + p[2] * sin(Time())), Drift(1.0)])
    misaligned(p) = Lattice(AbstractElement[
        Quadrupole(0.25, p[1]; r1=REBUILT_ROLL, r2=REBUILT_ROLL', t1=SVector(1e-4, 0.0, p[2] * 1e-3, 0.0, 0.0, 0.0)),
        Drift(1.0)])
    rolled(p) = Lattice(AbstractElement[
        Quadrupole(0.25, p[1]; r1=REBUILT_ROLLS[1], r2=REBUILT_ROLLS[2]), SBend(1.0, p[2]), Drift(1.0)])
    cases = (
        "serial" => p -> track(ramp(p), REBUILT_POINT, Beam(3e9); time=0.3, nturns=3, dt_turn=0.2)[2],
        "threaded" => p -> sum(THREADED_WEIGHTS .* track!(copy(THREADED_BUNCH), ramp(p), Beam(3e9);
                                                       time=0.3, nturns=3, dt_turn=0.2, threaded=true)),
        "threaded, one magnet" => p -> track!(copy(THREADED_BUNCH), one_magnet(p), Beam(3e9);
                                              time=0.3, threaded=true)[1, 2],
        "materialize_lattice" =>
            p -> track(materialize_lattice(ramp(p); time=0.3), REBUILT_POINT, Beam(3e9))[2],
        "misaligned" => p -> track(misaligned(p), REBUILT_POINT, Beam(3e9))[2],
        "rolled, with ordinary matrices" => p -> track(rolled(p), REBUILT_POINT, Beam(3e9))[2])
    p = [1.2, 0.4]
    @testset "$name" for (name, f) in cases
        difference = map(1:2) do i
            h = 1e-3 * abs(p[i])
            value(s) = (q = copy(p); q[i] += s * h; f(q))
            (8 * (value(1) - value(-1)) - (value(2) - value(-2))) / 12h
        end
        for mode in (Enzyme.Forward, Enzyme.Reverse)
            @test collect(Enzyme.gradient(Enzyme.set_runtime_activity(mode), f, p)[1]) ≈ difference rtol=1e-8
        end
    end
end

@testset "The Jacobian of a lost particle is NaN" begin
    beam = Beam(3e9)
    # the first particle passes |x| = 1 in the first drift and returns to the axis
    lat = Lattice(AbstractElement[Corrector(0.0, 0.5, 0.0), Drift(3.0), Corrector(0.0, -1.0, 0.0),
                                  Drift(3.0), Corrector(0.0, 0.5, 0.0)])
    gl = GPULattice(lat, beam; dtype=Float64)
    coordinates = [1e-3 0 0 0 0 0; -0.9 0 0 0 0 0]
    jacobian = batch_jacobian!(zeros(2, 6, 6), coordinates, gl)
    @test all(isnan, jacobian[1, :, :])
    @test jacobian[2, :, :] ≈ transfer_map(lat, beam; reference=SVector{6}(coordinates[2, :])) atol=1e-6
    hessian = batch_hessian!(zeros(2, 6, 6, 6), coordinates, gl)
    @test all(isnan, hessian[1, :, :, :]) && all(isfinite, hessian[2, :, :, :])
end

@testset "Derivatives of the beam-beam kick far from the strong beam" begin
    # Field and derivatives at (0.8 n σx, -0.6 n σy), from the integral over the charge
    #   Ex = 2x ∫₀^∞ exp(-x²/(2σx²+q) - y²/(2σy²+q)) (2σx²+q)^(-3/2) (2σy²+q)^(-1/2) dq
    # and its derivatives in 40 digits: σx, σy, n, Ex, ∂Ex/∂x, ∂Ex/∂y, ∂Ey/∂y, ∂Ex/∂σx.
    reference = (
        (1.0e-4, 1.0e-4, 6, 2666.666626053387, -1.5555535824270686e6, 5.333331790028718e6, 1.5555566284230177e6, -651861.0205252871),
        (1.0e-4, 1.0e-4, 10, 1600.0, -560000.0, 1.92e6, 560000.0, -140800.0),
        (1.0e-4, 1.0e-4, 40, 400.0, -35000.0, 120000.0, 35000.0, -2200.0),
        (1.05e-4, 1.0e-4, 6, 2625.0913709396823, -1.6574148179793805e6, 4.957058319214917e6, 1.6574177189279033e6, -533910.3115559864),
        (1.05e-4, 1.0e-4, 10, 1576.0383666526013, -604418.3781429977, 1.7787328757220705e6, 604418.3781429977, -111372.073971035),
        (9.0e-5, 8.0e-6, 6, 4834.200438393698, -1.228513175302254e7, 1.9917779341897413e6, 1.228517405852183e7, 5.939594885982165e6),
        (9.0e-5, 8.0e-6, 40, 692.0285837915471, -238608.47098159156, 32050.42425381304, 238608.47098159156, 14755.409195519313),
        (8.0e-6, 9.0e-5, 6, 1010.3225705496028, 2.307973446401956e7, 9.074679652242895e6, -2.307969215852027e7, -1.0391413022252838e6),
        (8.0e-6, 9.0e-5, 40, 108.76498694194707, 412952.74798343703, 99806.21118048704, -412952.74798343703, -1095.595544196192))
    field(k) = (x, y, sx, sy) -> gaussian_beam_field(x, y, sx, sy)[k]
    forward(k, i, args) = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(field(k)), Enzyme.Duplicated,
        ntuple(j -> j == i ? Enzyme.Duplicated(args[j], 1.0) : Enzyme.Const(args[j]), 4)...)[1]
    reverse(k, args) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(field(k)), Enzyme.Active,
                                       Enzyme.Active.(args)...)[1]
    beam = Beam(3e9)
    amplitude = 1e-8
    for (sx, sy, n, Ex, Exx, Exy, Eyy, Exs) in reference
        args = (0.8 * n * sx, -0.6 * n * sy, sx, sy)
        first_order = 2 / hypot(args[1], args[2])^2
        @test field(1)(args...) ≈ Ex rtol=1e-13
        @test forward(1, 1, args) ≈ Exx atol=1e-12 * first_order
        @test forward(1, 2, args) ≈ Exy atol=1e-12 * first_order
        @test forward(2, 2, args) ≈ Eyy atol=1e-12 * first_order
        if sx != sy     # of the round beam, only both sizes together can change
            @test forward(1, 3, args) ≈ Exs atol=1e-11 * first_order * hypot(args[1], args[2]) / sx
        end
        @test collect(reverse(1, args)[1:2]) ≈ [Exx, Exy] atol=1e-12 * first_order

        # the same through the packed kernel, in the precision of a GPU
        lens = Lattice([StrongThinGaussianBeam(amplitude, sx, sy)])
        for (T, tol) in ((Float64, 1e-12), (Float32, 1e-5))
            J = batch_jacobian!(zeros(T, 1, 6, 6), T[args[1] 0 args[2] 0 0 0], GPULattice(lens, beam; dtype=T))
            @test J[1, [2, 4], [1, 3]] ≈ amplitude * [Exx Exy; Exy Eyy] atol=tol * amplitude * first_order
        end
    end
end

@testset "Enzyme through the Taylor map of a line" begin
    # Coefficients of a second-order map with respect to magnet strengths. The variables are
    # made outside of the function that Enzyme sees.
    beam = Beam(3e9)
    variables = polyseries_variables(Float64; order=2)
    function coefficient(k1, k2, variables, beam)
        line = Lattice(AbstractElement[Quadrupole(0.25, k1; num_int_steps=2), Drift(0.4),
                                       Sextupole(0.1, k2; num_int_steps=2), Drift(0.4)])
        return element(linepass(line, variables, beam)[2], [2, 0, 0, 0, 0, 0])
    end
    k1, k2 = 1.2, 6.0
    derivative(d1, d2) = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(coefficient),
        Enzyme.Duplicated, Enzyme.Duplicated(k1, d1), Enzyme.Duplicated(k2, d2),
        Enzyme.Const(variables), Enzyme.Const(beam))[1]
    f(a, b) = coefficient(a, b, variables, beam)
    h = 1e-4
    @test derivative(1.0, 0.0) ≈ (f(k1 + h, k2) - f(k1 - h, k2)) / 2h rtol=1e-7
    @test derivative(0.0, 1.0) ≈ (f(k1, k2 + h) - f(k1, k2 - h)) / 2h rtol=1e-7
end

# All operations of series that have a rule in ext/enzyme_series_rules.jl, on series and numbers.
function series_operations(p)
    x, y = CTPS(p[1], 1, 2, 4), CTPS(p[2], 2, 2, 4)
    a = p[1] * x * y - y / p[2] + (p[2] - x)^3 + (y + p[1]) * p[2]
    b = sqrt(2.0 + a * a) / (3.0 + x) - 2 / (1.5 + y * y) + inv(2.0 + x) + (-y)
    c = sin(a) * cosh(b) + cos(b) * sinh(a) + exp(a / 5) + log(4.0 + b * b) + tan(a / 9)
    d = asin(a / 9) - acos(b / 9) + atan(c / 9) + x^2 - y^1 * x^0 + (x - 1) + (1 + y) + (c + b)
    total = 0.0
    for (n, powers) in enumerate(([0, 0], [1, 0], [0, 1], [2, 1], [1, 3], [0, 4]))
        total += n * element(d, powers)
    end
    return total
end

@testset "Reverse mode through the operations of series" begin
    p = [0.3, 0.7]
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    h = 1e-3
    value(i, s) = (q = copy(p); q[i] += s * h; series_operations(q))
    difference(i) = (8 * (value(i, 1) - value(i, -1)) - (value(i, 2) - value(i, -2))) / 12h
    dp = zero(p)
    Enzyme.autodiff(mode, Enzyme.Const(series_operations), Enzyme.Active, Enzyme.Duplicated(copy(p), dp))
    @test dp ≈ difference.(1:2) rtol=1e-8

    # The rules read all coefficients of the weights. Memory that is not initialized can hold the
    # right value by chance, so the test is on the mask.
    rules = Base.get_extension(TrackPad, :TrackPadEnzymeExt)
    a, b = CTPS(0.4, 1, 2, 4), CTPS(0.7, 2, 2, 4)
    operations = Any[(f, a) for f in (-, inv, sqrt, exp, log, sin, cos, tan, asin, acos, atan, sinh, cosh)]
    append!(operations, [(f, x, y) for f in (+, -, *, /) for (x, y) in ((a, b), (a, 2.0), (2.0, b), (a, a))])
    append!(operations, Any[(*, a, 0.0), (*, 0.0, b), (/, 0.0, b), (^, a, 0), (^, a, 1), (^, a, 2), (^, a, 3)])
    for (f, operands...) in operations
        value, weights = rules._linearized(f, map(rules._dense, operands)...)
        @test all(s -> s isa Real || s.degree_mask[] == 0b11111, (value, weights...))
    end

    # two derivatives in one pass, and a series that does not depend on the parameters
    fixed = CTPS(0.4, 1, 2, 4)
    outputs!(out, p, fixed) = (s = fixed * p[1] / (2.0 + CTPS(p[2], 2, 2, 4));
                               out[1] = element(s, [1, 1]); out[2] = cst(s); nothing)
    seeds = ([1.0, 0.0], [0.0, 1.0]); gradients = (zero(p), zero(p))
    Enzyme.autodiff(mode, Enzyme.Const(outputs!), Enzyme.Const, Enzyme.BatchDuplicated(zeros(2), seeds),
                    Enzyme.BatchDuplicated(copy(p), gradients), Enzyme.Const(fixed))
    @test gradients[1] ≈ [-1 / 2.7^2, 2 * p[1] / 2.7^3]
    @test gradients[2] ≈ [0.4 / 2.7, -0.4 * p[1] / 2.7^2]
    @test fixed.c[1:3] == [0.4, 1.0, 0.0]
end

@testset "Reverse mode through the Taylor map of a tilted bend and a cavity" begin
    # A rotated element has its rotation in the map, which Enzyme failed on when written out.
    beam = Beam(3e9)
    c, s = cos(0.1), sin(0.1)
    tilt(s) = SMatrix{6,6}([c 0 s 0 0 0; 0 c 0 s 0 0; -s 0 c 0 0 0; 0 -s 0 c 0 0; 0 0 0 0 1 0; 0 0 0 0 0 1])
    r1, r2 = tilt(s), tilt(-s)
    function coefficients(p, beam, r1, r2)
        line = Lattice(AbstractElement[
            SBend(1.0, p[1], 0.05, p[2]; num_int_steps=1, r1=r1, r2=r2, t1=SVector(p[3], 0.0, 0.0, 0.0, 0.0, 0.0)),
            RFCavity(0.4, 1e6 * p[4], 5e8; energy=3e9, charge=-1.0)])
        m = tpsa_map(line, beam; order=2)
        return element(m[1], [0, 1, 0, 0, 0, 1]) + element(m[4], [1, 0, 1, 0, 0, 0]) + 1e3 * element(m[6], [0, 0, 0, 0, 2, 0])
    end
    p = [0.1, 0.05, 1e-3, 1.2]
    dp = zero(p)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(coefficients), Enzyme.Active,
                    Enzyme.Duplicated(copy(p), dp), Enzyme.Const(beam), Enzyme.Const(r1), Enzyme.Const(r2))
    h = 1e-3
    value(i, s) = (q = copy(p); q[i] += s * h; coefficients(q, beam, r1, r2))
    for i in 1:4
        @test dp[i] ≈ (8 * (value(i, 1) - value(i, -1)) - (value(i, 2) - value(i, -2))) / 12h rtol=1e-7
        @test abs(dp[i]) > 1e-4
    end
end
