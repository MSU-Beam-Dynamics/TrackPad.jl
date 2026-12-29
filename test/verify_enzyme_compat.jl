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
