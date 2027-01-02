using Test
using TrackPad
using CUDA
using Enzyme

CUDA.functional(true) || error("CUDA is not functional on this host")
CUDA.allowscalar(false)

include(joinpath(@__DIR__, "verify_gpu.jl"))

function test_device_parity(actual, expected; rtol, atol, label)
    errors = abs.(actual .- expected)
    limits = atol .+ rtol .* abs.(expected)
    max_error, index = findmax(errors)
    @info "$label parity" max_error index expected=expected[index] actual=actual[index]
    @test all(errors .<= limits)
end

function run_cuda_case(::Type{T}) where T
    beam = Beam(T(3e9))
    lat = Lattice(supported_gpu_elements(T, beam.energy); periodic=true)
    coords0 = initial_coordinates(T, 4096)
    backend = CUDA.CUDABackend()

    gl_cpu = GPULattice(lat, beam; dtype=T)
    gl_cuda = gpu_adapt(lat, beam, backend; dtype=T)
    @test gl_cuda.elem_types isa CUDA.CuArray
    @test gl_cuda.fparams isa CUDA.CuArray
    @test gl_cuda.iparams isa CUDA.CuArray

    expected = copy(coords0)
    batch_linepass!(expected, gl_cpu)
    coords_cuda = CUDA.CuArray(coords0)
    CUDA.@sync batch_linepass!(coords_cuda, gl_cuda)
    actual = Array(coords_cuda)
    atol = T === Float32 ? T(2e-6) : T(2e-13)
    rtol = T === Float32 ? T(2e-5) : T(2e-12)
    test_device_parity(actual, expected; rtol=rtol, atol=atol, label="$T linepass")

    expected_ring = copy(coords0)
    track!(expected_ring, gl_cpu; nturns=3)
    coords_cuda = CUDA.CuArray(coords0)
    CUDA.@sync track!(coords_cuda, gl_cuda; nturns=3)
    test_device_parity(Array(coords_cuda), expected_ring;
                       rtol=3rtol, atol=3atol, label="$T multi-turn")

    strengths = CUDA.CuArray(collect(T, range(T(0.4), T(0.8); length=128)))
    drift_lengths = CUDA.CuArray(collect(T, range(T(0.6), T(0.8); length=128)))
    qlat = Lattice([Quadrupole(T(0.3), T(0.4); num_int_steps=4), Drift(T(0.7))])
    qgl_cuda = gpu_adapt(qlat, beam, backend; dtype=T)
    sweep_cuda = ParamSweepLattice(qgl_cuda, [
        (1, 2, strengths),
        (2, 1, drift_lengths),
    ])
    @test sweep_cuda.fparams === qgl_cuda.fparams
    @test sweep_cuda.variation_index isa CUDA.CuArray
    @test sweep_cuda.varied_elements isa CUDA.CuArray
    @test sweep_cuda.variation_values isa CUDA.CuArray
    @test size(sweep_cuda.variation_values) == (128, 2)
    input_cpu = initial_coordinates(T, 128)
    input_cuda = CUDA.CuArray(input_cpu)
    output_cuda = CUDA.zeros(T, 128, 6)
    CUDA.@sync param_sweep_linepass!(output_cuda, input_cuda, sweep_cuda)

    qgl_cpu = GPULattice(qlat, beam; dtype=T)
    sweep_cpu = ParamSweepLattice(qgl_cpu, [
        (1, 2, Array(strengths)),
        (2, 1, Array(drift_lengths)),
    ])
    output_cpu = similar(input_cpu)
    param_sweep_linepass!(output_cpu, input_cpu, sweep_cpu)
    test_device_parity(Array(output_cuda), output_cpu;
                       rtol=rtol, atol=atol, label="$T parameter sweep")

    grid_strengths = T[0.4, 0.6, 0.8]
    grid_lengths = T[0.5, 0.7]
    grid_cuda = ParamSweepLattice(
        qgl_cuda,
        [(1, 2, grid_strengths), (2, 1, grid_lengths)];
        mode=:cartesian,
    )
    grid_cpu = ParamSweepLattice(
        qgl_cpu,
        [(1, 2, grid_strengths), (2, 1, grid_lengths)];
        mode=:cartesian,
    )
    grid_input_cpu = initial_coordinates(T, 6)
    grid_input_cuda = CUDA.CuArray(grid_input_cpu)
    grid_output_cuda = CUDA.zeros(T, 6, 6)
    grid_output_cpu = similar(grid_input_cpu)
    CUDA.@sync param_sweep_linepass!(grid_output_cuda, grid_input_cuda, grid_cuda)
    param_sweep_linepass!(grid_output_cpu, grid_input_cpu, grid_cpu)
    test_device_parity(Array(grid_output_cuda), grid_output_cpu;
                       rtol=rtol, atol=atol, label="$T Cartesian parameter sweep")

    uploaded_sweep = gpu_adapt(sweep_cpu, backend)
    @test uploaded_sweep.fparams isa CUDA.CuArray
    @test uploaded_sweep.variation_index isa CUDA.CuArray
    @test uploaded_sweep.varied_elements isa CUDA.CuArray
    @test uploaded_sweep.variation_values isa CUDA.CuArray
end

@testset "CUDA A100 parity" begin
    @test CUDA.capability(CUDA.device()) >= v"8.0"
    run_cuda_case(Float32)
    run_cuda_case(Float64)
end

@testset "CUDA low energy" begin
    beam = Beam(kinetic=350e3)
    edge = (fint1=0.5, fint2=0.5, gap=0.05)
    ring = Lattice(AbstractElement[
        RFCavity(0.1, 1e5, 500e6, 2e-3; energy=beam.energy, charge=-1.0),
        Solenoid(0.2, 2.0), Corrector(0.1, 1e-4, -1e-4),
        SBend(0.3, 0.1, 0.05, 0.05; edge...),
        SBend(0.3, 0.1, 0.05, 0.05; edge..., fringe_bend_entrance=2, fringe_bend_exit=3)])
    for (T, tol) in ((Float32, 1e-5), (Float64, 1e-12))
        coords = initial_coordinates(T, 4096)
        expected = track!(copy(coords), GPULattice(ring, beam; dtype=T))
        device = CUDA.CuArray(coords)
        CUDA.@sync track!(device, gpu_adapt(ring, beam, CUDA.CUDABackend(); dtype=T))
        @test all(maximum(abs, Array(device) - expected; dims=1) .<= tol .* maximum(abs, expected; dims=1))
    end
end

@testset "CUDA loses the particles the CPU loses" begin
    for T in (Float32, Float64), beam in (Beam(3e9), Beam(kinetic=20e6, mass=M_PROTON, charge=1.0))
        for elements in (returning_line(T), supported_gpu_elements(T, T(beam.energy)))
            lat = Lattice(AbstractElement[elements...]; periodic=true)
            # the last particle is kept, by the first line as the only one of the slow protons
            coords = vcat(extreme_coordinates(T, 2000), T[-0.9 0 0 0 0 0])
            expected = track!(copy(coords), GPULattice(lat, beam; dtype=T); nturns=2)
            device = CUDA.CuArray(coords)
            CUDA.@sync track!(device, gpu_adapt(lat, beam, CUDA.CUDABackend(); dtype=T); nturns=2)
            # a particle within rounding of a limit may fall on either side
            @test count(isnan.(Array(device)) .!= isnan.(expected)) <= (T === Float32 ? 12 : 0)
            @test any(isnan, expected) && !all(isnan, expected)
        end
    end
end

@testset "CUDA beam-beam" begin
    beam = Beam(3e9)
    # both signs of y, and both aspect ratios: wide, tall and round
    ring = Lattice(AbstractElement[
        StrongThinGaussianBeam(1e-7, 1.2e-4, 4e-5; yoffset=1e-5), Drift(0.1),
        StrongThinGaussianBeam(1e-7, 4e-5, 1.2e-4), Drift(0.1),
        StrongThinGaussianBeam(1e-7, 1e-4, 1e-4)])
    for (T, tol) in ((Float32, 1e-5), (Float64, 1e-12))
        coords = initial_coordinates(T, 4096)
        expected = track!(copy(coords), GPULattice(ring, beam; dtype=T))
        device = CUDA.CuArray(coords)
        CUDA.@sync track!(device, gpu_adapt(ring, beam, CUDA.CUDABackend(); dtype=T))
        @test all(maximum(abs, Array(device) - expected; dims=1) .<= tol .* maximum(abs, expected; dims=1))
    end
end

@testset "CUDA A100 Enzyme derivatives" begin
    T = Float64
    n = 64
    beam = Beam(T(3e9))
    lat = Lattice([
        Drift(T(0.4)),
        Sextupole(T(0.2), T(1.1); num_int_steps=4),
        Quadrupole(T(0.3), T(0.7); num_int_steps=4),
        Drift(T(0.6)),
    ])
    coordinates_cpu = initial_coordinates(T, n)
    coordinates_cuda = CUDA.CuArray(coordinates_cpu)
    gl_cpu = GPULattice(lat, beam; dtype=T)
    gl_cuda = gpu_adapt(lat, beam, CUDA.CUDABackend(); dtype=T)

    jacobian_cpu = zeros(T, n, 6, 6)
    jacobian_cuda = CUDA.zeros(T, n, 6, 6)
    batch_jacobian!(jacobian_cpu, coordinates_cpu, gl_cpu)
    CUDA.@sync batch_jacobian!(jacobian_cuda, coordinates_cuda, gl_cuda)
    test_device_parity(
        Array(jacobian_cuda),
        jacobian_cpu;
        rtol=T(3e-12),
        atol=T(3e-13),
        label="Float64 Enzyme Jacobian",
    )

    vectors_cpu = initial_coordinates(T, n)
    vectors_cpu .*= T(500)
    vectors_cuda = CUDA.CuArray(vectors_cpu)
    product_cpu = zeros(T, n, 6, 6)
    product_cuda = CUDA.zeros(T, n, 6, 6)
    derivative_step = T(1e-5)
    batch_hessian_vector_product!(
        product_cpu,
        coordinates_cpu,
        vectors_cpu,
        gl_cpu;
        step=derivative_step,
    )
    CUDA.@sync batch_hessian_vector_product!(
        product_cuda,
        coordinates_cuda,
        vectors_cuda,
        gl_cuda;
        step=derivative_step,
    )
    test_device_parity(
        Array(product_cuda),
        product_cpu;
        rtol=T(2e-8),
        atol=T(2e-9),
        label="Float64 Enzyme Hessian-vector product",
    )

    hessian_cpu = zeros(T, n, 6, 6, 6)
    hessian_cuda = CUDA.zeros(T, n, 6, 6, 6)
    batch_hessian!(hessian_cpu, coordinates_cpu, gl_cpu; step=derivative_step)
    CUDA.@sync batch_hessian!(
        hessian_cuda,
        coordinates_cuda,
        gl_cuda;
        step=derivative_step,
    )
    hessian_actual = Array(hessian_cuda)
    test_device_parity(
        hessian_actual,
        hessian_cpu;
        rtol=T(2e-8),
        atol=T(2e-9),
        label="Float64 Enzyme Hessian",
    )
    @test hessian_actual == permutedims(hessian_actual, (1, 2, 4, 3))
end

@testset "CUDA gradient with respect to the lattice" begin
    beam = Beam(3e9)
    ring = Lattice(AbstractElement[
        Quadrupole(0.25, 1.2), Drift(0.5), SBend(0.5, 0.1, 0.02, 0.03), Sextupole(0.1, 5.0),
        Octupole(0.1, 50.0), Solenoid(0.2, 0.3), Quadrupole(0.25, -1.2), Corrector(0.1, 1e-5, 2e-5),
        RFCavity(0.1, 1e6, 5e8; energy=3e9, charge=-1.0), StrongThinGaussianBeam(1e-7, 2e-3, 1e-3), Drift(0.5)]; periodic=true)
    parameters = [(i, slot) for i in 1:length(ring) for slot in (1, 2, 3)]
    for (T, tol) in ((Float64, 1e-10), (Float32, 1e-3))
        coordinates = initial_coordinates(T, 5000)
        coordinates[17, 1] = 1.5                              # lost
        dloss(final) = 2 .* final .+ T(1e-3)
        expected = batch_gradient!(dloss, zeros(T, length(parameters)), coordinates,
                                   GPULattice(ring, beam; dtype=T), parameters; nturns=5)
        gl = gpu_adapt(ring, beam, CUDA.CUDABackend(); dtype=T)
        @test count(!iszero, expected) >= 20 && all(isfinite, expected)
        on_host(final) = 2 .* Array(final) .+ 1e-3             # Float64 also for Float32
        for (gradient, batch_size, dloss) in ((zeros(T, length(parameters)), nothing, dloss),
                                              (CUDA.zeros(T, length(parameters)), 1234, on_host))
            batch_gradient!(dloss, gradient, CUDA.CuArray(coordinates), gl, parameters; nturns=5, batch_size=batch_size)
            @test maximum(abs, Array(gradient) - expected) <= tol * maximum(abs, expected)
        end
        # all these elements in a Jacobian, too; the cavity was an error
        jacobian = batch_jacobian!(CUDA.zeros(T, 5000, 6, 6), CUDA.CuArray(coordinates), gl)
        reference = batch_jacobian!(zeros(T, 5000, 6, 6), coordinates, GPULattice(ring, beam; dtype=T))
        @test isnan.(Array(jacobian)) == isnan.(reference)
        @test maximum(abs, filter(!isnan, Array(jacobian) - reference)) <= tol * maximum(abs, filter(!isnan, reference))
    end
end
