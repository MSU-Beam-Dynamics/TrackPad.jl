using Test
using TrackPad
using StaticArrays
using Enzyme
using PolySeries

# Gradients of the spin functions in forward and reverse mode against finite differences. The
# simplest call of each is an example in its docstring, which `verify_enzyme_docs.jl` runs.

# Enzyme rejects a function that captures arrays, so these are constants.
const SPIN_BEAM = Beam(3e9)
const SPIN_BUNCH = [1e-3 * sin(1.7i * j + 0.3j) for i in 1:5, j in 1:6]
const SPIN_START = [cos(i + 1.9j) for i in 1:5, j in 1:3]
const SPIN_WEIGHTS = [0.3 + sin(1.3i + j) for i in 1:5, j in 1:3]
const SPIN_POINT = SVector(1e-3, 2e-4, 5e-4, -1e-4, 1e-3, 2e-4)
const SPIN_WEIGHTS_3 = SMatrix{3,3}([0.3 + sin(1.3i + j) for i in 1:3, j in 1:3])

function roll_matrix(angle)
    R = zeros(6, 6)
    R[1, 1] = R[2, 2] = R[3, 3] = R[4, 4] = cos(angle)
    R[1, 3] = R[2, 4] = sin(angle)
    R[3, 1] = R[4, 2] = -sin(angle)
    R[5, 5] = R[6, 6] = 1
    return SMatrix{6,6}(R)
end
const SPIN_ROLL = roll_matrix(0.1)

spin_ring(p; rad=0) = Lattice(AbstractElement[
    Quadrupole(0.25, p[1]; rad=rad), Drift(0.5), SBend(1.0, 0.3; rad=rad), Corrector(0.0, 0.0, p[3]),
    Drift(0.5), Quadrupole(0.25, p[2]), Sextupole(0.1, 5.0), Drift(1.0)]; periodic=true)
const SPIN_P = [1.2, -1.2, 1e-4]

spin_sum(lat; kwargs...) = sum(SPIN_WEIGHTS .* track_spin!(
    copy(SPIN_BUNCH), copy(SPIN_START), lat, SPIN_BEAM; nturns=3, kwargs...)[2])

function spin_difference(f, p; step=1e-3)
    return map(eachindex(p)) do i
        h = step * abs(p[i])
        value(s) = (q = copy(p); q[i] += s * h; f(q))
        (8 * (value(1) - value(-1)) - (value(2) - value(-2))) / 12h
    end
end

function check_spin_gradient(f, p; rtol, modes=(Enzyme.Forward, Enzyme.Reverse), step=1e-3)
    difference = spin_difference(f, p; step=step)
    for mode in modes
        derivative = Enzyme.gradient(Enzyme.set_runtime_activity(mode), f, p)[1]
        @test collect(derivative) ≈ difference rtol=rtol
    end
end

@testset "Enzyme through spin tracking" begin
    @testset "threads" begin
        check_spin_gradient(p -> spin_sum(spin_ring(p); threaded=true), SPIN_P; rtol=1e-8)
    end
    @testset "quantum excitation and spin flips" begin
        check_spin_gradient(p -> spin_sum(spin_ring(p; rad=2); radiation_seed=3,
                                          sokolov_ternov=:average), SPIN_P; rtol=1e-8)
    end
    @testset "beam energy and anomaly" begin
        f(p) = sum(SPIN_WEIGHTS .* track_spin!(copy(SPIN_BUNCH), copy(SPIN_START), spin_ring(SPIN_P),
                                               Beam(p[1] * 1e9; anomaly=p[2] * 1e-3))[2])
        check_spin_gradient(f, [3.0, 1.16]; rtol=1e-8)
    end
    @testset "time-dependent elements" begin
        ring(p) = Lattice(AbstractElement[
            timed(Quadrupole(0.25, 1.2); k1=p[1] * (1 + 0.1 * sin(Time()))), Drift(0.5),
            timed(SBend(1.0, 0.3); e1=p[2] * Time()), Drift(0.5)]; periodic=true)
        check_spin_gradient(p -> spin_sum(ring(p); time=0.3, dt_turn=0.2), [1.2, 0.4]; rtol=1e-8)
        # Reverse mode returned zero for this one, without an error.
        one_magnet(p) = Lattice(AbstractElement[
            timed(Quadrupole(0.25, 1.2); k1=p[1] + p[2] * sin(Time())), Drift(1.0)]; periodic=true)
        check_spin_gradient(p -> spin_sum(one_magnet(p); time=0.3), [1.2, 0.4]; rtol=1e-8)
    end
end

@testset "Enzyme through the spin map" begin
    @testset "tilted magnets" begin
        element(p) = Lattice(AbstractElement[
            Quadrupole(0.25, p[1]; r1=SPIN_ROLL, r2=SPIN_ROLL'),
            SBend(1.0, p[2]; r1=SPIN_ROLL', r2=SPIN_ROLL)])
        check_spin_gradient(p -> sum(SPIN_WEIGHTS_3 .* spin_map(element(p), SPIN_POINT, SPIN_BEAM)[2]),
                            [1.2, 0.3]; rtol=1e-8)
    end
    @testset "Taylor map" begin
        coefficient(series) = PolySeries.element(series, [1, 0, 0, 0, 0, 0])
        map_of(p) = spin_map(Lattice(AbstractElement[Quadrupole(0.25, p[1]; fringe_entrance=1)]),
                             polyseries_variables(SPIN_POINT; order=1), SPIN_BEAM)[2]
        check_spin_gradient(p -> coefficient(map_of(p)[1, 3]), [1.2]; rtol=1e-7,
                            modes=(Enzyme.Forward,))
    end
end

@testset "Enzyme through the spin on the closed orbit" begin
    @testset "off momentum, in a ring that radiates" begin
        function f(p)
            spin = closed_orbit_spin(spin_ring(p; rad=1), SPIN_BEAM; dp=1e-3)
            return spin.tune + spin.n0[1, 1] + spin.n0[3, 3]
        end
        # the orbit is found to 1e-10, which limits the differences
        check_spin_gradient(f, SPIN_P; rtol=1e-4, step=1e-2)
    end
    @testset "polarization" begin
        ring(p) = Lattice(AbstractElement[
            Quadrupole(0.25, p[1]), Drift(0.5), ExactSBend(1.0, 0.3), Corrector(0.0, 0.0, 1e-3),
            Drift(0.5), Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
        check_spin_gradient(p -> radiative_polarization(ring(p), SPIN_BEAM).polarization, [1.2];
                            rtol=1e-5, step=2.5e-3, modes=(Enzyme.Forward,))
    end
end
