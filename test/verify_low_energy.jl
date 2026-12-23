using Test
using TrackPad
using StaticArrays
using LinearAlgebra

# Finite-β0 behaviour of every magnet, against the equations of motion themselves.
# JuTrack parity is checked at β0 = 1, where a missing velocity term is invisible,
# and a map without it is still symplectic: neither test can see what this one does.

# Lorentz force in a frame of curvature h, integrated with RK4 in s. Momenta are in
# units of P0, b(x, y) = q(Bx, By, Bs)/P0, and z = s/β0 - ct with E conserved.
function lorentz_reference(r0, L, h, b, beti; n=500)
    E = beti + r0[6]
    P2 = 1 + 2 * r0[6] * beti + r0[6]^2
    function rhs(u)
        x, px, y, py, _ = u
        ps = sqrt(P2 - px^2 - py^2)
        bx, by, bs = b(x, y)
        g = (1 + h * x) / ps
        return SVector(g * px, h * ps + g * (py * bs - ps * by),
                       g * py, g * (ps * bx - px * bs), beti - g * E)
    end
    u = SVector(r0[1], r0[2], r0[3], r0[4], r0[5])
    ds = L / n
    for _ in 1:n
        k1 = rhs(u); k2 = rhs(u + ds / 2 * k1); k3 = rhs(u + ds / 2 * k2); k4 = rhs(u + ds * k3)
        u += ds / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return SVector(u..., r0[6])
end

# The solenoid's momenta are canonical at its ends and kinetic inside.
function solenoid_reference(r, L, ks, beti)
    a = SVector(r[1], r[2] + ks / 2 * r[3], r[3], r[4] - ks / 2 * r[1], r[5], r[6])
    q = lorentz_reference(a, L, 0.0, (x, y) -> (0.0, 0.0, ks), beti)
    return SVector(q[1], q[2] - ks / 2 * q[3], q[3], q[4] + ks / 2 * q[1], q[5], q[6])
end

const LOW_ENERGY_BEAMS = (Beam(kinetic=1e4), Beam(kinetic=350e3), Beam(kinetic=1e7), Beam(kinetic=5e9),
                          Beam(kinetic=4e8, mass=TrackPad.M_PROTON))

@testset "Magnets against the Lorentz force from 10 keV to 5 GeV" begin
    L, k1, k2, k3, ks, angle, hk, vk = 0.2, 0.7, 1.1, -3.0, 0.25, 0.05, 2e-3, -3e-3
    h = angle / L
    dipole = (x, y) -> (0.0, h, 0.0)
    straight(b) = (r, beti) -> lorentz_reference(r, L, 0.0, b, beti)
    curved = (r, beti) -> lorentz_reference(r, L, h, dipole, beti)
    quad = (x, y) -> (k1 * y, k1 * x, 0.0)
    # `atol` at the amplitude below: roundoff and integrator error for the exact
    # models, the neglected O(x'^2) terms for the expanded ones.
    cases = (
        ("Drift", Drift(L), straight((x, y) -> (0.0, 0.0, 0.0)), 1e-14),
        ("Quadrupole", Quadrupole(L, k1; num_int_steps=60), straight(quad), 1e-13),
        ("Sextupole", Sextupole(L, k2; num_int_steps=60),
            straight((x, y) -> (k2 * x * y, k2 / 2 * (x^2 - y^2), 0.0)), 1e-13),
        ("Octupole", Octupole(L, k3; num_int_steps=60),
            straight((x, y) -> (k3 / 6 * (3x^2 * y - y^3), k3 / 6 * (x^3 - 3x * y^2), 0.0)), 1e-13),
        ("ExactSBend", ExactSBend(L, angle; fringe_bend_entrance=0, fringe_bend_exit=0), curved, 1e-13),
        ("SBend", SBend(L, angle; num_int_steps=60), curved, 1e-6),
        ("LBend", LBend(L, angle), curved, 1e-6),
        ("LBend as a quadrupole", LBend(L, 0.0; K=k1), straight(quad), 1e-8),
        ("Solenoid", Solenoid(L, ks), (r, beti) -> solenoid_reference(r, L, ks, beti), 1e-8),
        ("Corrector", Corrector(L, hk, vk), straight((x, y) -> (vk / L, -hk / L, 0.0)), 1e-8),
    )
    for (name, elem, reference, atol) in cases, beam in LOW_ENERGY_BEAMS
        beti = 1 / beam.beta
        # an off-energy particle on the axis: the velocity slip L δE/(βγ)² alone
        r = SVector(0.0, 0.0, 0.0, 0.0, 0.0, 1e-3)
        @test pass!(elem, r, beti)[5] ≈ reference(r, beti)[5] atol = 2e-11
        r = SVector(2e-3, 2e-3, 2e-3, 2e-3, 1e-3, 2e-3)
        @test pass!(elem, r, beti) ≈ reference(r, beti) atol = atol
    end
end

@testset "Transverse motion depends on the momentum, not on the speed" begin
    edge = (fint1=0.5, fint2=0.5, gap=0.05)
    elems = (
        SBend(0.4, 0.1, 0.05, 0.05; edge...),
        SBend(0.4, 0.1, 0.05, 0.05; edge..., fringe_bend_entrance=2, fringe_bend_exit=2),
        SBend(0.4, 0.1, 0.05, 0.05; edge..., fringe_bend_entrance=3, fringe_bend_exit=3),
        LBend(0.4, 0.1, 0.05, 0.05; K=0.3, fint1=0.5, fint2=0.5, full_gap=0.05),
        ExactSBend(0.4, 0.1, 0.05, 0.05; gk=0.02),
        Quadrupole(0.3, 2.0; fringe_entrance=1, fringe_exit=1),
        Sextupole(0.3, 50.0; fringe_entrance=1, fringe_exit=1),
        Octupole(0.3, 500.0; fringe_entrance=1, fringe_exit=1),
        Solenoid(0.3, 0.8), Corrector(0.3, 2e-3, -1e-3),
        Patch(x_pitch=0.01, y_pitch=0.02), YRotation(0.0; angle=0.02),
    )
    J = zeros(6, 6)
    for k in (1, 3, 5); J[k, k+1] = 1; J[k+1, k] = -1; end
    deltap = 5e-3
    for elem in elems
        start(beti) = SVector(5e-3, 3e-3, 4e-3, -2e-3, 0.0, deltae_from_deltap(deltap, 1 / beti))
        reference = pass!(elem, start(1.0), 1.0)
        for beam in LOW_ENERGY_BEAMS
            beti = 1 / beam.beta
            @test pass!(elem, start(beti), beti)[SVector(1, 2, 3, 4)] ≈
                  reference[SVector(1, 2, 3, 4)] atol = 1e-15
        end
        # and with the stored (z, δE) the maps are still canonical at 350 keV; the
        # THOMX edge is a first-order splitting at any energy
        elem isa SBend && elem.fringe_bend_entrance == 3 && continue
        beti = 1 / LOW_ENERGY_BEAMS[2].beta
        M = hcat((begin
            e = SVector{6}(ntuple(i -> i == j ? 1e-6 : 0.0, 6))
            (pass!(elem, start(beti) + e, beti) - pass!(elem, start(beti) - e, beti)) / 2e-6
        end for j in 1:6)...)
        @test norm(M' * J * M - J, Inf) < 1e-8
    end
end

@testset "Wiggler slip" begin
    # a field too weak to lengthen the orbit leaves the slip of a drift
    for kinetic in (350e3, 1e7)
        beam = Beam(kinetic=kinetic)
        wiggler = Wiggler(1.0; lw=0.1, Bmax=1e-5, Nsteps=10, energy=beam.energy)
        r = SVector(0.0, 0.0, 0.0, 0.0, 0.0, 1e-3)
        slip = pass!(wiggler, r, 1 / beam.beta)[5] - pass!(wiggler, zero(r), 1 / beam.beta)[5]
        @test slip ≈ pass!(Drift(1.0), r, 1 / beam.beta)[5] rtol = 1e-3
    end
end

@testset "Packed kernel at low energy" begin
    edge = (fint1=0.5, fint2=0.5, gap=0.05)
    line = Lattice(AbstractElement[
        Solenoid(0.3, 0.8), Corrector(0.3, 2e-3, -1e-3), SBend(0.4, 0.1, 0.05, 0.05; edge...),
        SBend(0.4, 0.1, 0.05, 0.05; edge..., fringe_bend_entrance=2, fringe_bend_exit=3)])
    coords = [5e-3 3e-3 4e-3 -2e-3 1e-3 5e-3; 0.0 0.0 0.0 0.0 0.0 1e-3]
    for beam in LOW_ENERGY_BEAMS
        packed = track!(copy(coords), GPULattice(line, beam; dtype=Float64))
        @test packed ≈ track!(copy(coords), line, beam) atol = 1e-15
    end
end
