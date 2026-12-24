using Test
using TrackPad
using PolySeries
using StaticArrays
using LinearAlgebra

# Spin transport, the closed-orbit direction n0 and the invariant spin field.
#
# External references (made once, pinned here):
#   * "direct integration": Lorentz force and Thomas-BMT equation through smooth Maxwellian
#     fringe fields with DOP853 (relative tolerance 1e-12), in the limit of a hard edge;
#   * Bmad 20261217 with Runge-Kutta tracking through hard-edge fields, and its program
#     `spin_stroboscope`;
#   * Xsuite (xtrack 0.122).
# Components are along (x, y, s); matrices are written row by row.

rows(v) = SMatrix{3,3}(v)'
spin_beam(kind, energy) = kind === :electron ? Beam(energy) :
    Beam(energy; mass=M_PROTON, charge=1.0)
const ExactBend = TrackPad.ExactSBend

# 24 bends, a vertical kicker, a solenoid and two sextupoles: n0 is not vertical and the
# orbit is coupled.
function spin_ring(bend, steps; fringe::Bool=true, solenoid::Bool=true)
    edge = fringe ? 1 : 0
    qf = Quadrupole(0.3, 1.0; num_int_steps=steps)
    qd = Quadrupole(0.3, -1.0; num_int_steps=steps)
    b = bend(1.0, 2pi / 24; num_int_steps=steps, fringe_bend_entrance=edge, fringe_bend_exit=edge)
    d1, d3, d4 = Drift(1.0), Drift(0.3), Drift(0.4)
    special = Dict((3, 1) => [d4, Corrector(0.2, 0.0, 5e-4; name=:vk), d4],
                   (7, 2) => [d3, solenoid ? Solenoid(0.4, 0.05; name=:sol) : d4, d3],
                   (5, 1) => [d4, Sextupole(0.2, 8.0; num_int_steps=steps), d4],
                   (9, 2) => [d4, Sextupole(0.2, -12.0; num_int_steps=steps, name=:sx2), d4])
    elements = AbstractElement[]
    for cell in 1:12, (half, quad) in enumerate((qf, qd))
        push!(elements, quad)
        append!(elements, get(special, (cell, half), [d1]))
        append!(elements, (b, d1))
    end
    return Lattice(elements; periodic=true)
end

roll(angle) = TrackPad._frame_rotation(angle)

@testset "Spin" begin

@testset "The orbit is that of pass!, bit for bit" begin
    beam = Beam(3.0e9)
    shift = (t1=[1e-4, 2e-5, -2e-4, 1e-5, 0, 0], t2=[-1e-4, -2e-5, 2e-4, -1e-5, 0, 0],
             r1=roll(0.02), r2=roll(-0.02))
    pa, pb = [0, 0.1, 0.3, 2.0], [0, 0.5, 3.0, 20.0]
    rf = (energy=beam.energy, charge=beam.charge)
    elements = AbstractElement[
        Drift(0.7), Marker(:m), Quadrupole(0.4, 1.3; kick_angle=[1e-4, -2e-4], shift...),
        Quadrupole(0.4, 1.3; fringe_entrance=1, fringe_exit=1),
        Sextupole(0.2, 40.0; polynom_a=pa, fringe_entrance=1, fringe_exit=1, shift...),
        Octupole(0.2, 900.0; fringe_entrance=1, fringe_exit=1),
        SBend(1.0, 0.1, 0.03, 0.04; polynom_a=pa, polynom_b=pb, max_order=3,
              fringe_quad_entrance=1, fringe_quad_exit=1, fint1=0.5, fint2=0.4, gap=0.03, shift...),
        SBend(1.0, 0.1, 0.03, 0.04; fringe_bend_entrance=3, fringe_bend_exit=2, fint1=0.5, fint2=0.4, gap=0.03),
        ExactBend(1.0, 0.1, 0.03, 0.04; polynom_a=pa, polynom_b=pb, max_order=3, gk=0.01,
                  fringe_quad_entrance=1, fringe_quad_exit=1, shift...),
        ExactBend(1.0, 0.1; num_int_steps=0), LBend(1.0, 0.1, 0.02, 0.03; K=0.4, by_error=1e-3),
        ThinMultipole(0.3, [1e-4, 0.1, 1.0, 5.0], [2e-4, 0.2, 2.0, 9.0]; max_order=3, shift...),
        Corrector(0.2, 1e-4, 2e-4; shift...), Solenoid(0.5, 0.3; shift...), Solenoid(0.5, 0.0),
        RFCavity(0.4, 5e6, 5e8; philag=0.4, rf...), AccelCavity(0.4; volt=5e6, freq=5e8, phis=0.4, rf...),
        CrabCavity(0.4; volt=5e6, freq=4e8, phi=0.3, rf...),
        LongitudinalRFMap(1e-3, RFCavity(0.0, 5e6, 5e8; h=100.0, rf...)),
        Wiggler(0.4; lw=0.1, Bmax=1.2, Nsteps=8, By=[1.0, 1, 0, 1, 1, 0.3], energy=beam.energy, shift...),
        Patch(; x_offset=1e-3, y_offset=-1e-3, z_offset=0.01, x_pitch=1e-2, y_pitch=-2e-2, tilt=0.3),
        Translation(0.0; dx=1e-3, dy=-1e-3, ds=0.02), YRotation(0.0; angle=0.03),
        DriftSC(0.7), QuadrupoleSC(0.4; k1=1.3), SextupoleSC(0.2; k2=40.0), OctupoleSC(0.2; k3=900.0),
        SBendSC(1.0, 0.1, 0.03, 0.04)]
    r = SVector(1e-3, 2e-4, -1.5e-3, 3e-4, 2e-3, 1e-3)
    for elem in elements
        out, R = spin_map(Lattice([elem]), r, beam)
        @test out === pass!(elem, r, TrackPad.beti(beam))
        @test norm(R' * R - I) < 1e-14
        @test det(R) ≈ 1
    end

    radiating = AbstractElement[
        Quadrupole(0.4, 1.3; rad=2), Sextupole(0.2, 40.0; rad=2), Octupole(0.2, 900.0; rad=1),
        SBend(1.0, 0.1; rad=2), ExactBend(1.0, 0.1; rad=2), ExactBend(1.0, 0.1; rad=1, num_int_steps=0),
        LBend(1.0, 0.1; rad=2), Wiggler(0.4; lw=0.1, Bmax=1.2, Nsteps=8, energy=beam.energy, rad=2)]
    line = Lattice(radiating)
    coords = [1e-3 2e-4 -1.5e-3 3e-4 2e-3 1e-3; 0 0 0 0 0 0.0]
    plain = track(line, coords, beam; radiation_seed=11)
    with_spin, spins = track_spin(line, coords, [0 1.0 0; 1.0 0 0], beam; radiation_seed=11)
    @test with_spin == plain
    @test plain[2, 6] < 0
    @test all(i -> norm(spins[i, :]) ≈ 1, 1:2)
end

@testset "Without anomaly, a spin along the momentum stays along it" begin
    # a = 0 (g = 2): in a magnetic field the spin turns exactly as the momentum. This holds
    # for the ends of a solenoid, tilted faces, fringes and every change of frame.
    beam = Beam(3.0e9; anomaly=0.0)
    kinetic(r) = (p = sqrt(1 + 2 * r[6] / beam.beta + r[6]^2);
                  SVector(r[2], r[4], sqrt(p^2 - r[2]^2 - r[4]^2)) / p)
    r = SVector(2e-3, 1e-2, -1.5e-3, 2e-2, 0.0, 2e-3)
    for (elem, tol) in (
            Quadrupole(0.4, 1.3; r1=roll(0.4), r2=roll(-0.4)) => 1e-9,
            Sextupole(0.2, 40.0) => 1e-9, ThinMultipole(0.0, [0.0, 0.1, 0, 0], [0.01, 0.2, 0, 0]) => 1e-7,
            ExactBend(1.0, 0.4, 0.1, 0.2) => 1e-8, ExactBend(1.0, 0.4; num_int_steps=0) => 1e-8,
            Corrector(0.2, 1e-3, 2e-3) => 1e-7, Solenoid(0.5, 1.0) => 3e-4,
            Quadrupole(0.4, 1.3; fringe_entrance=1, fringe_exit=1) => 1e-7,
            Patch(; x_pitch=0.1, y_pitch=-0.2, tilt=0.3) => 1e-14, YRotation(0.0; angle=0.1) => 1e-14,
            Translation(0.0; dx=1e-3, dy=-1e-3, ds=0.02) => 1e-14,
            Drift(0.1; t1=[0, 0.01, 0, 0.02, 0, 0]) => 5e-4)       # small-angle pitch and yaw
        out, R = spin_map(Lattice([elem]), r, beam)
        @test norm(R * kinetic(r) - kinetic(out)) < tol
    end
end

@testset "Elements against direct integration" begin
    r0(beam) = SVector(2e-3, 1e-3, -3e-4, 2e-4, 0.0, deltae_from_deltap(2e-3, beam.beta))
    n = 40
    bend(e1, e2) = (ExactBend(1.0, 0.15, e1, e2; num_int_steps=n),
                    SBend(1.0, 0.15, e1, e2; num_int_steps=n), LBend(1.0, 0.15, e1, e2))
    quad = (Quadrupole(0.5, 1.2; fringe_entrance=1, fringe_exit=1, num_int_steps=n),)
    for (kind, energy, elements, reference) in (
        (:electron, 5e9, bend(0.0, 0.0), [-0.1312682139971,-0.0001767349101707,-0.9913468741085,0.0002443918386194,0.9999999479762,-0.0002106384622792,0.9913468597342,-0.0002699272200089,-0.1312681639737]),
        (:electron, 5e9, bend(0.05, 0.1), [-0.1305088867247,-0.000151819243791,-0.9914471279294,0.0002646644293431,0.9999999473333,-0.0001879679617541,0.9914471042295,-0.0002869322777609,-0.130508839666]),
        (:electron, 5e9, quad, [0.9998737870068,-1.742334631404e-05,-0.01588741016449,-1.364826031646e-05,0.9999980876892,-0.001955627153943,0.01588741385603,0.001955597163847,0.9998718746757]),
        (:proton, 24e9, bend(0.0, 0.0), [0.8264373844633,-0.0001687193514689,-0.5630286148512,0.0001983425462071,0.9999999803154,-8.528257539907e-06,0.5630286051953,-0.0001046244581986,0.8264374016407]),
        (:proton, 24e9, bend(0.05, 0.1), [0.8280707019013,-0.0001116210837504,-0.5606236707789,0.00023872838021,0.9999999597454,0.000153512779766,0.5606236310632,-0.0002609562161152,0.8280706951961]),
        (:proton, 24e9, quad, [0.9981821739411,-0.0002393699810452,-0.06026848573836,-0.00020814371632,0.9999724575892,-0.007418947564147,0.06026860167105,0.007418005714364,0.9981546317527]))
        beam = spin_beam(kind, energy)
        for elem in elements
            _, R = spin_map(Lattice([elem]), r0(beam), beam)
            # SBend and LBend expand the orbit in the transverse momenta
            @test norm(R - rows(reference), Inf) < (elem isa Union{SBend,LBend} ? 3e-7 : 2e-9)
        end
    end

    # RF gap in the limit of a small voltage: rotations about x and y in 1e-6 rad. The
    # reference is the travelling wave whose energy gain and focusing `RFCavity` applies.
    for (kind, energy, volt, philag, wx, wy, tol) in (
            (:proton, 3.0e9, 2e5, 2.0, 0.7574006628, -0.4512842546, 0.004),
            (:electron, 1.0e8, 5e5, 1.2, -11.45444233, 5.63040077, 0.001),
            (:electron, 2.0e6, 1e4, 0.5, -7.7142707, -5.8234065, 0.005))
        beam = spin_beam(kind, energy)
        gap = RFCavity(0.0, volt, 4e8; philag=philag, energy=energy, charge=beam.charge)
        _, R = spin_map(Lattice([gap]), SVector(2e-3, 1e-3, -1e-3, 2e-3, 0.0, 1e-3), beam)
        @test (R[3, 2] - R[2, 3]) / 2 * 1e6 ≈ wx atol = tol
        @test (R[1, 3] - R[3, 1]) / 2 * 1e6 ≈ wy atol = tol
    end
    # a gain that is not small: 100 MeV electrons lose 47 MeV in one kick
    beam = Beam(1.0e8)
    gap = RFCavity(0.0, 5e7, 4e8; philag=1.2, energy=1e8, charge=-1.0)
    _, R = spin_map(Lattice([gap]), SVector(2e-3, 1e-3, -1e-3, 2e-3, 0.0, 1e-3), beam)
    @test (R[3, 2] - R[2, 3]) / 2 ≈ -2.01939e-3 rtol = 5e-3

    # wiggler that starts at its peak field, and one that starts in between
    for (phase, reference) in (
            (0.0, [0.999999999866,-1.637189066517e-05,-4.810374873631e-08,1.637187871079e-05,0.9999999713515,-0.0002388074979811,5.201347757734e-08,0.0002388074971616,0.9999999714855]),
            (0.6, [0.9999999999086,-1.352387052121e-05,-3.976273500718e-08,1.352386063451e-05,0.9999999713638,-0.0002389340498961,4.299404702174e-08,0.0002389340493365,0.9999999714553]))
        wiggler = Wiggler(1.0; lw=0.1, Bmax=1.5, Nsteps=40, By=[1.0, 1, 0, 1, 1, phase], energy=3e9)
        beam = Beam(3e9)
        _, R = spin_map(Lattice([wiggler]), SVector(1e-3, 2e-4, 1.5e-3, -1e-4, 0.0,
                                                    deltae_from_deltap(1e-3, beam.beta)), beam)
        @test norm(R - rows(reference), Inf) < 2e-8
    end
end

@testset "Elements against Bmad" begin
    r0(beam) = SVector(1e-3, 2e-4, -1.5e-3, 1e-4, 0.0, deltae_from_deltap(2e-3, beam.beta))
    tilted = (r1=roll(0.3), r2=roll(-0.3))
    for (kind, energy, elem, reference) in (
        (:electron, 5e9, Quadrupole(0.5, 1.2; num_int_steps=40), [0.999972595889,-4.00807403065e-05,-0.00740309826998,-4.49356570494e-05,0.999934062913,-0.0114833708843,0.00740307039326,0.0114833888558,0.999906658808]),
        (:electron, 5e9, Quadrupole(0.5, 1.2; num_int_steps=40, tilted...), [0.999999991587,3.78748931398e-06,0.000129663358377,-1.97602394914e-06,0.99990244724,-0.0139676769457,-0.000129703611785,0.0139676765719,0.999902438835]),
        (:electron, 5e9, Sextupole(0.3, 200.0; num_int_steps=40), [0.999999908671,4.83993520356e-07,0.00042738515351,2.48602231585e-09,0.999999352172,-0.00113826890079,-0.000427385427552,0.0011382687979,0.999999260843]),
        (:electron, 5e9, Solenoid(0.8, 0.4), [0.949320881707,0.314307863905,-0.000655928316428,-0.314306619767,0.949320300187,0.00152197988616,0.00110105631318,-0.00123868467553,0.999998626667]),
        (:electron, 5e9, Corrector(0.2, 0.0, 1e-3), [0.999999999997,-2.26457513594e-06,-1.26220960808e-08,2.26455839565e-06,0.99992380244,0.01234460648,-1.53341545896e-08,-0.01234460648,0.999923802442]),
        (:proton, 24e9, Quadrupole(0.5, 1.2; num_int_steps=40), [0.999605271336,-0.00059050740621,-0.0280883039323,-0.00063406565373,0.999050246034,-0.0435683814249,0.0280873544061,0.0435689935647,0.998655517845]),
        (:proton, 24e9, Solenoid(0.8, 0.4), [0.628006448171,0.778206057847,-0.00179793968876,-0.778096280636,0.627953677416,0.0155034538195,0.0131939045192,-0.00833729878291,0.999878197748]),
        (:proton, 24e9, Corrector(0.2, 1e-3, 0.0), [0.998902411533,4.39651089691e-06,0.0468398571011,-4.39665484299e-06,0.99999999999,-9.99527286529e-08,-0.0468398571011,-1.06095662878e-07,0.998902411543]))
        beam = spin_beam(kind, energy)
        _, R = spin_map(Lattice([elem]), r0(beam), beam)
        @test norm(R - rows(reference), Inf) < (kind === :electron ? 1e-8 : 1e-7)
    end
end

@testset "Fourth order in the step" begin
    beam = Beam(24e9; mass=M_PROTON, charge=1.0)
    r = SVector(5e-3, 1e-3, -4e-3, 2e-3, 0.0, 1e-3)
    make = (n -> Quadrupole(0.5, 1.2; num_int_steps=n),
            n -> SBend(1.0, 0.15, 0.05, 0.1; polynom_b=[0, 0.7, 0, 0], num_int_steps=n),
            n -> ExactBend(1.0, 0.15, 0.05, 0.1; polynom_b=[0, 0.7, 0, 0], num_int_steps=n))
    for f in make
        R(n) = spin_map(Lattice([f(n)]), r, beam)[2]
        converged = R(64)
        @test 3.5 < log2(norm(R(4) - converged) / norm(R(8) - converged)) < 4.5
    end
end

@testset "Flat ring" begin
    flat(bend) = Lattice(repeat([Quadrupole(0.3, 1.0), Drift(1.0), bend(1.0, 2pi / 24), Drift(1.0),
                                 Quadrupole(0.3, -1.0), Drift(1.0), bend(1.0, 2pi / 24), Drift(1.0)], 12);
                         periodic=true)
    ring = flat(SBend)
    for beam in (Beam(5e9), Beam(24e9; mass=M_PROTON, charge=1.0),
                 Beam(5e9; mass=1875.61294500e6, charge=1.0))        # deuteron: a < 0
        spin = closed_orbit_spin(ring, beam)
        @test spin.tune ≈ mod(beam.anomaly * beam.gamma, 1) atol = 1e-11
        @test all(i -> norm(spin.n0[i, :] - [0, 1, 0]) < 1e-12, axes(spin.n0, 1))
        @test spin.s == spos(ring)
        # Off momentum the orbit has slopes, but its momentum still turns by 2π in all.
        γ = beam.gamma * (1 + beam.beta * deltae_from_deltap(5e-3, beam.beta))
        off(bend) = closed_orbit_spin(flat(bend), beam; dp=5e-3).tune - mod(beam.anomaly * γ, 1)
        @test abs(off(ExactBend)) < 1e-9
        @test 1e-9 < abs(off(SBend)) < 1e-4           # orbit expanded in the slopes
    end
    # in the plane of the ring the field stays vertical at any amplitude
    f = invariant_spin_field(ring, SVector(2e-3, 0.0, 0.0, 0.0, 0.0, 0.0), Beam(5e9))
    @test f.n ≈ [0, 1, 0] atol = 1e-12
    @test f.plim ≈ 1
end

@testset "Closed-orbit direction and spin tune against Bmad and Xsuite" begin
    # Bmad gives (n0, tune) or the equivalent (-n0, 1 - tune).
    for (kind, energy, tune, n0, tolerance) in (
            (:electron, 5e9, 0.347307470647, [0.005015712131737673, 0.9999701004686155, 0.005885643601034488], 1e-8),
            (:proton, 24e9, 1 - 0.147800312914, [0.19948579412468206, 0.954359659326829, -0.22226798823047822], 2e-7))
        beam = spin_beam(kind, energy)
        spin = closed_orbit_spin(spin_ring(ExactBend, 40; fringe=false), beam)
        @test spin.orbit[1, 1:4] ≈ [6.207134389e-05, 1.414517055e-05, 3.226498696894e-03, -1.128056664321e-03] atol = 1e-9
        @test spin.tune ≈ tune atol = tolerance
        @test spin.n0[1, :] ≈ n0 atol = tolerance
        @test spin.n0[end, :] ≈ spin.n0[1, :] atol = 1e-12
        expanded = closed_orbit_spin(spin_ring(SBend, 40; fringe=false), beam)
        @test expanded.tune ≈ tune atol = 3e-5
    end
    # elsewhere in the ring, with the fringe of the bends
    ring = spin_ring(ExactBend, 40)
    spin = closed_orbit_spin(ring, Beam(5e9))
    for (name, n0) in (:vk => [3.203647282e-04, 0.9999633723572, 8.5528539386e-03],
                       :sol => [0.0227203228143, 0.9981678320386, 0.0560782133727],
                       :sx2 => [0.0430414541262, 0.9986014876562, -0.0307001967136])
        @test spin.n0[only(findelem(ring, name)) + 1, :] ≈ n0 atol = 2e-6
    end
    # With the fringe, Bmad leaves out the transverse part of the field that bulges out of
    # the magnet, (py/ps)∫Bs ds, which direct integration confirms: 8.4e-6 in the tune.
    @test spin.tune - 0.347342672016 ≈ -8.4e-6 atol = 2e-7

    # Xsuite, whose solenoid does not turn the spin at its ends, on the ring without it
    for (kind, energy, tune, n0) in (
            (:electron, 5e9, 0.3471396804, [0.0069629825506736685, 0.9999622129059285, -0.0052047703386179645]),
            (:proton, 24e9, 1 - 0.1452574406, [0.1698685160344618, 0.9702632776742525, -0.17243508708225924]))
        spin = closed_orbit_spin(spin_ring(ExactBend, 40; fringe=false, solenoid=false), spin_beam(kind, energy))
        @test spin.tune ≈ tune atol = 1e-8
        @test spin.n0[1, :] ≈ n0 atol = 2e-6
    end
end

@testset "Invariant spin field" begin
    # The definition: the field at z, carried once around, is the field at M(z).
    ring = spin_ring(SBend, 4)
    beam = Beam(24e9; mass=M_PROTON, charge=1.0)
    n0 = closed_orbit_spin(ring, beam)
    co = SVector{6}(n0.orbit[1, :])
    z = co + SVector(1e-3, 0.0, 1e-3, 0.0, 0.0, 0.0)
    f = invariant_spin_field(ring, z, beam)
    z1, S1 = track_spin(ring, z, f.n, beam)
    f1 = invariant_spin_field(ring, z1, beam)
    @test f.error <= 1e-9
    @test norm(f.n - n0.n0[1, :]) > 0.01
    @test S1 ≈ f1.n atol = 1e-9
    @test f1.tune ≈ f.tune atol = 1e-9
    @test f1.plim ≈ f.plim atol = 1e-9
    # tends to n0 and the closed-orbit tune, linearly and quadratically in the amplitude
    small = [invariant_spin_field(ring, co + a * (z - co), beam) for a in (0.02, 0.01)]
    distance = [norm(g.n - n0.n0[1, :]) for g in small]
    @test distance[1] / distance[2] ≈ 2 rtol = 0.02
    @test (small[1].tune - n0.tune) / (small[2].tune - n0.tune) ≈ 4 rtol = 0.05
    # a bunch, on threads or not
    bunch = [co'; z'; z1']
    g = invariant_spin_field(ring, bunch, beam)
    @test g.n[2, :] ≈ f.n atol = 1e-9
    @test g.n[1, :] ≈ n0.n0[1, :] atol = 1e-9
    @test invariant_spin_field(ring, bunch, beam; threaded=true).n == g.n
    @test_logs (:warn, r"not converged") invariant_spin_field(ring, z, beam; max_turns=128)

    # Bmad: stroboscopic average over 4096 turns of its Runge-Kutta tracking, RF off
    for (kind, energy, r, n, tolerance) in (
            (:electron, 5e9, [0.000637255965, 9.90245707e-05, 0.00344100017, -0.00111614713], [0.0053503078, 0.9999471694, 0.0087768191], 1e-8),
            (:electron, 5e9, [0.00188096482, 0.000282557401, 0.00390481192, -0.0010903954], [0.0062227725, 0.9998658713, 0.0151498050], 1e-8),
            (:proton, 24e9, [-0.000509620174, -6.31210217e-05, 0.00297004715, -0.0011196407], [0.1898732107, 0.9550557798, -0.2276326454], 3e-7),
            (:proton, 24e9, [0.00187995925, 0.00028230036, 0.00398904878, -0.00112830243], [0.2278972644, 0.9520601732, -0.2040692613], 3e-7))
        g = invariant_spin_field(spin_ring(ExactBend, 20; fringe=false), SVector(r..., 0.0, 0.0),
                                 spin_beam(kind, energy))
        @test g.n ≈ n atol = tolerance
    end

    # Bmad's `spin_stroboscope` in six dimensions. Its last doubling of the turns still
    # changed the field by 3e-6 (electrons) and 7e-5 (protons).
    for (kind, energy, volt, offset, n, tune, plim, tolerance) in (
            (:electron, 5e9, -4e6, [1e-3, 0, 1e-3, 0, 0, 5e-4], [0.01068264, 0.99984552, 0.01395775], 0.34736, 0.99997, 3e-6),
            (:proton, 24e9, 20e6, [5e-4, 0, 5e-4, 0, 0, 0], [0.22157639, 0.95235462, -0.20958194], 1 - 0.14770, 0.99977, 7e-5))
        beam = spin_beam(kind, energy)
        base = spin_ring(ExactBend, 10; fringe=false)
        rf = RFCavity(0.0, volt, 132 * 2.99792458e8 * beam.beta / total_length(base);
                      energy=energy, charge=beam.charge)
        ring6 = Lattice([base.elements; rf]; periodic=true)
        co6 = find_closed_orbit_6d(ring6, beam; tol=1e-12)
        g = invariant_spin_field(ring6, co6 + SVector{6}(offset), beam; orbit=co6)
        @test g.n ≈ n atol = tolerance
        @test g.tune ≈ tune atol = 1e-5
        @test g.plim ≈ plim atol = 1e-5
    end
end

@testset "Linac" begin
    # FODO line with two correctors at 3 GeV, against Bmad's Runge-Kutta tracking
    cell = AbstractElement[Quadrupole(0.2, 2.0; num_int_steps=10), Drift(1.6),
                           Quadrupole(0.2, -2.0; num_int_steps=10), Drift(1.6)]
    line = Lattice([repeat(cell, 3); Corrector(0.1, 0.0, 1e-3); repeat(cell, 3);
                    Corrector(0.1, -1e-3, 0.0); repeat(cell, 4)])
    r, R = spin_map(line, SVector(1e-3, 5e-4, -5e-4, 2e-4, 0.0, 0.0), Beam(3e9))
    @test r[1:4] ≈ [0.000164643889624, 0.00108323372356, -0.00363477881294, 0.00120119643721] atol = 1e-8
    @test norm(R - rows([0.999989624783,0.000125410648425,0.00455352587302,-0.000161005504442,0.999969430209,0.00781746284525,-0.0045524062796,-0.00781811488011,0.999959075501]), Inf) < 5e-8

    # a bend after acceleration turns the spin by aγθ with the new energy
    beam = Beam(1e9)
    cavity = RFCavity(0.0, -1e9, 1e9; philag=pi / 2, energy=1e9, charge=-1.0)
    r, R = spin_map(Lattice([cavity]), zero(SVector{6}), beam)
    @test beam.energy + r[6] * p0c(beam) ≈ 2e9
    @test R == I
    # strengths are normalized to 1 GeV; `polynom_b[1]` adds to the design field
    p = p0c(Beam(2e9)) / p0c(beam)
    strong = SBend(1.0, 0.2; polynom_b=[0.2 * (p - 1), 0, 0, 0], num_int_steps=20,
                   fringe_bend_entrance=0, fringe_bend_exit=0)
    _, R = spin_map(Lattice([cavity, strong]), zero(SVector{6}), beam)
    @test atan(-R[1, 3], R[1, 1]) ≈ 0.2 * beam.anomaly * Beam(2e9).gamma rtol = 1e-9
end

@testset "Bunches, losses, time dependence, other number types" begin
    beam = Beam(5e9)
    ring = spin_ring(SBend, 4)
    coords = [1e-3 0 1e-3 0 0 0; 0 0 0 0 0 1e-3; 0.5 0.9 0 0 0 0; -1e-3 1e-4 0 2e-4 0 0]
    spins = [0 1.0 0; 1.0 0 0; 0 1.0 0; 0 0 2.0]
    lost = zeros(Int, 4)
    c1, s1 = track_spin(ring, coords, spins, beam; nturns=3, lost=lost)
    @test lost == [0, 0, 1, 0]
    @test all(isnan, c1[3, :]) && all(isnan, s1[3, :])
    @test c1[[1, 2, 4], :] == track(ring, coords, beam; nturns=3)[[1, 2, 4], :]
    @test norm(s1[4, :]) ≈ 2
    c2, s2 = track_spin(ring, coords, spins, beam; nturns=3, threaded=true)
    @test isequal(c2, c1) && isequal(s2, s1)
    # one particle, and the product of the one-turn rotations
    r, S = SVector{6}(coords[4, :]), SVector{3}(spins[4, :])
    @test track_spin(ring, r, S, beam; nturns=3)[2] == s1[4, :]
    for _ in 1:3
        r, R = spin_map(ring, r, beam)
        S = R * S
    end
    @test S ≈ s1[4, :] atol = 1e-12

    c32, s32 = track_spin(ring, Float32.(coords[1:2, :]), Float32.(spins[1:2, :]), beam)
    @test eltype(s32) === Float32
    @test s32 ≈ track_spin(ring, coords[1:2, :], spins[1:2, :], beam)[2] atol = 2e-4

    ramped = Lattice([timed(Corrector(0.0, 0.0, 0.0); ykick=TimeFunction(ctx -> 1e-3 * ctx.real_time))]; periodic=true)
    _, S = track_spin(ramped, zero(SVector{6}), SVector(0.0, 0.0, 1.0), beam; nturns=2, time=1.0, dt_turn=1.0)
    @test asin(S[2]) ≈ (1 + beam.anomaly * beam.gamma) * 3e-3 rtol = 1e-5

    # derivatives of the rotation from a Taylor map
    cell = Lattice([Quadrupole(0.3, 1.0), Drift(1.0), SBend(1.0, 0.3, 0.1, 0.1), Solenoid(0.4, 0.1)])
    x0 = SVector(1e-3, 2e-4, -1e-3, 1e-4, 0.0, 1e-3)
    _, series = spin_map(cell, polyseries_variables(x0; order=1), beam)
    _, value = spin_map(cell, x0, beam)
    h = 1e-6
    for j in (1, 4, 6)
        step = SVector(ntuple(k -> k == j ? h : 0.0, 6))
        slope = (spin_map(cell, x0 + step, beam)[2] - spin_map(cell, x0 - step, beam)[2]) / 2h
        index = [k == j ? 1 : 0 for k in 1:6]
        @test [PolySeries.element(series[a, b], index) for a in 1:3, b in 1:3] ≈ slope atol = 1e-7
        @test [PolySeries.cst(series[a, b]) for a in 1:3, b in 1:3] ≈ value atol = 1e-14
    end
end

@testset "Beam anomaly and rejected input" begin
    @test Beam(5e9).anomaly ≈ 1.15965218e-3
    @test Beam(kinetic=1e9, mass=M_PROTON).anomaly ≈ 1.792847344
    @test Beam(pc=1e9, anomaly=0.5).anomaly == 0.5
    ion = Beam(5e10; mass=2.0e10)
    @test isnan(ion.anomaly)
    r, S = zero(SVector{6}), SVector(0.0, 1.0, 0.0)
    @test_throws ArgumentError track_spin(Lattice([Drift(1.0)]), r, S, ion)
    beam = Beam(5e9)
    @test_throws ArgumentError track_spin(Lattice([Drift(1.0)]), r, S, beam; nturns=2)
    @test_throws ArgumentError closed_orbit_spin(Lattice([Drift(1.0)]), beam)
    @test_throws ArgumentError spin_map(Lattice([StrongThinGaussianBeam(1e-6, 1e-4, 1e-4)]), r, beam)
    pitched = Matrix(1.0I, 6, 6)
    pitched[1, 2] = 0.1
    @test_throws ArgumentError spin_map(Lattice([Quadrupole(0.3, 1.0; r1=pitched)]), r, beam)
    ring = spin_ring(SBend, 4)
    @test_throws ArgumentError closed_orbit_spin(ring, beam; dp=1e-3, orbit=zeros(6))
    integer = Beam(13 / 1.15965218046e-3 * M_ELECTRON)
    flat = Lattice([Quadrupole(0.3, 1.0), SBend(1.0, pi / 2), Quadrupole(0.3, -1.0), Drift(0.1)]; periodic=true)
    @test_throws ArgumentError closed_orbit_spin(Lattice(repeat(flat.elements, 4); periodic=true), integer; orbit=zeros(6))
end

end
