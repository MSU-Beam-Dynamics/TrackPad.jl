using Test
using TrackPad
using PolySeries
using StaticArrays
using LinearAlgebra

Base.include(@__MODULE__, joinpath(@__DIR__, "thomas_bmt.jl"))

# Spin transport, the closed-orbit direction n0 and the invariant spin field.
#
# The reference is the Thomas-BMT equation with the Lorentz force. `thomas_bmt.jl` integrates both
# through the field of each element, a line or one turn of a ring. The smooth fringe fields of bends
# and quadrupoles were integrated once with DOP853 (relative tolerance 1e-12, limit of a hard edge),
# and so was the field of a beam; their results are pinned here. Other codes are compared in a test
# set of their own. They have approximations too, and they do not decide what is right.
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
        RFCavity(0.4, 5e8, 5e8; philag=0.4, rf..., fringe_entrance=1, fringe_exit=1),
        AccelCavity(0.4; volt=5e8, freq=5e8, phis=0.4, rf..., fringe_entrance=1),
        CrabCavity(0.4; volt=5e6, freq=4e8, phi=0.3, rf...),
        LongitudinalRFMap(1e-3, RFCavity(0.0, 5e6, 5e8; h=100.0, rf...)),
        Wiggler(0.4; lw=0.1, Bmax=1.2, Nsteps=8, By=[1.0, 1, 0, 1, 1, 0.3], energy=beam.energy, shift...),
        Patch(; x_offset=1e-3, y_offset=-1e-3, z_offset=0.01, x_pitch=1e-2, y_pitch=-2e-2, tilt=0.3),
        Translation(0.0; dx=1e-3, dy=-1e-3, ds=0.02), YRotation(0.0; angle=0.03),
        StrongThinGaussianBeam(1e-6, 1e-3, 4e-4; xoffset=1e-4),
        StrongGaussianBeam(1.0, M_PROTON, 1.0, 10^11, 1e11, [1e-3, 4e-4]; weak_beam=beam, nzslice=3,
                           zslice_center=[-0.02, 0.0, 0.03], xoffsets=[1e-4, 0.0, -1e-4]),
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

@testset "Fringes, gaps and wigglers against the Thomas-BMT equation" begin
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
    # A fifth harmonic is as accurate as the fundamental. Ten steps per period, of which it has
    # five, saw nothing of its field but the nodes.
    harmonic(h; kw...) = Wiggler(1.0; lw=0.1, Bmax=1.5, By=[1.0, 1, 0, h, h, 0], energy=3e9, kw...)
    through(w) = spin_map(Lattice([w]), SVector(1e-3, 2e-4, 1.5e-3, -1e-4, 0.0, 1e-3), Beam(3e9))[2]
    for h in (1, 5)
        exact = through(harmonic(h; Nsteps=80h))
        @test abs(exact[3, 2]) > 2e-4
        @test norm(through(harmonic(h)) - exact, Inf) < 1e-6
        @test norm(through(harmonic(h; Nsteps=2)) - exact, Inf) < 1e-5
    end
end

@testset "Magnets against the Thomas-BMT equation" begin
    n = 40
    rolled = Quadrupole(0.5, 1.2 * cos(0.6); polynom_a=[0, -1.2 * sin(0.6), 0, 0])
    for kind in (:electron, :proton), delta in (-0.02, 2e-3)
        beam = spin_beam(kind, kind === :electron ? 5e9 : 24e9)
        r = SVector(1e-3, 2e-4, -1.5e-3, 1e-4, 0.0, deltae_from_deltap(delta, beam.beta))
        for (elem, same) in (
                (Drift(1.0), nothing), (Quadrupole(0.5, 1.2; num_int_steps=n), nothing),
                (Quadrupole(0.5, 1.2; num_int_steps=n, r1=roll(0.3), r2=roll(-0.3)), rolled),
                (Sextupole(0.3, 200.0; num_int_steps=n), nothing), (Octupole(0.3, 9e4; num_int_steps=n), nothing),
                (Solenoid(0.8, 0.4), nothing), (Corrector(0.2, 1e-3, -1e-3), nothing),
                (ExactBend(1.0, 0.15; num_int_steps=n, fringe_bend_entrance=0, fringe_bend_exit=0), nothing))
            r1, R = spin_map(Lattice([elem]), r, beam)
            field, S = bmt_map(Lattice([something(same, elem)]), r, beam)
            @test norm(r1 - field, Inf) < 5e-10
            @test norm(R - S, Inf) < 1e-8
        end
    end
end

@testset "Cavities against the Thomas-BMT equation" begin
    turn(R) = SVector(R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2]) / 2
    pieces(m, L, volt, freq, philag, beam; edges...) =
        Lattice([RFCavity(L / m, volt / m, freq; philag=philag, energy=beam.energy, charge=beam.charge,
                          edges...) for _ in 1:m])
    both = (fringe_entrance=1, fringe_exit=1)
    beams = ((Beam(kinetic=350e3), 1.3e9, 0.1), (Beam(kinetic=20e6; mass=M_PROTON, charge=1.0), 3.5e8, 0.1),
             (Beam(1e8), 2.856e9, 0.5))
    for (beam, freq, L) in beams, philag in (pi / 2, 0.8), delta in (-0.05, 0.0, 0.5)
        r = SVector(1e-4, 5e-5, -2e-4, 1e-4, 0.0, delta)
        # strong, with the ends as kicks of their own
        volt = beam.charge * 0.02 * p0c(beam)
        _, S = bmt_map(pieces(1, L, volt, freq, philag, beam), r, beam)
        with, without = (norm(turn(spin_map(pieces(20, L, volt, freq, philag, beam; edges...), r, beam)[2]) - turn(S))
                         for edges in (both, (;)))
        @test with < 5e-3 * norm(turn(S))
        @test 10with < without
        # weak and parallel to the axis: the ends do nothing on their own, and the whole field
        # turns the spin by -(γ - 1) times the deflection
        philag == 0.8 || continue
        r = SVector(1e-4, 0, -2e-4, 0, 0, delta)
        volt = beam.charge * 1e-5 * p0c(beam)
        _, S = bmt_map(pieces(1, L, volt, freq, philag, beam), r, beam)
        for edges in (both, (;))
            _, R = spin_map(pieces(20, L, volt, freq, philag, beam; edges...), r, beam)
            @test turn(R) ≈ turn(S) rtol = 5e-3
        end
    end
    # at the crest of its deflection a crab cavity is a magnet of no length
    beam = Beam(3e9)
    r = SVector(1e-3, 2e-4, -1e-3, 3e-4, 0.0, 1e-3)
    crab = CrabCavity(0.0; volt=5e6, freq=4e8, phi=pi / 2, energy=3e9, charge=-1.0)
    r1, R = spin_map(Lattice([crab]), r, beam)
    @test abs(r1[2] - r[2]) > 1e-3
    @test norm(R - bmt_impulse(SpinState(r), SVector(0.0, r[2] - r1[2], 0.0), beam).S, Inf) < 1e-8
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

@testset "Ring against the Thomas-BMT equation" begin
    for (kind, energy, tolerance) in ((:electron, 5e9, 2e-9), (:proton, 24e9, 2e-8))
        beam = spin_beam(kind, energy)
        ring = spin_ring(ExactBend, 40; fringe=false)
        spin = closed_orbit_spin(ring, beam)
        start = SVector{6}(spin.orbit[1, :])
        r, R = bmt_map(ring, start, beam; n=800)
        @test norm(r[1:4] - start[1:4], Inf) < 1e-9
        axis = SVector(R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2])
        axis[2] < 0 && (axis = -axis)
        turns = atan(norm(axis), tr(R) - 1) / 2pi
        turns = R[1, 3] > R[3, 1] ? 1 - turns : turns
        @test spin.tune ≈ turns atol = (kind === :electron ? 1e-10 : 2e-9)
        @test spin.n0[1, :] ≈ axis / norm(axis) atol = tolerance
        # n0 along the ring
        state = SpinState(start)
        for (i, elem) in enumerate(ring.elements)
            state = bmt(elem, state, beam; n=800)
            i % 10 == 0 && @test norm(state.S * spin.n0[1, :] - spin.n0[i+1, :], Inf) < tolerance
        end
        expanded = closed_orbit_spin(spin_ring(SBend, 40; fringe=false), beam)
        @test expanded.tune ≈ turns atol = 3e-5

        # the invariant spin field at z, carried once around by the equation, is the field there
        ring = spin_ring(ExactBend, 20; fringe=false)
        field(z) = invariant_spin_field(ring, z, beam)
        z = start + SVector(1e-3, 0.0, 1e-3, 0.0, 0.0, 0.0)
        z1, R1 = bmt_map(ring, z, beam; n=800)
        @test norm(field(z).n - spin.n0[1, :]) > 1e-3
        @test R1 * field(z).n ≈ field(z1).n atol = 5e-8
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

    # In six dimensions, with a cavity that acts on the orbit
    for (kind, energy, volt, offset) in ((:electron, 5e9, -4e6, [1e-3, 0, 1e-3, 0, 0, 5e-4]),
                                         (:proton, 24e9, 20e6, [5e-4, 0, 5e-4, 0, 0, 0]))
        beam = spin_beam(kind, energy)
        base = spin_ring(ExactBend, 20; fringe=false)
        rf = RFCavity(0.2, volt, 132 * 2.99792458e8 * beam.beta / (total_length(base) + 0.2);
                      energy=energy, charge=beam.charge, fringe_entrance=1, fringe_exit=1)
        ring6 = Lattice([base.elements; rf]; periodic=true)
        co6 = find_closed_orbit_6d(ring6, beam; tol=1e-12)
        z = co6 + SVector{6}(offset)
        z1, R = bmt_map(ring6, z, beam; n=800)
        g, g1 = (invariant_spin_field(ring6, x, beam; orbit=co6, tol=2e-6) for x in (z, z1))
        @test R * g.n ≈ g1.n atol = 5e-7
    end
end

@testset "Linac" begin
    # Ten FODO cells with two correctors, at 3 GeV and with two accelerating cavities of 1 m in
    # each cell. The Thomas-BMT equation is integrated through all of it.
    function linac(energy, volt, m; edges...)
        beam = Beam(energy)
        E = energy
        p() = p0c(Beam(E)) / p0c(beam)
        line = AbstractElement[]
        for i in 1:10
            for sign in (1, -1)
                push!(line, Quadrupole(0.2, 2sign * p(); num_int_steps=10), Drift(0.3))
                volt == 0 ? push!(line, Drift(1.0)) :
                    append!(line, [RFCavity(1 / m, -volt / m, 2.856e9; philag=pi / 2, energy=energy,
                                            charge=-1.0, edges...) for _ in 1:m])
                push!(line, Drift(0.3))
                E += volt
            end
            i == 3 && push!(line, Corrector(0.1, 0.0, 1e-4 * p()))
            i == 6 && push!(line, Corrector(0.1, -1e-4 * p(), 0.0))
        end
        return Lattice(line), beam
    end
    r = SVector(1e-4, 5e-5, -5e-5, 2e-5, 0.0, 0.0)
    line, beam = linac(3e9, 0.0, 1)
    r1, R = spin_map(line, r, beam)
    field, S = bmt_map(line, r, beam)
    @test norm(r1 - field, Inf) < 2e-9
    @test norm(R - S, Inf) < 5e-9
    both = (fringe_entrance=1, fringe_exit=1)
    for (energy, volt) in ((1e8, 1e7), (1e9, 2e7), (1e10, 2e7))
        whole, beam = linac(energy, volt, 1)
        _, S = bmt_map(whole, r, beam)
        errors = [norm(spin_map(linac(energy, volt, 4; edges...)[1], r, beam)[2] - S, Inf) for edges in (both, (;))]
        @test errors[1] < 5e-8
        @test errors[2] > 3e-6
    end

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
    # turned sideways inside a magnet
    for magnet in (Quadrupole(0.3, 1e3), SBend(0.3, 0.1; polynom_b=[0, 1e3, 0, 0]), Solenoid(0.3, 200.0),
                   Corrector(0.0, 2.0, 0.0), StrongThinGaussianBeam(1.0, 1e-3, 1e-3))
        _, S = track_spin(Lattice([magnet, Drift(1.0)]), [0.02 0 0.02 0 0 0], [0 1.0 0], beam)
        @test all(isnan, S)
        _, S = track_spin!([0.02 0 0.02 0 0 0], [0 1.0 0],
                           GPULattice(Lattice([magnet, Drift(1.0)]), beam; dtype=Float64))
        @test all(isnan, S)
    end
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

@testset "Beam-beam lens" begin
    r = SVector(3e-5, 1e-4, -2e-5, 2e-4, 0.0, 0.0)
    strong(speed) = M_ELECTRON / sqrt(1 - speed^2)
    # Direct integration of the Lorentz force and the Thomas-BMT equation in the field of a
    # bunch that comes from the front. The kick of the lens is that for the speed of light.
    for (kind, energy, amplitude, sx, sy, reference) in (
            (:electron, 5e9, 2e-9, 2e-5, 2e-5, [0.9999995811239,5.134318638166e-07,0.0009152878036431,4.506956592695e-08,0.9999998138328,-0.0006101920216329,-0.0009152879465386,0.0006101918072896,0.9999993949568]),
            (:electron, 18e9, 3e-9, 9e-5, 8e-6, [0.9999997599408,1.37771817824e-06,0.000692904398417,5.531994665984e-07,0.9999961171621,-0.002786693470258,-0.0006929055472598,0.002786693184601,0.999995877103]),
            (:proton, 275e9, -1e-9, 9e-5, 8e-6, [0.999995778772,1.523173234821e-05,-0.002905547487577,1.872173697946e-05,0.9999317237474,0.01168535378565,0.002905527095864,-0.011685358856,0.9999275025224]))
        beam = spin_beam(kind, energy)
        thin = StrongThinGaussianBeam(amplitude, sx, sy)
        _, R = spin_map(Lattice([thin]), r, beam)
        @test norm(R - rows(reference), Inf) < (kind === :electron ? 1e-11 : 1e-7)
        sliced = StrongGaussianBeam(1.0, M_ELECTRON, 1.0, 1, 1e12, [sx, sy]; kick_scale=amplitude)
        @test spin_map(Lattice([sliced]), r, beam)[2] ≈ R atol = 1e-12
    end
    # Below the speed of light the rotation per deflection depends on both speeds.
    beam = Beam(2e9; mass=M_PROTON, charge=1.0)
    for (speed, ratio) in ((1 - 1e-12, 4.125822), (0.6, 3.965168))
        lens = StrongGaussianBeam(1.0, M_ELECTRON, 1.0, 1, strong(speed), [1e-4, 1e-4]; kick_scale=1e-9)
        out, R = spin_map(Lattice([lens]), r, beam)
        turned = hypot(R[3, 2] - R[2, 3], R[1, 3] - R[3, 1]) / 2
        @test turned / norm(out[[2, 4]] - r[[2, 4]]) ≈ ratio atol = 2e-6
    end
    # A round lens in a ring, and its Taylor map
    ring = Lattice([spin_ring(SBend, 4).elements; StrongThinGaussianBeam(2e-9, 1e-4, 1e-4)]; periodic=true)
    beam = Beam(5e9)
    co = SVector{6}(closed_orbit_spin(ring, beam).orbit[1, :])
    z = co + SVector(1e-4, 0.0, 1e-4, 0.0, 0.0, 0.0)
    f = invariant_spin_field(ring, z, beam)
    z1, S1 = track_spin(ring, z, f.n, beam)
    @test S1 ≈ invariant_spin_field(ring, z1, beam).n atol = 1e-8
    x0 = SVector(3e-5, 1e-4, -2e-5, 2e-4, 0.0, 0.0)
    for lens in (StrongThinGaussianBeam(2e-9, 1e-4, 1e-4),
                 StrongGaussianBeam(1.0, M_PROTON, 1.0, 10^11, 1e11, [1e-4, 1e-4]; weak_beam=beam, nzslice=2))
        _, series = spin_map(Lattice([lens]), polyseries_variables(x0; order=1), beam)
        h = 1e-8
        step = SVector(h, 0, 0, 0, 0, 0)
        slope = (spin_map(Lattice([lens]), x0 + step, beam)[2] - spin_map(Lattice([lens]), x0 - step, beam)[2]) / 2h
        @test [PolySeries.element(series[a, b], [1, 0, 0, 0, 0, 0]) for a in 1:3, b in 1:3] ≈ slope rtol = 1e-6
    end
end

radiating(lat, rad) = Lattice(AbstractElement[
    hasproperty(e, :rad) ? TrackPad._replace_element_fields(e, (rad=rad,)) : e for e in lat.elements];
    periodic=lat.periodic)

@testset "Other codes" begin
    # Comparisons, not references. Bmad 20261217, with Runge-Kutta tracking through hard-edge
    # fields; it gives (n0, tune) or the equivalent (-n0, 1 - tune).
    for (kind, energy, tune, n0, tolerance) in (
            (:electron, 5e9, 0.347307470647, [0.005015712131737673, 0.9999701004686155, 0.005885643601034488], 1e-8),
            (:proton, 24e9, 1 - 0.147800312914, [0.19948579412468206, 0.954359659326829, -0.22226798823047822], 2e-7))
        spin = closed_orbit_spin(spin_ring(ExactBend, 40; fringe=false), spin_beam(kind, energy))
        @test spin.tune ≈ tune atol = tolerance
        @test spin.n0[1, :] ≈ n0 atol = tolerance
    end
    # Xsuite (xtrack 0.122), whose solenoid does not turn the spin at its ends, on the ring without it
    for (kind, energy, tune, n0) in (
            (:electron, 5e9, 0.3471396804, [0.0069629825506736685, 0.9999622129059285, -0.0052047703386179645]),
            (:proton, 24e9, 1 - 0.1452574406, [0.1698685160344618, 0.9702632776742525, -0.17243508708225924]))
        spin = closed_orbit_spin(spin_ring(ExactBend, 40; fringe=false, solenoid=false), spin_beam(kind, energy))
        @test spin.tune ≈ tune atol = 1e-8
        @test spin.n0[1, :] ≈ n0 atol = 2e-6
    end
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

    # Bmad's `beambeam` element: 18 GeV electrons through 6.9e10 protons of 275 GeV
    r = SVector(3e-5, 1e-4, -2e-5, 2e-4, 0.0, 0.0)
    beam = Beam(18e9)
    lens = StrongThinGaussianBeam(beambeam_amplitude(beam, 6.9e10, -1), 9e-5, 8e-6)
    out, R = spin_map(Lattice([lens]), r, beam)
    @test out[2] - r[2] ≈ 3.04647521825e-05 rtol = 1e-7
    @test norm(R - rows([0.999999187297,4.02702734068e-06,0.00127490769236,2.50995521834e-06,0.999986854932,-0.0051273732387,-0.00127491158169,0.00512737227163,0.99998604223]), Inf) < 1e-9
end

@testset "Sokolov-Ternov spin flips" begin
    st = 8 / (5 * sqrt(3))
    # flat ring: the textbook polarization and time
    flat = Lattice(repeat([Quadrupole(0.3, 1.0), Drift(1.0), SBend(1.0, 2pi / 24), Drift(1.0),
                           Quadrupole(0.3, -1.0), Drift(1.0), SBend(1.0, 2pi / 24), Drift(1.0)], 12);
                   periodic=true)
    for charge in (-1.0, 1.0)
        beam = Beam(1.5e9; charge=charge)
        p = radiative_polarization(flat, beam)
        ρ = 24 / 2pi
        r_e, ƛ = classical_radius(beam), 3.8615926796e-13
        rate = 5 * sqrt(3) / 8 * r_e * ƛ * 2.99792458e8 * beam.gamma^5 / ρ^3 * 24 / total_length(flat)
        @test p.polarization ≈ st
        @test p.time ≈ 1 / rate rtol = 1e-6
        @test p.time_depolarization > 1e15 * p.time
        @test p.polarization == p.polarization_st || p.polarization ≈ p.polarization_st
    end

    # The build-up in tracking, from an unpolarized beam, has the rate of the formula.
    beam = Beam(1.5e9)
    ring = spin_ring(SBend, 8)
    p = radiative_polarization(ring, beam)
    orbit = SVector{6}(closed_orbit_spin(ring, beam).orbit[1, :])
    turns = 20
    _, S = track_spin(radiating(ring, 1), orbit, zero(SVector{3}), beam; nturns=turns, sokolov_ternov=:average)
    revolution = total_length(ring) / (beam.beta * 2.99792458e8)
    @test dot(S, p.n0[1, :]) ≈ p.polarization_st * turns * revolution / p.time_st rtol = 5e-3
    # without radiation nothing flips, and the tracked orbit is that of `track`
    r1, _ = track_spin(radiating(ring, 2), orbit, zero(SVector{3}), beam; nturns=3, sokolov_ternov=:average, radiation_seed=5)
    @test r1 == track(radiating(ring, 2), orbit, beam; nturns=3, radiation_seed=5)
    @test_throws ArgumentError track_spin(ring, orbit, zero(SVector{3}), beam; sokolov_ternov=:average)
    @test_throws ArgumentError track_spin(radiating(ring, 1), orbit, zero(SVector{3}), beam; sokolov_ternov=:maybe)
    proton = Beam(24e9; mass=M_PROTON, charge=1.0)
    @test_throws ArgumentError track_spin(radiating(ring, 1), orbit, zero(SVector{3}), proton; sokolov_ternov=:average)
    @test_throws ArgumentError radiative_polarization(ring, proton)

    # One slice with a large rate. The mean relaxes as the equation of Baier, Katkov and
    # Strakhovenko; flips of single spins have the same mean for spins along `up`.
    v, up = SVector(0.0, 0.0, 1.0), SVector(0.0, 1.0, 0.0)
    context(particle) = TrackPad._radiation_context(Float64, beam, 1, 0, 1, particle)
    g = 0.3
    relaxed = TrackPad._flip(TrackPad._MeanFlips(), SVector(0.5, 0.2, 0.6), g, v, up, context(1), 1)
    @test relaxed ≈ [0.5 * exp(-g), st + (0.2 - st) * exp(-g), 0.6 * exp(-7g / 9)]
    count, flipped = 200_000, Dict(1.0 => 0, -1.0 => 0)
    for sign in (1.0, -1.0), i in 1:count
        S1 = TrackPad._flip(TrackPad._RandomFlips(), sign * up, 0.02, v, up, context(i), sign > 0 ? 1 : 2)
        flipped[sign] += S1 == -sign * up
    end
    for sign in (1.0, -1.0)
        expected = count * -expm1(-0.01 * (1 - sign * st))
        @test abs(flipped[sign] - expected) < 5 * sqrt(expected)
    end
    # reproducible, and independent of threads
    hot = Beam(50e9)
    bend = radiating(Lattice([SBend(1.0, 0.2; num_int_steps=20)]), 1)
    coords, spins = zeros(400, 6), repeat([0.0 -1.0 0.0], 400)
    _, s1 = track_spin(bend, coords, spins, hot; sokolov_ternov=:random, radiation_seed=9)
    _, s2 = track_spin(bend, coords, spins, hot; sokolov_ternov=:random, radiation_seed=9, threaded=true)
    @test s1 == s2
    @test all(i -> norm(s1[i, :]) ≈ 1, 1:400)
end

@testset "Radiative polarization" begin
    beam = Beam(5e9)
    # ∂n/∂δ is the slope of the invariant spin field along the recoil of a photon, which
    # takes momentum in the direction of flight.
    ring = spin_ring(ExactBend, 20; fringe=false)
    p = radiative_polarization(ring, beam)
    on_orbit = closed_orbit_spin(ring, beam)
    co = SVector{6}(on_orbit.orbit[1, :])
    recoil = SVector(0.0, co[2], 0.0, co[4], 0.0, 1.0) * 1e-5
    field(x) = invariant_spin_field(ring, co + x, beam; tol=1e-11, max_turns=2^16).n
    @test (field(recoil) - field(-recoil)) / 2e-5 ≈ p.dn_ddelta[1, :] rtol = 1e-4
    @test p.dn_ddelta[end, :] ≈ p.dn_ddelta[1, :] rtol = 1e-5
    @test p.tune ≈ on_orbit.tune atol = 1e-6
    @test 1 / p.time ≈ 1 / p.time_st + 1 / p.time_depolarization

    # Two codes that evaluate the same formula. Bmad: ∂n/∂δ of its spin map integrated over bends
    # cut into 8 slices. (Its printed summary
    # samples each magnet once, too little where the spin turns by 3 rad in a bend.)
    @test p.polarization ≈ 0.08941 rtol = 3e-3
    @test p.time_st / p.time_depolarization ≈ 9.135 rtol = 3e-3
    @test p.polarization_st ≈ 0.923217 atol = 1e-5
    @test p.time_st / 60 ≈ 0.0968 atol = 5e-5

    # Xsuite with bends cut into 40 slices, without solenoid, without and with RF. It keeps px
    # and py when a photon is emitted, hence the 0.3 %.
    ring = spin_ring(ExactBend, 20; fringe=false, solenoid=false)
    p = radiative_polarization(ring, beam)
    @test p.polarization ≈ 0.12425872 rtol = 3e-3
    @test p.polarization_st ≈ 0.9233667 atol = 1e-5
    @test p.time_st ≈ 5.80694955 rtol = 1e-4
    @test p.time_depolarization ≈ 0.91280747 rtol = 4e-3
    rf = RFCavity(0.0, -4e6, 132 * 2.99792458e8 * beam.beta / total_length(ring); energy=5e9, charge=-1.0)
    ring = Lattice([ring.elements; rf]; periodic=true)
    p = radiative_polarization(ring, beam; orbit=find_closed_orbit_6d(ring, beam; tol=1e-12))
    @test p.tune ≈ 0.34716532882 atol = 1e-7
    @test p.polarization ≈ 0.12128262 rtol = 3e-3
    @test p.time ≈ 0.77017968 rtol = 4e-3

    # other magnets that radiate, and the kinds of bend
    line(bend, wiggler) = Lattice(repeat([Quadrupole(0.3, 1.0), Drift(0.5), wiggler, Drift(0.5), bend,
        Quadrupole(0.3, -1.0), Drift(1.0), bend], 12); periodic=true)
    straight = line(SBend(1.0, 2pi / 24), Drift(0.4))
    wiggling = line(SBend(1.0, 2pi / 24), Wiggler(0.4; lw=0.1, Bmax=1.0, energy=5e9))
    a, b = radiative_polarization(straight, beam), radiative_polarization(wiggling, beam)
    # ∮κ³ds of a wiggler with κ = κ₀|cos| is 4/(3π) κ₀³ L; its field alternates, so it only depolarizes
    ρ = 24 / 2pi
    more = 12 * 0.4 * 4 / (3pi) * (2.99792458e8 / p0c(beam))^3
    @test b.polarization_st / a.polarization_st ≈ 24 / ρ^3 / (24 / ρ^3 + more) rtol = 1e-3
    for bend in (LBend(1.0, 2pi / 24), ExactBend(1.0, 2pi / 24; num_int_steps=0))
        @test radiative_polarization(line(bend, Drift(0.4)), beam).time_st ≈ a.time_st rtol = 1e-6
    end
end

@testset "Packed kernels" begin
    # the kernels that run on a GPU, on the CPU backend
    beam = Beam(5e9)
    base = spin_ring(SBend, 4)
    rf = (energy=5e9, charge=-1.0)
    elements = [base.elements; Octupole(0.1, 50.0); RFCavity(0.1, -2e6, 5e8; philag=0.1, rf...);
                RFCavity(0.1, -2e7, 5e8; rf..., fringe_entrance=1, fringe_exit=1);
                ThinMultipole(0.1, [1e-5, 0.1, 0, 0], [0, 0.1, 1.0, 0]); Marker(:m);
                SBend(0.5, 1e-3, 0.01, 0.02; polynom_a=[1e-4, 0, 0, 0], polynom_b=[1e-4, 0.1, 0, 0],
                      fringe_bend_entrance=3, fringe_bend_exit=2, fint1=0.5, gap=0.02);
                StrongThinGaussianBeam(1e-9, 1e-4, 3e-5); Patch(; tilt=0.01, x_pitch=1e-3, y_pitch=1e-3);
                Patch(; tilt=-0.01)]
    ring = Lattice(AbstractElement[elements...]; periodic=true)
    n = 40
    coords = [1e-3 1e-4 1e-3 -1e-4 0 1e-3] .* range(-1, 1; length=n)
    spins = repeat([0.0 0.6 0.8], n)
    for (T, tolerance) in ((Float64, 1e-12), (Float32, 3e-5))
        packed = GPULattice(ring, beam; dtype=T)
        c, s = track_spin!(T.(coords), T.(spins), packed; nturns=5)
        @test c ≈ track!(T.(coords), packed; nturns=5) rtol = 100 * eps(T)
        c1, s1 = track_spin(ring, T.(coords), T.(spins), beam; nturns=5)
        @test s ≈ s1 atol = tolerance * sqrt(3n)
        @test all(i -> isapprox(norm(s[i, :]), 1; atol=20 * eps(T)), 1:n)
    end
    lost = [1e-3 0 0 0 0 0; NaN 0 0 0 0 0]
    _, s = track_spin!(lost, [0 1.0 0; 0 1.0 0], GPULattice(ring, beam; dtype=Float64))
    @test all(isnan, s[2, :]) && !any(isnan, s[1, :])
    # The first particle passes |x| = 1 and is back on the axis at the end. The others are
    # outside the limits or have hardly any momentum; the cavity stops some of them.
    away = AbstractElement[Corrector(0.0, 0.5, 0.0), Drift(3.0), Corrector(0.0, -1.0, 0.0), Drift(3.0),
                           Corrector(0.0, 0.5, 0.0)]
    slow = Beam(kinetic=20e6, mass=M_PROTON, charge=1.0)
    stopping = AbstractElement[RFCavity(0.2, 2e7, 5e8; energy=slow.energy), Solenoid(0.2, 0.5), Drift(0.5)]
    wild(x, spread) = [1e-3 0 0 0 0 0; 0 0 0 0 0 -0.21;
                       [(j == 1 ? x : 0.0) + spread[j] * sin(7i + 3j^2) for i in 1:300, j in 1:6]]
    for (elements, b, coords) in ((away, beam, wild(-0.8, (0.3, 0.02, 0.3, 0.02, 0.1, 0.01))),
                                  (stopping, slow, wild(0.0, (0.1, 0.05, 0.1, 0.05, 1.0, 0.1))))
        line = Lattice(elements)
        c, s = track_spin!(copy(coords), repeat([0.0 0.6 0.8], 302), GPULattice(line, b; dtype=Float64))
        c1, s1 = track_spin(line, coords, repeat([0.0 0.6 0.8], 302), b)
        @test isnan.(c) == isnan.(c1) && isnan.(s) == isnan.(s1)
        @test all(isnan, s[elements === away ? 1 : 2, :]) && 20 < count(!isnan, s[:, 1]) < 290
        @test maximum(abs, filter(!isnan, s - s1)) < 1e-10
    end

    on_orbit = closed_orbit_spin(base, beam)
    points = on_orbit.orbit[1:1, :] .+ [1e-3 0 1e-3 0 0 0; 5e-4 0 -5e-4 1e-4 0 0; 0 0 0 0 0 0]
    f = invariant_spin_field(base, points, beam)
    g = invariant_spin_field(GPULattice(base, beam; dtype=Float64), points, on_orbit; nturns=2048)
    @test g.n ≈ f.n atol = 1e-8
    @test g.tune ≈ f.tune atol = 1e-8
    @test g.plim ≈ f.plim atol = 1e-8
    @test maximum(g.error) < 1e-6
    g = invariant_spin_field(GPULattice(base, beam; dtype=Float32), Float32.(points), on_orbit; nturns=1024)
    @test g.n ≈ f.n atol = 2e-4

    ion = Beam(5e10; mass=2.0e10)
    @test track!(zeros(1, 6), GPULattice(Lattice([Drift(1.0)]), ion; dtype=Float64)) == zeros(1, 6)
    @test_throws ArgumentError track_spin!(zeros(1, 6), zeros(1, 3), GPULattice(Lattice([Drift(1.0)]), ion; dtype=Float64))
    @test_throws ArgumentError track_spin!(zeros(1, 6), zeros(2, 3), GPULattice(ring, beam; dtype=Float64))
    @test_throws ArgumentError track_spin!(zeros(1, 6), zeros(1, 3), GPULattice(Lattice([Drift(1.0)]), beam; dtype=Float64); nturns=2)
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
    @test_throws ArgumentError spin_map(Lattice([LorentzBoost(0.01)]), r, beam)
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
