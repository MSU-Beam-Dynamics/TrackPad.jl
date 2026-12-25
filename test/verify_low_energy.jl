using Test
using TrackPad
using StaticArrays
using LinearAlgebra
using PolySeries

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

# An electron through the gap of a cavity: axisymmetric field from its profile E(s) on
# the axis, to first order in r. Returns the energy gain [eV] and Δpr/(r P0) [1/m].
function gap_reference(kinetic, volt, freq, phase; rms=0.01, r0=1e-4, n=4000)
    mc2, w = TrackPad.M_ELECTRON, 2pi * freq / TrackPad.C_LIGHT
    profile(s) = volt / (sqrt(2pi) * rms) * exp(-s^2 / (2rms^2))
    p0 = sqrt((kinetic + mc2)^2 - mc2^2)
    function rhs(u, s)
        r, pr, ps, ct = u
        energy = sqrt(mc2^2 + pr^2 + ps^2)
        e = profile(s); de = -s / rms^2 * e
        es = e * cos(w * ct + phase)
        er = -r / 2 * de * cos(w * ct + phase)
        b = -r / 2 * w * e * sin(w * ct + phase)
        return SVector(pr / ps, (er * energy - ps * b) / ps, (es * energy + pr * b) / ps, energy / ps)
    end
    L = 8rms; h = 2L / n
    u = SVector(r0, 0.0, p0, -L * (kinetic + mc2) / p0)
    for i in 1:n
        s = -L + (i - 1) * h
        k1 = rhs(u, s); k2 = rhs(u + h / 2 * k1, s + h / 2)
        k3 = rhs(u + h / 2 * k2, s + h / 2); k4 = rhs(u + h * k3, s + h)
        u += h / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return sqrt(mc2^2 + u[2]^2 + u[3]^2) - kinetic - mc2, u[2] / p0 / r0
end

@testset "Transverse RF focusing" begin
    freq, rms = 500e6, 0.01
    k = 2pi * freq / TrackPad.C_LIGHT
    @testset "against a particle in the field of a gap" begin
        # 1 kV: the focusing of second order in the voltage is negligible
        for kinetic in (350e3, 1e6, 1e7), phase in (-pi / 2, pi / 2)
            beam = Beam(kinetic=kinetic, charge=1.0)
            transit = exp(-(k * rms / beam.beta)^2 / 2)
            cavity = RFCavity(0.0, 1e3 * transit, freq; philag=pi / 2 - phase, energy=beam.energy)
            gain, focus = gap_reference(kinetic, 1e3, freq, phase; rms=rms)
            r = pass!(cavity, SVector(1e-4, 0.0, 2e-4, 0.0, 0.0, 0.0), 1 / beam.beta)
            @test r[2] / 1e-4 ≈ focus rtol = 2e-3
            @test r[4] / 2e-4 ≈ focus rtol = 2e-3
            @test r[6] * p0c(beam) ≈ gain atol = 0.02
        end
        # a particle of another energy than the beam is focused by its own speed
        for energy in (350e3, 1e6), delta in (-0.1, 0.1, 0.5), phase in (-pi / 2, pi / 2)
            beam = Beam(kinetic=energy, charge=1.0)
            kinetic = beam.energy + delta * p0c(beam) - beam.mass
            particle = Beam(kinetic=kinetic, charge=1.0)
            transit = exp(-(k * rms / particle.beta)^2 / 2)
            cavity = RFCavity(0.0, 1e3 * transit, freq; philag=pi / 2 - phase, energy=beam.energy)
            _, focus = gap_reference(kinetic, 1e3, freq, phase; rms=rms)
            r = pass!(cavity, SVector(1e-4, 0.0, 2e-4, 0.0, 0.0, delta), 1 / beam.beta)
            @test r[2] / 1e-4 ≈ focus * p0c(particle) / p0c(beam) rtol = 2e-3
            @test r[4] / 2e-4 ≈ focus * p0c(particle) / p0c(beam) rtol = 2e-3
        end
        # bunching (a late particle gains more) defocuses
        beam = Beam(kinetic=350e3, charge=1.0)
        cavity = RFCavity(0.0, 1e3, freq; philag=Float64(pi), energy=beam.energy)
        late = pass!(cavity, SVector(1e-4, 0.0, 0.0, 0.0, -1e-3, 0.0), 1 / beam.beta)
        @test late[6] > 0 && late[2] > 0
    end

    beam = Beam(kinetic=350e3)
    beti = 1 / beam.beta
    cavity(; energy=beam.energy, L=0.0) =
        RFCavity(L, 1e5, freq, 2e-3; philag=0.7, energy=energy, charge=-1.0)
    r = SVector(1.5e-2, 1e-3, -1e-2, 2e-3, 5e-3, 1e-3)

    @testset "symplectic, and gone for β0 = 1" begin
        J = zeros(6, 6)
        for i in (1, 3, 5); J[i, i+1] = 1; J[i+1, i] = -1; end
        accel = AccelCavity(0.0; volt=1e5, freq=freq, phis=0.4, energy=beam.energy, charge=-1.0)
        long_accel = AccelCavity(0.1; volt=1e5, freq=freq, phis=0.4, energy=beam.energy, charge=-1.0)
        for elem in (cavity(), cavity(L=0.1), accel, long_accel)
            M = hcat((begin
                e = SVector{6}(ntuple(i -> i == j ? 1e-5 : 0.0, 6))
                (pass!(elem, r + e, beti) - pass!(elem, r - e, beti)) / 2e-5
            end for j in 1:6)...)
            @test norm(M' * J * M - J, Inf) < 1e-8
        end
        fast = pass!(cavity(), r, 1.0)
        @test fast[2] == r[2] && fast[4] == r[4]
        v = -1e5 / beam.energy
        @test fast[6] == r[6] - v * sin(-2pi * freq * ((r[5] + 2e-3) / TrackPad.C_LIGHT) - 0.7)
        ring = Beam(5e9)
        @test abs(pass!(cavity(energy=ring.energy), r, 1 / ring.beta)[2] - r[2]) < 1e-13
    end

    @testset "AccelCavity has the kick of RFCavity" begin
        accel(L; phis=0.4) = AccelCavity(L; volt=1e5, freq=freq, phis=phis, energy=beam.energy)
        rf(L; phis=0.4) = RFCavity(L, 1e5, freq; philag=-phis - pi, energy=beam.energy)
        reference_gain = 1e5 / p0c(beam) * sin(0.4)
        @test pass!(accel(0.0), r, beti) ≈
              pass!(rf(0.0), r, beti) - SVector(0, 0, 0, 0, 0, reference_gain) atol = 1e-14
        # its length is a drift around the kick: the same element at phis = 0
        @test pass!(accel(0.3; phis=0.0), r, beti) ≈ pass!(rf(0.3; phis=0.0), r, beti) atol = 1e-14
        half = Drift(0.15)
        @test pass!(accel(0.3), r, beti) ==
              pass!(half, pass!(accel(0.0), pass!(half, r, beti), beti), beti)
    end

    @testset "packed kernel, Taylor map" begin
        line = Lattice(AbstractElement[cavity(L=0.1), Drift(0.2), cavity()])
        coords = permutedims(hcat(Vector(r), zeros(6)))
        for T in (Float64, Float32)
            packed = track!(T.(coords), GPULattice(line, beam; dtype=T))
            @test packed ≈ track!(copy(coords), line, beam) atol = (T === Float64 ? 1e-15 : 1e-7)
        end
        orbit = zeros(6)
        map6 = tpsa_map(line, beam; order=1, closed_orbit=orbit)
        M = [element(map6[i], [Int(m == j) for m in 1:6]) for i in 1:6, j in 1:6]
        @test M ≈ transfer_map(line, beam; reference=SVector{6}(orbit)) atol = 1e-7
    end
end

# Lorentz force on a particle that starts with the coordinates `r` at the entrance of a wave
# `E0 cos(ω(s/β0c - t) - philag + π/2)`. The wave fills `0 < s < L` and ends in edges of width
# `w`; the field is right to second order in the offset, which has to be small against `w`.
# Returns the coordinates at `L`, extrapolated to sharp edges.
function structure_reference(beam, volt, L, freq, philag, r::SVector{6})
    a, b, c = (_smooth_structure(beam, volt, L, freq, philag, r, w) for w in (4e-3, 2e-3, 1e-3))
    return (8c - 6b + a) / 3
end

function _smooth_structure(beam, volt, L, freq, philag, r, w)
    k, p0, margin = 2pi * freq / TrackPad.C_LIGHT, p0c(beam), 10w
    wave = (; field=volt / L, L, w, k, kz=k / beam.beta, phase=philag - pi / 2,
            q=beam.charge, mc2=beam.mass)
    longitudinal(energy, px, py) = sqrt(energy^2 - beam.mass^2 - px^2 - py^2)
    start = beam.energy + r[6] * p0
    ps = longitudinal(start, r[2] * p0, r[4] * p0)
    u = SVector(r[1] - r[2] * p0 / ps * margin, r[2] * p0, r[3] - r[4] * p0 / ps * margin, r[4] * p0,
                -r[5] - start / ps * margin, start)
    n = ceil(Int, (L + 2margin) / (w / 40))
    ds = (L + 2margin) / n
    for i in 0:n-1
        s = -margin + i * ds
        k1 = _wave_force(u, s, wave)
        k2 = _wave_force(u + ds / 2 * k1, s + ds / 2, wave)
        k3 = _wave_force(u + ds / 2 * k2, s + ds / 2, wave)
        k4 = _wave_force(u + ds * k3, s + ds, wave)
        u += ds / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    ps = longitudinal(u[6], u[2], u[4])
    return SVector(u[1] - u[2] / ps * margin, u[2] / p0, u[3] - u[4] / ps * margin, u[4] / p0,
                   L / beam.beta - u[5] + u[6] / ps * margin, (u[6] - beam.energy) / p0)
end

# d/ds of (x, px, y, py, ct, energy), in eV and m
function _wave_force(u::SVector{6}, s, wave)
    x, px, y, py, ct, energy = u
    (; w, k, kz, q) = wave
    a, b = tanh(s / w), tanh((s - wave.L) / w)
    h = wave.field * (a - b) / 2                               # envelope and its derivatives
    h1 = wave.field * (b^2 - a^2) / 2w
    h2 = wave.field * (b * (1 - b^2) - a * (1 - a^2)) / w^2
    sn, cs = sincos(kz * s - k * ct + wave.phase)
    dds, ddt = h1 * cs - kz * h * sn, k * h * sn               # ∂E/∂s, ∂E/∂(ct) on the axis
    Es = h * cs - (x^2 + y^2) / 4 * (h2 * cs - 2kz * h1 * sn - (kz^2 - k^2) * h * cs)
    momentum = SVector(px, py, sqrt(energy^2 - wave.mc2^2 - px^2 - py^2))
    E = SVector(-x / 2 * dds, -y / 2 * dds, Es)
    cB = SVector(-y / 2 * ddt, x / 2 * ddt, 0.0)
    ps = momentum[3]
    force = q * (E * energy + cross(momentum, cB)) / ps
    return SVector(px / ps, force[1], py / ps, force[2], energy / ps, q * dot(E, momentum) / ps)
end

@testset "RF edge focusing" begin
    both = (fringe_entrance=1, fringe_exit=1)
    form = kron(Matrix(1.0I, 3, 3), [0 1; -1 0])
    r = SVector(5e-3, 2e-3, -3e-3, 1e-3, 2e-3, 1e-3)
    @test_throws ArgumentError RFCavity(0.0, 1e6, 1e9; both...)
    @test_throws ArgumentError AccelCavity(0.0; volt=1e6, freq=1e9, fringe_exit=1)
    # a particle that the field stops is lost, without an error
    slow = Beam(kinetic=350e3)
    for edge in (both, (fringe_entrance=0, fringe_exit=0)), philag in 0.0:0.5:6.0
        cavity = RFCavity(0.2, 5e6, 1.3e9; philag=philag, energy=slow.energy, charge=-1.0, edge...)
        @test pass!(cavity, r, 1 / slow.beta) isa SVector{6,Float64}
    end

    @testset "symplectic, kernels, Taylor map" for (beam, v) in (
            (Beam(kinetic=350e3), 0.05), (Beam(1e8), 0.05),
            (Beam(kinetic=20e6; mass=M_PROTON, charge=1.0), 0.002))
        rf = (energy=beam.energy, charge=beam.charge)
        volt = v * p0c(beam)
        cavity(; edges...) = RFCavity(0.2, volt, 1.3e9, 1e-3; philag=0.9, rf..., edges...)
        accel(; edges...) = AccelCavity(0.2; volt=volt, freq=1.3e9, phis=0.4, rf..., edges...)
        beti = 1 / beam.beta
        for elem in (cavity(; both...), accel(; both...), cavity(fringe_entrance=1),
                     cavity(fringe_exit=1))
            M = transfer_map(Lattice([elem]), beam; reference=r, h=1e-6)
            @test norm(M' * form * M - form, Inf) < 1e-8
        end
        @test pass!(cavity(; both...), r, beti)[2] != pass!(cavity(), r, beti)[2]
        # an uncharged beam sees nothing
        @test pass!(RFCavity(0.2, volt, 1.3e9; both..., energy=beam.energy, charge=0.0), r, beti) ==
              pass!(RFCavity(0.2, 0.0, 1.3e9; energy=beam.energy), r, beti)

        line = Lattice([cavity(; both...), Drift(0.2), cavity(fringe_exit=1)])
        coords = permutedims(hcat(Vector(r), zeros(6)))
        for T in (Float64, Float32)
            packed = track!(T.(coords), GPULattice(line, beam; dtype=T))
            @test packed ≈ track!(copy(coords), line, beam) atol = (T === Float64 ? 1e-15 : 1e-6)
        end
        map6 = tpsa_map(line, beam; order=1, closed_orbit=Vector(r))
        M = [element(map6[i], [Int(m == j) for m in 1:6]) for i in 1:6, j in 1:6]
        @test M ≈ transfer_map(line, beam; reference=r, h=1e-6) atol = 1e-6
    end

    @testset "size on crest" for beam in (Beam(kinetic=350e3), Beam(1e8))
        L, v = 0.1, 1e-3
        sliced(m; edges...) = Lattice([RFCavity(L / m, v / m * p0c(beam), 1e9; philag=-pi / 2,
            energy=beam.energy, charge=1.0, edges...) for _ in 1:m])
        x0 = 1e-3
        track(line) = linepass(line, SVector(x0, 0, 0, 0, 0, 0.0), beam)
        beta, betagamma = beam.beta, p0c(beam) / beam.mass
        expected = -v^2 / L * (1 / (4beta^2) + 1 / (2betagamma^2))
        # the slices keep the wave in step with a particle that speeds up
        @test (track(sliced(50; both...))[2] - track(sliced(50))[2]) / x0 ≈ expected rtol = 0.01
        # the edges between two slices cancel
        inner = [RFCavity(L / 2, v / 2 * p0c(beam), 1e9; philag=-pi / 2, energy=beam.energy,
                          charge=1.0, edges...) for edges in ((fringe_entrance=1,), (fringe_exit=1,))]
        @test track(sliced(2; both...)) ≈ track(Lattice(inner)) atol = 1e-14
    end

    @testset "against a particle in the field" begin
        for (beam, volt, L, freq) in ((Beam(kinetic=350e3), -4e4, 0.2, 1.3e9),
                                      (Beam(kinetic=20e6; mass=M_PROTON, charge=1.0), 4e5, 0.3, 3.5e8),
                                      (Beam(1e8), -1e7, 0.5, 1.3e9)),
            philag in (pi / 2, 0.8), delta in (0.0, 0.05)

            start = SVector(1e-4, 0, 0, 0, 0, delta)
            field = structure_reference(beam, volt, L, freq, philag, start)
            m = 20
            track(; edges...) = linepass(Lattice([RFCavity(L / m, volt / m, freq; philag=philag,
                energy=beam.energy, charge=beam.charge, edges...) for _ in 1:m]), start, beam)
            with, without = track(; both...) - field, track() - field
            @test abs(with[1]) < 0.01 * abs(without[1])
            @test abs(with[2]) < 0.05 * abs(without[2]) + 5e-9
            @test abs(with[5]) < 3e-6 && abs(with[6]) < 1e-5
        end
    end

    # Ten FODO cells with two cavities of 1 m each and two kicks on the way, orbit in 0.1 mm.
    # The reference integrates the Lorentz force through every cavity.
    @testset "accelerating linac" begin
        for (energy, volt, error) in ((1e8, 1e7, 5e-4), (1e9, 2e7, 1e-4))
            beam = Beam(energy)
            momentum(E) = sqrt(E^2 - beam.mass^2) / p0c(beam)
            pieces(; edges...) = r -> linepass(Lattice([RFCavity(0.25, -volt / 4, 2.856e9; philag=pi / 2,
                energy=energy, charge=-1.0, edges...) for _ in 1:4]), r, beam)
            function linac(cavity)
                E, r = energy, 1e-4 * SVector(1, 0.5, -0.5, 0.2, 0, 0)
                through(elements...) = linepass(Lattice(AbstractElement[elements...]), r, beam)
                for cell in 1:10
                    for sign in (1, -1)
                        r = through(Quadrupole(0.2, 2sign * momentum(E); num_int_steps=10), Drift(0.3))
                        r = cavity(r)
                        r = through(Drift(0.3))
                        E += volt
                    end
                    cell == 3 && (r = through(Corrector(0.1, 0.0, 1e-4 * momentum(E))))
                    cell == 6 && (r = through(Corrector(0.1, -1e-4 * momentum(E), 0.0)))
                end
                return r[1:4] / 1e-4
            end
            field = linac(r -> structure_reference(beam, -volt, 1.0, 2.856e9, pi / 2, r))
            @test linac(pieces(; both...)) ≈ field atol = error
            @test norm(linac(pieces()) - field) > 50 * norm(linac(pieces(; both...)) - field)
        end
    end
end

# An element counts `get_length` metres in `s`, so it has to move a particle that far.
@testset "Elements drift over the length they declare" begin
    L, beam = 0.4, Beam(3e9)
    rf = (volt=1e3, freq=5e8, energy=beam.energy)
    for elem in (Drift(L), Quadrupole(L, 0.0), Sextupole(L, 0.0), Octupole(L, 0.0), SBend(L, 0.0),
                 ExactSBend(L, 0.0), LBend(L, 0.0), Solenoid(L, 0.0), Corrector(L, 0.0, 0.0),
                 ThinMultipole(L, zeros(4), zeros(4)), RFCavity(L, 1e3, 5e8; energy=beam.energy),
                 CrabCavity(L; rf...), AccelCavity(L; rf...),
                 Wiggler(L; lw=0.1, Bmax=1e-6, energy=beam.energy), DriftSC(L), QuadrupoleSC(L),
                 SextupoleSC(L), OctupoleSC(L), SBendSC(L, 0.0), Marker(), Patch())
        r = pass!(elem, SVector(0.0, 1e-3, 0.0, 0.0, 0.0, 0.0), 1 / beam.beta)
        @test r[1] / 1e-3 ≈ TrackPad.get_length(elem) atol = 1e-5
    end
    # a thin multipole's strengths are integrated: the kick is the same at any length
    pa, pb = [0.0, 0.02, -0.5, 8.0], [0.0, 0.1, 1.5, 10.0]
    r, beti = SVector(2e-3, 1e-3, -1e-3, 5e-4, 1e-3, 1e-3), 1 / beam.beta
    long, thin, half = ThinMultipole(L, pa, pb; max_order=3), ThinMultipole(0.0, pa, pb; max_order=3), Drift(L / 2)
    expected = pass!(half, pass!(thin, pass!(half, r, beti), beti), beti)
    @test pass!(long, r, beti) == expected
    packed = track!(permutedims(Vector(r)), GPULattice(Lattice([long]), beam; dtype=Float64))
    @test vec(packed) ≈ expected atol = 1e-17
    # changes of reference frame have no length
    @test_throws ArgumentError Translation(L; dx=1e-3)
    @test_throws ArgumentError YRotation(L; angle=0.01)
end
