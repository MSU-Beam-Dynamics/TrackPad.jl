using Test
using TrackPad
using StaticArrays
using YAML

function write_fixture(contents)
    path, io = mktemp()
    write(io, contents)
    close(io)
    return path
end

@testset "Consumer-neutral core API" begin
    removed_names = (
        :eicvibe_capabilities,
        :eicvibe_compile_yaml,
        :eicvibe_twiss,
        :eicvibe_twiss_yaml,
        :eicvibe_track,
        :eicvibe_track_bpm,
        :eicvibe_closed_orbit,
    )
    @test all(name -> !isdefined(TrackPad, name), removed_names)
    @test all(
        name -> !(name in names(TrackPad)),
        (:resolve_pals, :resolve_pals_full, :compile_branch, :CompiledBranch),
    )
    @test !isdefined(TrackPad, :resolve_pals_full)
    @test !isdefined(TrackPad, :compile_branch)
    @test !isdefined(TrackPad, :CompiledBranch)

    beam = Beam(1.0e9)
    ring = Lattice(AbstractElement[
        Drift(1.0; name=:D1),
        Quadrupole(0.3, 0.7; name=:QF),
        Drift(1.0; name=:D2),
        Quadrupole(0.3, -0.7; name=:QD),
    ]; periodic=true)
    initial = @SVector [0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0]
    tracked = linepass(ring, initial, beam)
    @test tracked isa SVector{6,Float64}
    @test all(isfinite, tracked)

    optics = periodic_twiss(ring, beam)
    @test length(optics.s) == length(ring) + 1
    @test all(isfinite, optics.betax)
    @test find_closed_orbit_4d(ring, beam) ≈ zeros(4) atol=1e-12

    path = write_fixture("""
    PALS:
      facility:
        - frame_change:
            kind: Patch
            PatchP:
              x_offset: 0.0309
        - transport:
            kind: BeamLine
            line: [frame_change]
    """)
    patch_line, _ = read_pals(path; beam_energy=beam.energy)
    @test !isperiodic(patch_line)
    @test patch_line[1] isa Patch
    @test patch_line[1].x_offset == 0.0309
    rm(path; force=true)
end

@testset "Canonical PALS branch resolution" begin
    path = write_fixture("""
    PALS:
      facility:
        - beginning:
            kind: BeginningEle
            ReferenceP:
              species_ref: electron
              pc_ref: 3.0e9
        - qbase:
            kind: Quadrupole
            length: 0.5
            MagneticMultipoleP:
              Kn1: 1.2
              Ks1: 0.03
        - sub:
            kind: BeamLine
            line:
              - qbase
              - qneg:
                  inherit: qbase
                  MagneticMultipoleP:
                    Kn1: -1.2
        - ring_line:
            kind: BeamLine
            periodic: true
            line:
              - beginning
              - sub:
                  repeat: 2
              - b1:
                  kind: Bend
                  length: 1.25
                  BendP:
                    angle_ref: 0.125
                    e1: 0.01
                    e2: 0.02
              - rf:
                  kind: RFCavity
                  length: 0.2
                  RFP:
                    voltage: 2.0e6
                    frequency: 5.0e8
                    phase: 0.25
                    harmon: 4
        - collider:
            kind: Lattice
            branches:
              - electron_ring:
                  inherit: ring_line
                  periodic: true
        - use: collider
    """)

    lattice, beam = read_pals(path)
    @test isperiodic(lattice)
    @test lattice.name == :collider
    @test length(lattice) == 6
    @test lattice[1] isa Quadrupole
    @test lattice[1].k1 == 1.2
    @test lattice[1].polynom_a[2] == 0.03
    @test lattice[2].k1 == -1.2
    @test lattice[5] isa SBend
    @test lattice[5].angle == 0.125
    @test lattice[6] isa RFCavity
    @test lattice[6].energy == beam.energy
    @test lattice[6].charge == -1.0
    @test lattice[6].lag ≈ 0.25 * 2.99792458e8 / 5.0e8
    @test beam.mass == M_ELECTRON
    @test beam.charge == -1.0
    @test beam.energy ≈ sqrt((3.0e9)^2 + M_ELECTRON^2)   # pc_ref -> total energy

    rm(path; force=true)
end

@testset "Inline PALS lattice branches" begin
    path = write_fixture("""
    PALS:
      facility:
        - line_machine:
            kind: Lattice
            branches:
              - transport:
                  kind: BeamLine
                  line:
                    - d1:
                        kind: Drift
                        length: 1.5
        - use: line_machine
    """)

    lattice, _ = read_pals(path; branch=:transport)
    @test !isperiodic(lattice)
    @test lattice[1] isa Drift
    @test lattice[1].L == 1.5

    rm(path; force=true)
end

@testset "Strict PALS errors" begin
    path = write_fixture("""
    PALS:
      facility:
        - mystery:
            kind: UnsupportedDevice
            length: 0.4
        - line:
            kind: BeamLine
            line: [mystery]
    """)

    @test_throws ArgumentError read_pals(path)
    lattice, _ = read_pals(path; strict=false)
    @test lattice[1] isa Drift
    @test lattice[1].L == 0.4

    rm(path; force=true)
end

@testset "PALS wiggler is an unsupported element with a clear message" begin
    # PALS carries no wiggler parameter group TrackPad maps; previously this
    # branch called `Wiggler(len)` and died on an unrelated "lw must be
    # positive" error.
    path = write_fixture("""
    PALS:
      facility:
        - wig:
            kind: Wiggler
            length: 2.0
        - line:
            kind: BeamLine
            line: [wig]
    """)
    err = try; read_pals(path); nothing; catch e; e; end
    @test err isa ArgumentError
    @test occursin("wiggler", err.msg) && occursin("Wiggler(", err.msg)
    lattice, _ = @test_logs (:warn, r"wiggler") read_pals(path; strict=false)
    @test lattice[1] isa Drift && lattice[1].L == 2.0
    rm(path; force=true)
end

@testset "Canonical PALS round trip" begin
    beam = Beam(2.0e9; mass=M_PROTON, charge=1.0)
    original = Lattice(
        AbstractElement[
            Drift(1.0; name=:D),
            Drift(2.0; name=:D),
            Quadrupole(
                0.4, 0.7;
                name=:Q, polynom_a=[0.0, 0.02, 0.0, 0.0],
            ),
            SBend(1.2, 0.15, 0.01, 0.02; name=:B),
            RFCavity(
                0.1, 1.5e6, 4.0e8, 0.03;
                name=:RF, h=8.0, energy=beam.energy,
            ),
        ];
        name=:machine,
        periodic=true,
    )

    path = tempname() * ".yaml"
    write_pals(
        path, original;
        beam=beam, lattice_name="machine", branch_name="ring",
    )
    raw = YAML.load_file(path; dicttype=Dict{String,Any})
    facility = raw["PALS"]["facility"]
    definitions = Dict{String,Any}()
    for item in facility
        name, value = first(item)
        definitions[string(name)] = value
    end
    @test definitions["B"]["kind"] == "Bend"
    @test definitions["machine"]["kind"] == "Lattice"
    @test definitions["machine"]["branches"] == ["ring"]
    @test haskey(definitions, "D__2")
    @test definitions["use"] == "machine"

    restored, restored_beam = read_pals(path)
    @test isperiodic(restored)
    @test length(restored) == length(original)
    @test restored[1].L == 1.0
    @test restored[2].L == 2.0
    @test restored[3].k1 == 0.7
    @test restored[3].polynom_a[2] == 0.02
    @test restored[4].angle == 0.15
    @test restored[5].volt == 1.5e6
    @test restored[5].lag ≈ 0.03
    @test restored[5].charge == 1.0
    @test restored_beam.mass == M_PROTON
    @test restored_beam.charge == 1.0
    @test restored_beam.energy ≈ beam.energy

    rm(path; force=true)
end

@testset "MAD-X beam and case conventions" begin
    path = write_fixture("""
    beam, particle=proton, pc=3.0;
    d: drift, l=1.0;
    rf: rfcavity, l=0.1, volt=2.0, freq=500.0, lag=0.25, harmon=4;
    ring: line=(d, rf);
    use, period=ring;
    """)

    lattice, beam = read_madx(path; sequence="RING")
    @test isperiodic(lattice)
    @test lattice.name == :ring
    @test length(lattice) == 2
    @test lattice[1] isa Drift
    @test lattice[2] isa RFCavity
    @test lattice[2].volt == 2.0e6
    @test lattice[2].freq == 5.0e8
    @test lattice[2].lag ≈ 0.25 * 2.99792458e8 / 5.0e8
    @test lattice[2].charge == 1.0
    @test lattice[2].energy == beam.energy
    @test beam.mass == M_PROTON
    @test beam.charge == 1.0
    @test beam.energy ≈ sqrt((3.0e9)^2 + M_PROTON^2)     # PC -> total energy

    rm(path; force=true)
end

@testset "MAD-X RF phase uses reference charge" begin
    path = write_fixture("""
    beam, particle=electron, energy=9.0;
    rf: rfcavity, volt=30.12, freq=591.0, lag=0.5, harmon=2971;
    ring: line=(rf);
    use, period=ring;
    """)

    lattice, beam = read_madx(path)
    cavity = lattice[1]
    @test cavity isa RFCavity
    @test cavity.charge == -1.0
    @test cavity.lag ≈ 0.5 * 2.99792458e8 / cavity.freq

    dz = 1.0e-6
    plus = pass!(
        cavity, SVector(0.0, 0.0, 0.0, 0.0, dz, 0.0), inv(beam.beta),
    )
    minus = pass!(
        cavity, SVector(0.0, 0.0, 0.0, 0.0, -dz, 0.0), inv(beam.beta),
    )
    rf_slope = (plus[6] - minus[6]) / (2dz)
    p0c = TrackPad.p0c(beam)
    expected = -cavity.charge * cavity.volt / p0c *
               (2π * cavity.freq / 2.99792458e8)
    @test rf_slope > 0
    @test rf_slope ≈ expected rtol=1.0e-6

    # For z=-c*Δt, a positive-slip ring has negative R56 and requires a
    # positive RF slope for stability.
    r56 = -2.5
    @test abs(2 + r56 * rf_slope) < 2

    rm(path; force=true)
end

@testset "MAD-X labeled beam and dotted identifiers" begin
    path = write_fixture("""
    beam_def: beam, particle=electron, energy=9.0;
    lpipe = 1.25;
    mar.sep: marker;
    es.pipe01: drift, l:=lpipe;
    b.rect: rbend, l=1.816, angle=-0.0392699;
    ring: line=(mar.sep, es.pipe01, b.rect);
    use, period=ring;
    """)

    lattice, beam = read_madx(path; num_int_steps=24)
    @test isperiodic(lattice)
    @test length(lattice) == 3
    @test lattice[1] isa Marker
    @test lattice[1].name == Symbol("mar.sep")
    @test lattice[2] isa Drift
    @test lattice[2].name == Symbol("es.pipe01")
    @test lattice[2].L == 1.25
    @test lattice[3] isa SBend
    @test lattice[3].L ≈ 1.816 * -0.0392699 / (2sin(-0.0392699 / 2))
    @test lattice[3].num_int_steps == 24
    @test beam.energy ≈ 9.0e9                            # ENERGY is total
    @test_throws ArgumentError read_madx(path; num_int_steps=0)

    rm(path; force=true)
end

@testset "MAD-X skew multipole slots and open boundary" begin
    path = write_fixture("""
    beam, particle=electron, energy=3.0;
    q: quadrupole, l=0.2, k1=0.7, k1s=0.11;
    s: sextupole, l=0.2, k2=1.2, k2s=0.22;
    o: octupole, l=0.2, k3=1.4, k3s=0.33;
    b: sbend, l=0.4, angle=0.02, k1s=0.44;
    transport: line=(q, s, o, b);
    """)

    lattice, _ = read_madx(path)
    @test !isperiodic(lattice)
    @test lattice[1].polynom_a == @SVector [0.0, 0.11, 0.0, 0.0]
    @test lattice[2].polynom_a == @SVector [0.0, 0.0, 0.22 / 2, 0.0]
    @test lattice[3].polynom_a == @SVector [0.0, 0.0, 0.0, 0.33 / 6]
    @test lattice[4].polynom_a == @SVector [0.0, 0.44, 0.0, 0.0]

    rm(path; force=true)
end

# -Δpx + iΔpy = Σ (KNL[n] + i KSL[n]) (x + iy)^n / n!, the MAD-X and PALS definition
multipole_kick(knl, ksl, x, y) =
    sum((knl[n+1] + im * ksl[n+1]) * (x + im * y)^n / factorial(n) for n in 0:length(knl)-1)

@testset "Imported thin multipoles have the strengths of the file" begin
    knl, ksl = [0.0, 0.1, 3.0, 60.0], [0.0, 0.02, -1.0, 5.0]
    x, y = 2e-3, 1e-3
    r0 = SVector(x, 0.0, y, 0.0, 0.0, 0.0)
    kick = multipole_kick(knl, ksl, x, y)
    path = write_fixture("""
    beam, particle=electron, energy=3.0;
    k2l = 3.0;
    m: multipole, knl:={0, 0.1, k2l, 6*10}, ksl={0, 0.02, -1.0, 5.0}, lrad=0.1;
    q: quadrupole, l=0.2, k1=0.7;
    transport: line=(m, q);
    """)
    lattice, _ = read_madx(path)
    @test lattice[1] isa ThinMultipole && iszero(lattice[1].L)
    r = pass!(lattice[1], r0, 1.0)
    @test r[2] ≈ -real(kick) rtol = 1e-12
    @test r[4] ≈ imag(kick) rtol = 1e-12
    @test lattice[2].k1 == 0.7                         # what follows the arrays is read
    rm(path; force=true)

    for arrays in ("knl={0.01}", "ksl={0.01}", "knl={0,0,0,0,5.0}")
        path = write_fixture("beam, particle=electron, energy=3.0;\nm: multipole, $arrays;\nt: line=(m);\n")
        @test_throws ArgumentError read_madx(path)
        lattice, _ = @test_logs (:warn,) read_madx(path; strict=false)
        @test lattice[1] isa ThinMultipole
        rm(path; force=true)
    end

    # PALS: integrated, per unit length, and integrated for want of a length
    build(d) = TrackPad._pals_build_element("m", Dict{String,Any}("kind" => "Multipole", d...))
    group(suffix, scale) = Dict{String,Any}(
        "$p$n$suffix" => k[n+1] * scale for (p, k) in (("Kn", knl), ("Ks", ksl)) for n in 1:3)
    for (len, strengths) in ((0.0, group("L", 1)), (0.0, group("", 1)), (0.4, group("L", 1)), (0.4, group("", 1 / 0.4)))
        elem = build(["length" => len, "MagneticMultipoleP" => strengths])
        @test elem.L == len
        thin = ThinMultipole(0.0, elem.polynom_a, elem.polynom_b; max_order=elem.max_order)
        r = pass!(thin, r0, 1.0)
        @test r[2] ≈ -real(kick) rtol = 1e-12
        @test r[4] ≈ imag(kick) rtol = 1e-12
    end
    @test_throws ArgumentError build(["MagneticMultipoleP" => Dict{String,Any}("Kn4L" => 1.0)])
end

# One 12 m line written with each REFER. It has elements placed FROM another one, a
# nested sequence placed by its REFPOS, a marker on the face of a magnet, an assignment
# between elements, and every normal and skew multipole.
function sequence_fixture(refer; extra="", ring_length="12.0")
    f = Dict("entry" => 0.0, "centre" => 0.5, "exit" => 1.0)[refer]
    rbend_arc = 0.05 / (2sin(0.025))
    return write_fixture("""
    beam, particle=electron, energy=3;
    lq = 0.3;
    mq: quadrupole, l:=lq, k1=1.2;
    md: quadrupole, l:=lq, k1=-1.1;
    ss: sextupole, l=0.2, k2=30, k2s=-80.0;
    oo: octupole, l=0.2, k3=2000, k3s=30000.0;
    mm: multipole, knl:={0,0.02,3.0,400}, ksl:={0,0.01,-2.0,900};
    bb: sbend, l=1.0, angle=0.05;
    rb: rbend, l=1.0, angle=0.05;
    ip: marker;
    insert: sequence, l=1.0, refer=$refer, refpos=im;
    i1: mq, at=$(0.1 + 0.3f);
    im: marker, at=0.6;
    i2: ss, at=$(0.7 + 0.2f);
    endsequence;
    ring: sequence, l=$ring_length, refer=$refer;
    start: ip, at=0.0;
    q1: mq, at=$(1.0 + 0.3f);
    face: ip, at=1.3;
    b1: bb, at=$(2.0 + f);
    insert, at=5.0-0.6;
    six = 6.0;
    mid: ip, at=six;
    d1: md, at=$(1.3 + 0.3f), from=mid;
    s1: ss, at=$(2.4 + 0.2f), from=mid;
    o1: oo, at=$(9.8 + 0.2f);
    m1: mm, at=10.4;
    b2: rb, at=$(10.8 + rbend_arc * f);
    $extra
    endsequence;
    use, sequence=ring;
    """)
end

@testset "MAD-X sequences keep their drifts" begin
    # MAD-X 5.09.03: entry and length of every element, and the orbit at the end from
    # x = 1.5 mm, px = 2e-4, y = 1 mm, py = -3e-4 (PTC, exact=false, 6th order; its bend
    # is the expanded one of `SBend`. TWISS truncates its maps and is 4e-7 off).
    madx = [("start", 0.0, 0.0), ("q1", 1.0, 0.3), ("face", 1.3, 0.0), ("b1", 2.0, 1.0),
            ("i1", 3.9, 0.3), ("im", 4.4, 0.0), ("i2", 4.5, 0.2), ("mid", 6.0, 0.0),
            ("d1", 7.3, 0.3), ("s1", 8.4, 0.2), ("o1", 9.8, 0.2), ("m1", 10.4, 0.0),
            ("b2", 10.8, 1.000104174)]
    orbit = [-0.006372808779169, -0.001002074647771, -0.000393884222369, -0.000390051350452]
    for refer in ("entry", "centre", "exit")
        path = sequence_fixture(refer)
        lattice, beam = read_madx(path; num_int_steps=20)
        placed = Tuple{String,Float64,Float64}[]
        s = 0.0
        for elem in lattice
            L = TrackPad.get_length(elem)
            elem isa Drift || push!(placed, (String(elem.name), s, L))
            s += L
        end
        @test s ≈ 12.0 atol = 1e-12
        @test first.(placed) == first.(madx)
        @test [p[2] for p in placed] ≈ [p[2] for p in madx] atol = 1e-9
        @test [p[3] for p in placed] ≈ [p[3] for p in madx] atol = 1e-9
        r = linepass(lattice, SVector(1.5e-3, 2e-4, 1e-3, -3e-4, 0.0, 0.0), beam)
        @test r[SVector(1, 2, 3, 4)] ≈ orbit atol = 1e-8
        rm(path; force=true)
    end

    # what cannot be placed is an error, not a shorter machine
    for (extra, ring_length) in (("x1: mq, at=2.5;", "12.0"),        # overlaps b1
                                 ("", "11.0"),                       # b2 sticks out
                                 ("x1: mq, at=1.0, from=nowhere;", "12.0"),
                                 ("x1: mq;", "12.0"))
        path = sequence_fixture("centre"; extra=extra, ring_length=ring_length)
        @test_throws ArgumentError read_madx(path)
        rm(path; force=true)
    end

    # abutting elements whose positions are rounded in the file
    path = write_fixture("""
    beam, particle=electron, energy=3;
    q: quadrupole, l=0.333333, k1=1.0;
    t: sequence, l=0.9999991;
    a: q, at=0.1666664; b: q, at=0.4999997; c: q, at=0.8333325;
    endsequence;
    """)
    lattice, _ = read_madx(path)
    @test count(e -> e isa Quadrupole, lattice.elements) == 3
    @test sum(TrackPad.get_length, lattice) ≈ 0.9999991 atol = 2e-6
    rm(path; force=true)
end

@testset "Skew multipoles kick by their strength" begin
    x, y = 2e-3, 1e-3
    r0 = SVector(x, 0.0, y, 0.0, 0.0, 0.0)
    path = write_fixture("""
    beam, particle=electron, energy=3;
    q: quadrupole, l=1e-6, k1=0.7, k1s=0.11;
    s: sextupole, l=1e-6, k2=1.2, k2s=0.22;
    o: octupole, l=1e-6, k3=1.4, k3s=0.33;
    t: line=(q, s, o);
    """)
    lattice, beam = read_madx(path)
    pals = tempname() * ".yaml"
    write_pals(pals, lattice; beam=beam)
    text = YAML.load_file(pals; dicttype=Dict{String,Any})
    strengths = Dict(string(first(keys(d))) => first(values(d)) for d in text["PALS"]["facility"])
    @test strengths["s"]["MagneticMultipoleP"]["Ks2"] ≈ 0.22
    @test strengths["o"]["MagneticMultipoleP"]["Ks3"] ≈ 0.33
    restored, _ = read_pals(pals)
    for lat in (lattice, restored), (n, (k, ks)) in enumerate(((0.7, 0.11), (1.2, 0.22), (1.4, 0.33)))
        r = pass!(lat[n], r0, 1.0)
        kick = 1e-6 * (k + im * ks) * (x + im * y)^n / factorial(n)
        @test r[2] ≈ -real(kick) rtol = 1e-5
        @test r[4] ≈ imag(kick) rtol = 1e-5
    end
    rm(path; force=true); rm(pals; force=true)
end
