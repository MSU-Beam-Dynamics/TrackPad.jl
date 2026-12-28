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

@testset "PALS keeps the whole phase of a cavity" begin
    freq = 2.856e9
    for beam in (Beam(1.0e8), Beam(1.0e9; mass=M_PROTON, charge=1.0)),
        (lag, philag) in ((0.0, π / 2), (0.0, 0.7), (0.01, 0.7), (0.01, -4.0), (0.02, 0.0))

        cavity = RFCavity(1.0, 1.0e7, freq, lag; philag=philag, energy=beam.energy, charge=beam.charge)
        restored = mktempdir() do dir
            path = joinpath(dir, "cavity.yaml")
            write_pals(path, Lattice([cavity]); beam=beam)
            first(read_pals(path))
        end
        for z in (0.0, 0.013), x in (0.0, 1.0e-3)
            r = SVector(x, 0.0, 0.0, 0.0, z, 0.0)
            @test linepass(restored, r, beam) ≈ linepass(Lattice([cavity]), r, beam) atol = 1e-12
        end
    end
    still(philag) = Lattice([RFCavity(0.1, 1.0e6, 0.0; philag=philag, energy=1.0e9, charge=-1.0)])
    mktempdir() do dir
        @test_throws ArgumentError write_pals(joinpath(dir, "a.yaml"), still(0.7); beam=Beam(1.0e9))
        write_pals(joinpath(dir, "b.yaml"), still(0.0); beam=Beam(1.0e9))
        @test isfile(joinpath(dir, "b.yaml"))
    end
end

@testset "write_pals warns about cavities of another beam" begin
    beam = Beam(1.0e8)
    rf(; energy=beam.energy, charge=beam.charge, volt=1.0e6, name=:RF) =
        RFCavity(0.1, volt, 5.0e8; energy=energy, charge=charge, name=name)
    crab(energy) = CrabCavity(0.1; volt=1.0e6, freq=4.0e8, energy=energy, charge=beam.charge)
    mktempdir() do dir
        path = joinpath(dir, "cavities.yaml")
        save(elements...; kw...) = write_pals(path, Lattice(AbstractElement[elements...]); kw...)
        @test_logs save(rf(), crab(beam.energy), Drift(1.0); beam=beam)
        @test_logs save(Drift(1.0))
        @test_logs save(rf(energy=0.0, volt=0.0); beam=beam)          # it does nothing either way
        @test_logs (:warn, r"1 cavity \(RF\).*1\.0e8 eV.*No `beam` was given") save(rf())
        @test_logs (:warn, r"energy 1\.0e9 eV.*1\.0e8 eV") save(rf(energy=1.0e9); beam=beam)
        @test_logs (:warn, r"charge 1\.0;.* -1\.0\.") save(rf(charge=1.0); beam=beam)
        @test_logs (:warn, r"energy 0, which switches it off") save(rf(energy=0.0); beam=beam)
        @test_logs (:warn, r"CRABCAVITY") save(crab(1.0e9); beam=beam)
        # one warning for all of them, and the file is written
        rm(path)
        @test_logs (:warn, r"5 cavities \(RF, RF__2, RF__3, …\)") save(
            (rf(energy=1.0e9) for _ in 1:5)..., rf(name=:fits); beam=beam)
        restored, _ = read_pals(path)
        @test all(cavity -> cavity.energy == beam.energy, restored.elements)
    end
end

# BEAM commands and what MAD-X 5.09.03 makes of them: mass [GeV], charge, total energy [GeV]
const MADX_BEAMS = (
    ("s1", "beam", 0.00051099895, 1, 1),
    ("s1", "beam, particle=proton, energy=7000", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=electron, pc=3", 0.00051099895, -1, 3.00000004352),
    ("s1", "beam, particle=proton, energy=5, pc=3", 0.93827208816, 1, 5),
    ("s1", "beam, particle=proton, energy=5, gamma=3", 0.93827208816, 1, 5),
    ("s1", "beam, particle=proton, pc=5, gamma=3", 0.93827208816, 1, 5.08727377988),
    ("s1", "beam, particle=proton, gamma=3", 0.93827208816, 1, 2.81481626448),
    ("s1", "beam, particle=proton, beta=0.5", 0.93827208816, 1, 1.08342328534),
    ("s1", "beam, particle=proton, brho=10", 0.93827208816, 1, 3.14132238059),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, brho=10", 193.7, 82, 312.97282345),
    ("s1", "beam, particle=proton, gamma=3, beta=0.5", 0.93827208816, 1, 2.81481626448),
    ("s1", "beam, particle=proton, beta=0.5, brho=10", 0.93827208816, 1, 1.08342328534),
    ("s1", "beam, particle=antiproton, energy=5", 0.93827208816, -1, 5),
    ("s1", "beam, particle=posmuon, energy=5", 0.1056583755, 1, 5),
    ("s1", "beam, particle=negmuon, energy=5", 0.1056583755, -1, 5),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, energy=200000", 193.7, 82, 200000),
    ("s1", "beam, particle=ion, energy=200", 0.93956542052, 1, 200),
    ("s1", "beam, particle=ion, charge=79, energy=200", 0.93956542052, 79, 200),
    ("s1", "beam, particle=lead, mass=193.7, charge=82, energy=20000", 193.7, 82, 20000),
    ("s1", "beam, particle=lead, energy=20000", 0.00051099895, 1, 20000),
    ("s1", "beam, mass=2.8, charge=2, energy=300", 2.8, 2, 300),
    ("s1", "beam, mass=2.8, energy=300", 2.8, 1, 300),
    ("s1", "beam, charge=-1, energy=300", 0.00051099895, 1, 300),
    ("s1", "beam, particle=proton, mass=2.8, charge=2, energy=300", 0.93827208816, 1, 300),
    ("s1", "beam, particle=electron, charge=1, energy=3", 0.00051099895, -1, 3),
    ("s1", "beam, particle=proton", 0.93827208816, 1, 1),
    ("s1", "beam, energy=7000; beam, particle=proton", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=proton, energy=7000; beam, pc=450", 0.93827208816, 1, 450.000978171),
    ("s1", "beam, particle=proton, energy=7000; beam, gamma=2", 0.93827208816, 1, 1.87654417632),
    ("s1", "beam, particle=proton, pc=3; beam, particle=electron", 0.00051099895, -1, 3.14330312),
    ("s1", "beam, particle=proton, energy=7000; beam->energy=450; beam", 0.93827208816, 1, 450),
    ("s1", "beam, particle=proton, energy=7000; beam->pc=450; beam", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=proton, energy=7000; beam->mass=2; beam->charge=2; beam", 2, 2, 7000),
    ("s1", "beam, particle=proton, energy=pmass*10", 0.93827208816, 1, 9.3827208816),
    ("s1", "e0=nmass*208; beam, particle=ion, mass=e0, charge=82, energy=208*2", 195.429607468, 82, 416),
    ("s1", "eb:=450; beam, particle=proton, energy:=eb; eb=7000", 0.93827208816, 1, 450),
    ("s1", "beam, particle='proton', energy=7000", 0.93827208816, 1, 7000),
    ("s1", "beam, sequence=s1, particle=proton, energy=7000", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=electron, energy=3; beam, sequence=s2, particle=proton, energy=7000", 0.00051099895, -1, 3),
    ("s1", "beam, particle=electron, energy=3; beam, sequence=s1, particle=proton, energy=7000", 0.93827208816, 1, 7000),
    ("s1", "beam, sequence=s1, particle=proton, energy=7000; beam, particle=electron, energy=3", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=proton, energy=7000; beam, sequence=s1, energy=450", 0.00051099895, 1, 450),
    ("s2", "beam, sequence=s1, particle=proton, energy=7000; beam, sequence=s2, particle=ion, mass=193.7, charge=82, energy=570000", 193.7, 82, 570000),
    ("s1", "beam, sequence=s1, particle=proton, energy=7000; beam%s1->energy=450; beam, sequence=s1", 0.93827208816, 1, 450),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, energy=20000; beam, energy=570000", 193.7, 82, 570000),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, energy=20000; beam, particle=proton", 0.93827208816, 1, 20000),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, energy=20000; beam, mass=100", 100, 1, 20000),
    ("s1", "beam, particle=proton, energy=20; beam, mass=2.8, charge=2", 2.8, 2, 20),
    ("s1", "beam, particle=proton, energy=20; beam, charge=-1", 0.93827208816, 1, 20),
    ("s1", "beam, particle=ion, mass=193.7, charge=82, energy=20000; beam, charge=79", 193.7, 79, 20000),
    ("s1", "beam, particle=lead, mass=193.7, charge=82, energy=20000; beam, charge=79", 193.7, 82, 20000),
    ("s1", "beam, particle=electron, brho=10", 0.00051099895, -1, 2.99792462355),
    ("s1", "beam, particle=ion, mass=2, charge=-2, brho=10", 2, -2, 6.32061762),
    ("s1", "b1: beam, particle=proton, energy=7000; b2: beam, energy=450", 0.93827208816, 1, 450),
    ("s1", "beam, particle=proton, energy=7000, radiate, -bunched, npart=1e11, kbunch=2, ex=1e-9", 0.93827208816, 1, 7000),
    ("s1", "beam, particle=proton, energy=7000; beam, sequence=s1, particle=electron, energy=3; resbeam, sequence=s1", 0.00051099895, 1, 1),
    ("s1", "beam, particle=proton, energy=7000; use, sequence=s1; beam, particle=electron, energy=3", 0.00051099895, -1, 3),
)

@testset "MAD-X BEAM commands" begin
    sequences = "q: quadrupole, l=0.3, k1=0.1; s1: sequence, l=1, refer=entry; q, at=0; endsequence;" *
                "s2: sequence, l=2, refer=entry; q, at=0; endsequence;\n"
    read_beam(text; sequence="s1", kw...) = mktempdir() do dir
        path = joinpath(dir, "beam.madx")
        write(path, sequences * text)
        read_madx(path; sequence=sequence, kw...)[2]
    end
    quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
    for (sequence, text, mass, charge, energy) in MADX_BEAMS
        beam = quietly(() -> read_beam(text * ";"; sequence=sequence, strict=false))
        @test beam.mass / 1e9 ≈ mass rtol = 1e-8                # MAD-X rounds the electron mass
        @test beam.charge == charge
        @test beam.energy / 1e9 ≈ energy rtol = 1e-8
    end

    # The keywords replace what the file says, and the rest stays
    lead = "beam, particle=ion, mass=193.7, charge=82, "
    @test read_beam(lead * "energy=20000;"; beam_energy=5.7e14).energy == 5.7e14
    @test read_beam(lead * "energy=20000;"; beam_energy=5.7e14).charge == 82
    @test read_beam(lead * "brho=10;"; charge=79).charge == 79
    @test p0c(read_beam(lead * "brho=10;"; charge=79)) ≈ 10 * 299792458.0 * 79
    @test read_beam(lead * "gamma=100;"; mass=1.0e11).energy ≈ 1.0e13

    # What MAD-X would not do either, or what TrackPad cannot do
    for text in ("beam, particle=lead, energy=20000;", "beam, particle=lead, mass=193.7, energy=20000;",
                 "beam, particle=proton, energy=7000, bv=-1;",
                 "beam, sequence=s1, particle=proton, energy=7000; beam%s1->bv = -1;",
                 "beam, particle=proton, energy=7000; beam->energy=450;",
                 "beam, particle=proton, energy=7000; beam->pc=450;",
                 "beam, particle=proton, energy=0.5;", "beam, particle=proton, beta=1;")
        @test_throws ArgumentError read_beam(text)
    end
    @test read_beam("beam, particle=proton, energy=7000; beam->ex=1e-9; beam->npart=1e11;").energy == 7.0e12
    # What it does and is easily overlooked
    warns(message, text; kw...) = @test_logs (:warn, message) match_mode = :any read_beam(text; kw...)
    @test_logs read_beam("beam, particle=proton, energy=7000;")
    warns(r"MASS and CHARGE are ignored", "beam, particle=proton, mass=2.8, charge=2, energy=300;")
    warns(r"PC ignored", "beam, particle=proton, energy=5, pc=3;")
    warns(r"without MASS", "beam, particle=ion, charge=79, energy=200;")
    warns(r"CHARGE without MASS", "beam, particle=proton, energy=20; beam, charge=-1;")
    @test warns(r"no BEAM for 's1'", "beam, sequence=s2, particle=proton, energy=7000;").energy == 1.0e9
    @test_logs read_beam("a = 1;"; beam_energy=3.0e9)
end

@testset "MAD-X cavities do not depend on the charge" begin
    # TWISS, TRACK and PTC: ΔE = VOLT sin(2π LAG - ωt); CRABCAVITY: Δpx = VOLT sin(2π LAG - ωt)/P0c
    k = 2pi * 400e6 / 299792458.0
    for particle in ("particle=proton", "particle=electron", "particle=positron", "particle=antiproton",
                     "particle=ion, mass=193.7, charge=82"),
        kind in ("rfcavity", "crabcavity"), lag in (0.0, 0.1, 0.4, 0.75)

        path = write_fixture("beam, $particle, energy=400;\nc: $kind, l=0, volt=2, freq=400, lag=$lag;\nr: line=(c);\n")
        lattice, beam = read_madx(path)
        rm(path; force=true)
        kick(z) = linepass(lattice, SVector(0.0, 0.0, 0.0, 0.0, z, 0.0), beam)[kind == "rfcavity" ? 6 : 2] *
                  p0c(beam) / 2e6
        for z in (0.0, 0.01, -0.03)
            @test kick(z) ≈ sinpi(2lag - k * z / pi) atol = 1e-12
        end
    end
end

@testset "MAD-X rings with a cavity" begin
    # R55, R56, R65, R66 of one turn from TWISS, RMATRIX in MAD-X 5.09.03
    ring = """
    qf: quadrupole, l=0.4, k1=0.6; qd: quadrupole, l=0.4, k1=-0.6;
    b: sbend, l=1.5, angle=2*pi/16; d: drift, l=0.5;
    cell: line=(qf, d, b, d, qd, d, b, d); ring: line=(8*cell, c);
    use, period=ring;
    """
    for (beam, cavity, reference) in (
            ("particle=electron, energy=3", "volt=2, freq=500, lag=0.5",
             [1.0000000000304037, -18.815353668695156, 0.006986150174517996, 0.8685531136574203]),
            ("particle=proton, energy=1.5", "volt=0.05, harmon=4, lag=0",
             [0.9999982704130242, -0.8921940447484352, -1.7939144345980256e-05, 1.000017734815403]),
            ("particle=proton, gamma=20", "volt=1, harmon=8, lag=0.5",
             [1.0000000215631673, -18.745468551737993, 5.735802409243522e-05, 0.998924775423204]),
            ("particle=ion, mass=193.7, charge=82, brho=30", "volt=8, harmon=4, lag=0",
             [0.999999941573421, -16.891762432400387, -5.646399178819471e-06, 1.0000954360656822]),
            ("particle=antiproton, pc=20", "volt=1, harmon=8, lag=0.5",
             [1.0000000177473882, -18.75398387627601, 5.375830759138859e-05, 0.9989917998367199]))
        path = write_fixture("beam, $beam;\nc: rfcavity, l=0.3, $cavity;\n$ring")
        lattice, reference_beam = read_madx(path; num_int_steps=20)
        rm(path; force=true)
        M = transfer_map(lattice, reference_beam; h=1e-6)
        @test [M[5, 5], M[5, 6], M[6, 5], M[6, 6]] ≈ reference rtol = 1e-7
        @test M[6, 5] ≈ reference[3] rtol = 1e-7
    end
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

@testset "MAD-X attributes that turn or reshape a magnet" begin
    # MAD-X 5.09.03. Rows 1-4 and columns 1, 2, 3, 4, 6 of the matrix from TWISS, and the
    # orbit from x = 1 mm, px = 2e-4, y = 0.5 mm, py = -1e-4 from PTC
    # (exact=false). The orbit is what shows K2, K3 and the kicks; in the bends, PTC, TWISS
    # and `SBend` differ by a few 1e-8 in the terms of second order.
    drift = [1 0.2 0 0 0; 0 1 0 0 0; 0 0 1 0.2 0; 0 0 0 1 0]
    cases = (
        ("quadrupole, l=0.3, k1=1.2, k1s=0.2, tilt=0.3",
         [0.950847945 0.295064909 -0.023063441 -0.0023063 0; -0.324372342 0.950847945 -0.153766513 -0.023063441 0;
          -0.023063441 -0.0023063 1.050151062 0.304995032 0; -0.153766513 -0.023063441 0.337692532 1.050151062 0],
         [9.985598360084e-04, -2.087796653035e-04, 4.710513269743e-04, -9.454804187635e-05], 2e-9),
        ("sextupole, l=0.2, k2=80, k2s=30, tilt=0.3", drift,
         [1.038986478867e-03, 1.897455883112e-04, 4.803873538667e-04, -9.620105314460e-05], 2e-9),
        ("octupole, l=0.2, k3=30000, k3s=9000, tilt=0.3", drift,
         [1.039865460869e-03, 1.986281364219e-04, 4.800650652577e-04, -9.936301294272e-05], 2e-9),
        ("multipole, knl:={0,0.1,8,3000}, ksl:={0,0.03,-5,900}, tilt=0.3",
         [1 0 0 0 0; -0.099472836 1 -0.031704179 0 0; 0 0 1 0 0; -0.031704179 0 0.099472836 1 0],
         [1.0e-03, 7.894536358285e-05, 5.0e-04, -8.461670031845e-05], 1e-12),
        ("kicker, l=0.2, hkick=1e-3, vkick=5e-4, tilt=0.3", nothing,
         [1.120757638579e-03, 1.007576385795e-03, 5.573188451224e-04, 6.731884512241e-04], 1e-12),
        ("hkicker, l=0.2, kick=1e-3, tilt=0.3", nothing,
         [1.135533648913e-03, 1.155336489126e-03, 5.095520206661e-04, 1.955202066613e-04], 1e-12),
        ("vkicker, l=0.2, kick=1e-3, tilt=0.3", nothing,
         [1.010447979334e-03, -9.552020666134e-05, 5.755336489126e-04, 8.553364891256e-04], 1e-12),
        ("sbend, l=1, angle=0.1, k1=0.3, k2=5, e1=0.02, e2=0.03, tilt=0.3",
         [0.877133181 0.958003598 -0.084929112 -0.028691488 0.04654553;
          -0.237627776 0.877908146 -0.169234896 -0.084364144 0.090813368;
          -0.084929112 -0.028691488 1.125414258 1.041880062 0.01439822;
          -0.169234896 -0.084364144 0.257112148 1.124537601 0.028091867],
         [1.027563482105e-03, -1.412749506319e-04, 3.677721379891e-04, -1.702445329935e-04], 5e-8),
        ("rbend, l=1, angle=0.1, k1=0.3, k2=5, e1=0.02, e2=0.03, fint=0.5, hgap=0.02",
         [0.855498808 0.949483441 0 0 0.048740893; -0.281527031 0.856453263 0 0 0.095299387;
          0 0 1.146764117 1.051236292 0; 0 0 0.298559914 1.145708169 0],
         [1.044348416778e-03, -1.123345951051e-04, 4.695354629616e-04, 3.730727834369e-05], 5e-8),
        ("rbend, l=1, angle=-0.1, k1=0.3, e1=0.02",
         [0.851692439 0.949483441 0 0 -0.048740893; -0.287525482 0.853593719 0 0 -0.095152595;
          0 0 1.150765773 1.051236292 0; 0 0 0.306153305 1.14866074 0],
         [1.041589126964e-03, -1.168067384342e-04, 4.702592574544e-04, 3.821057831153e-05], 5e-8),
        ("solenoid, l=0.4, ks=0.5",
         [0.990033289 0.397338662 0.099334665 0.039866844 0; -0.024833666 0.990033289 -0.002491678 0.099334665 0;
          -0.099334665 -0.039866844 0.990033289 0.397338662 0; 0.002491678 -0.099334665 -0.024833666 0.990033289 0],
         [1.115181669506e-03, 1.619936860101e-04, 3.479747440403e-04, -1.287954173764e-04], 1e-12),
    )
    read_one(definition; kwargs...) = mktemp() do path, io
        write(io, "beam, particle=electron, energy=3;\ne: $definition;\nt: line=(e);\n"); close(io)
        read_madx(path; kwargs...)
    end
    for (definition, matrix, orbit, atol) in cases
        lattice, beam = read_one(definition; num_int_steps=40)
        if matrix !== nothing
            @test transfer_map(lattice, beam)[1:4, [1, 2, 3, 4, 6]] ≈ matrix atol = 1e-8
        end
        r = linepass(lattice, SVector(1e-3, 2e-4, 5e-4, -1e-4, 0.0, 0.0), beam)
        @test r[SVector(1, 2, 3, 4)] ≈ orbit atol = atol
    end

    # what has no counterpart is an error, or a warning with strict=false
    for definition in ("sbend, l=1, angle=0.1, k0=0.11", "sbend, l=1, angle=0.1, h1=0.5",
                       "dipedge, h=0.1, e1=0.05", "crabcavity, l=0.1, volt=1, freq=400, tilt=1.57",
                       "multipole, knl={0,0.1}, angle=0.01", "solenoid, l=0, ks=0.1, ksi=0.02")
        @test_throws ArgumentError read_one(definition)
        @test_logs (:warn,) match_mode=:any read_one(definition; strict=false)
    end
    lattice, _ = read_one("sbend, l=1, angle=0.1, k0=0.1")          # K0 = ANGLE/L says nothing new
    @test lattice[1] isa SBend
    lattice, _ = read_one("drift, l=-0.2")
    @test lattice[1].L == -0.2
end

@testset "MAD-X lines: reversal, repetition and the choice of line" begin
    names(text; kwargs...) = mktemp() do path, io
        write(io, "beam, particle=electron, energy=3;\na: marker; b: marker; c: marker;\n" * text); close(io)
        lattice, _ = read_madx(path; kwargs...)
        join((String(e.name) for e in lattice.elements), " ")
    end
    # the order MAD-X 5.09.03 gives
    for (text, order) in (("s: line=(a,b,c); t: line=(-s);", "c b a"),
                          ("s: line=(a,b); u: line=(s,c); t: line=(-u);", "c b a"),
                          ("s: line=(a,b); u: line=(-s,c); t: line=(-u);", "c a b"),
                          ("s: line=(a,b); t: line=(2*s,c);", "a b a b c"),
                          ("s: line=(a,b); t: line=(-2*s,c);", "b a b a c"),
                          ("t: line=(2*(a,b),c);", "a b a b c"),
                          ("t: line=(-(a,b),c);", "b a c"),
                          ("t: line=(a,-b,c);", "a b c"))
        @test names(text) == order
    end
    two = "s: line=(a,b); t: line=(c);"
    @test_throws ArgumentError names(two)                           # which one?
    @test names(two; sequence="s") == "a b"
    @test names(two * " use, sequence=s; use, sequence=t;") == "c"  # the last USE counts

    mktemp() do path, io                                            # classes of classes, q->l
        write(io, """
        beam, particle=electron, energy=3;
        mq: quadrupole, l=0.3; mqf: mq, k1=1.1; q1: mqf;
        t: line=(q1);
        """); close(io)
        lattice, _ = read_madx(path)
        @test lattice[1] isa Quadrupole && lattice[1].L == 0.3 && lattice[1].k1 == 1.1
        write(path, "beam, particle=electron, energy=3;\nq: quadrupole, l=0.3;\nd: drift, l=q->l;\nt: line=(q,d);\n")
        @test_throws ArgumentError read_madx(path)
    end
end

@testset "PALS bends keep both fringe integrals" begin
    beam = Beam(3e9)
    for fint1 in (0.0, 0.5), fint2 in (0.0, 0.3, 0.5)
        bend = SBend(1.0, 0.15, 0.1, 0.1; fint1=fint1, fint2=fint2, gap=0.04)
        path = tempname() * ".yaml"
        write_pals(path, Lattice([bend]); beam=beam)
        restored = only(read_pals(path)[1].elements)
        rm(path; force=true)
        @test (restored.fint1, restored.fint2, restored.gap) == (fint1, fint2, 0.04)
        r = SVector(1e-3, 0.0, 2e-3, 0.0, 0.0, 0.0)
        @test pass!(restored, r) ≈ pass!(bend, r) atol = 1e-15
    end
end

@testset "PALS bends keep their sextupole and octupole" begin
    beam = Beam(3e9)
    bend = SBend(1.0, 0.1, 0.02, 0.03; polynom_b=[0.0, 0.3, 2.5, 10.0], polynom_a=[0.0, 0.1, -1.5, 5.0], max_order=3)
    path = tempname() * ".yaml"
    write_pals(path, Lattice([bend]); beam=beam)
    restored, _ = read_pals(path)
    @test restored[1].polynom_b ≈ bend.polynom_b
    @test restored[1].polynom_a ≈ bend.polynom_a
    @test restored[1].max_order == 3
    rm(path; force=true)
    build(d; kwargs...) = TrackPad._pals_build_element("b", Dict{String,Any}(d...); kwargs...)
    body(extra...) = Dict{String,Any}("angle_ref" => 0.1, extra...)
    @test_throws ArgumentError build(["kind" => "Bend", "length" => 1.0, "BendP" => body("tilt_ref" => 0.2)])
    @test_throws ArgumentError build(["kind" => "RBend", "length" => 1.0, "BendP" => body("e1" => 0.02)])
    @test build(["kind" => "RBend", "length" => 1.0, "BendP" => body()]).e1 == 0.05
end
