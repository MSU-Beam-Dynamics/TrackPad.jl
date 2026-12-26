```@meta
CurrentModule = TrackPad
```

# [Lattice File I/O](@id io_guide)

TrackPad's file boundary is deliberately small:

```julia
lat, beam = read_pals("model.yaml")
lat, beam = read_madx("model.madx")
write_pals("model.yaml", lat; beam=beam)
```

Every reader reduces one selected path to an ordered [`Lattice`](@ref) and one
[`Beam`](@ref TrackPad.Beam). TrackPad does not retain machine topology, route graphs,
source-occurrence metadata, controls, or consumer-specific data.

A returned lattice has one of two boundaries:

- `periodic=false`: an open line from start to end;
- `periodic=true`: a ring whose end reference point is its start.

Use [`isperiodic`](@ref) to inspect it. Multi-turn tracking and periodic optics
reject an open line.

## PALS

### Reading PALS

```julia
lat, beam = read_pals(
    "machine.yaml";
    lattice="collider",
    branch="electron_ring",
)
```

Selection is needed only when a file contains more than one possible path. The
selected names are not retained in the tracking model.

| Keyword | Default | Meaning |
|---------|---------|---------|
| `lattice` | `nothing` | Select a PALS `Lattice`; otherwise use the last `use` statement or last lattice |
| `branch` | `nothing` | Select one branch; otherwise use the first branch |
| `sequence` | `nothing` | Compatibility alias for a lattice or standalone `BeamLine` |
| `beam_energy` | `nothing` | Override the reference total energy [eV] |
| `mass` | `nothing` | Override rest-mass energy [eV] |
| `charge` | `nothing` | Override signed charge in elementary-charge units |
| `strict` | `true` | Reject unsupported elements and true direction reversal |

The built-in reader handles selected branches, `use`, nested BeamLines,
repetition, inline definitions, inheritance, and `BeginningEle.ReferenceP`.
`E_tot_ref` is the total energy and `pc_ref` the momentum, both mapping onto `Beam` directly.

Expressions, includes, controllers, forks, and full PALS bookkeeping are not
implemented. A complete external parser or consumer adapter must reduce those
models to the documented subset before TrackPad reads them.

### Supported Elements

The current PALS conversion covers:

- drift, marker, monitor, and instrument;
- patch/reference-frame transform;
- quadrupole, sextupole, octupole, and thin multipole;
- sector and rectangular bends;
- RF and crab cavities;
- solenoid and kickers;
- the thin Gaussian beam-beam kick.

Wigglers are not mapped: PALS carries no parameter group for the period
length, peak field and harmonics a `Wiggler` needs, so a PALS wiggler is an
unsupported element (an error with `strict=true`, a drift with a warning
otherwise). Build the `Wiggler` directly and substitute it.

Normalized strengths `Kn1`, `Kn2`, `Kn3` and skew counterparts are accepted.
Integrated forms such as `Kn2L` are divided by nonzero element length. Named
`k2` and `k3` values are not factorial-scaled on import; the skew strengths `Ks2` and
`Ks3` are divided by ``n!`` because they are stored in `polynom_a`. A thin multipole keeps the
integrated strengths (`Kn2L`, or `Kn2` times the length; without a length `Kn2` counts as
integrated), divided by ``n!`` for `polynom_a`/`polynom_b`.

With `strict=false`, an unsupported element is replaced by a drift and a warning
is emitted. This mode is only for inspecting incomplete files, not physics
production.

### Writing

```julia
write_pals("output.yaml", lat; beam=beam)
```

The writer takes periodicity from `lat.periodic` and emits a `BeginningEle`, one
ordered `BeamLine`, one `Lattice`, and `use`. Optional naming keywords are
available for external readability:

```julia
write_pals(
    "output.yaml",
    lat;
    beam=beam,
    lattice_name="machine",
    branch_name="ring",
)
```

Writing supports the documented element subset and rejects unsupported TrackPad
elements. It is not a lossless serializer for every integration, aperture,
alignment, radiation, or advanced-element field.

PALS has one phase for a cavity. `RFCavity` has two, `lag` and `philag`; the writer adds them up
and the reader returns the sum as `lag`, which is the same cavity.

The file describes one beam. Without `beam` that is a 1 GeV electron. `read_pals` gives every
cavity the energy and charge of the beam in the file, so `write_pals` warns if a cavity has
others.

## MAD-X

### Reading MAD-X

```julia
lat, beam = read_madx("model.madx"; sequence="ring")
```

The built-in reader is a compact importer for `LINE` models and
sequences. It supports element definitions, classes derived from other classes, nested and
reversed lines (`-line`, `2*line`, `-2*(a, b)`), basic arithmetic, common mathematical
functions, `BEAM`, and `USE`. It does not support `name->attribute`, macros, or commands that
edit a sequence.

The line of the last `USE` is read, or the one named by `sequence`. A file without `USE` must
have a single line that is not part of another.

`USE, PERIOD=...` marks the result periodic. Otherwise the result is an open
line unless explicitly overridden:

```julia
line, beam = read_madx("transport.madx"; periodic=false)
ring, beam = read_madx("ring.madx"; periodic=true)
```

The `periodic` override states a physical boundary; it does not validate floor
or reference-frame closure.

Mapped element types include drifts, markers, monitors, quadrupoles,
sextupoles, octupoles, `SBEND`, `RBEND`, RF and crab cavities, solenoids,
kickers, and thin multipoles.

`TILT` turns the strengths of a straight magnet or kicker into normal and skew parts. A tilted
bend keeps its strengths and gets rotations at its two ends (`r1`, `r2`), which the GPU path
does not support. The `E1` and `E2` of an `RBEND` are added to half its angle. An attribute
that changes the optics and has no counterpart is an error with `strict=true` and ignored
with a warning otherwise: `K0` different from `ANGLE/L`, `K0S`, `H1`, `H2`, `TILT` of a crab
cavity, `KSI` of a thin solenoid, `SINKICK`, and a `DIPEDGE` with an `H`.

A `SEQUENCE` becomes its elements with drifts (`drift_1`, ...) in the space between them, so
the lattice has the length `L` of the sequence. `AT`, `FROM`, `REFER`, `REFPOS` and nested
sequences follow MAD-X; an `RBEND` occupies its arc length. Elements that overlap by more
than 1 µm, or reach outside the sequence, are an error.

`MULTIPOLE` takes `KNL` and `KSL` up to the octupole. Higher orders, and a dipole
component (with which MAD-X can bend the reference orbit), are an error with
`strict=true`; otherwise they are ignored and applied as a plain kick, with a warning.

### Unit Conversion

| MAD-X parameter | MAD-X unit | TrackPad field | TrackPad unit |
|----------------|------------|----------------|---------------|
| `L` | m | `L` | m |
| `K1`, `K2`, `K3` | m^-2 and higher | named strength | same normalization |
| `ANGLE`, `E1`, `E2` | rad | bend fields | rad |
| `HGAP` | half-gap [m] | `gap` | full gap [m] |
| `VOLT` | MV | `volt` | V |
| `FREQ` | MHz | `freq` | Hz |
| `LAG` | cycles | `lag` | `LAG*c/freq` [m] |
| `ENERGY` | GeV | `Beam.energy` | total energy [eV] |
| `PC` | GeV | `Beam(pc=...)` | momentum ``P_0c`` [eV] |

The RF conversion includes the signed reference charge. For an electron ring
above transition, MAD-X `LAG=0.5` remains the stable no-acceleration setting.

### MAD-X Limits

TrackPad does not implement full MAD-X placement or language semantics. In
particular, it does not reconstruct drifts from arbitrary `AT` positions or
support complete `REFER`, `FROM`, `CALL`, macro, include, deferred-expression,
table, or reversed-line behavior. Use MAD-X/cpymad or another complete parser
to produce one ordered path for production models that require these features.

For cross-code validation, read the MAD-X model with [`read_madx`](@ref), run
the appropriate TrackPad optics API, and compare against externally generated
MAD-X tables in the consumer or analysis package.

## API

```@docs
read_pals
read_madx
write_pals
```
