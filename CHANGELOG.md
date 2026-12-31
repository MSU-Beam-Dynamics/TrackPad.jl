# Changelog

All notable changes to TrackPad.jl are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- **Spin.** `track_spin`, `track_spin!` and `spin_map` transport the spin through lines and rings
  by the Thomas-BMT equation, along the orbit of `track`; `closed_orbit_spin` gives the
  periodic direction `n0(s)` and the spin tune of a ring, and `invariant_spin_field` the field
  `n(z)` at any phase-space point with the amplitude-dependent spin tune. Beam-beam lenses
  turn the spin too. Checked against direct integration of that equation; see the new page on
  spin. `Beam` has a new last field and keyword `anomaly`, `(g-2)/2`, set from the mass for
  common particles. Enzyme differentiates all of them with respect to the lattice, the beam and the
  coordinates, in forward and reverse mode.
- **Radiative polarization.** `radiative_polarization` gives the equilibrium polarization of an
  electron ring and its build-up time (Derbenev and Kondratenko), and
  `track_spin!(...; sokolov_ternov=:average)` or `:random` adds the spin flips to tracking.
- **Spin on the GPU.** `track_spin!(coords, spins, gl)` and `invariant_spin_field(gl, coords,
  on_orbit)` for a `GPULattice`, which has two new last fields, `betagamma` and `anomaly`.
- Guide: derivatives of the optics with respect to lattice parameters with Enzyme.
- The docstring of every tracking and analysis function says whether Enzyme can differentiate it,
  with a short example, and the guide has a table. A test runs the examples as printed.
- `benchmark/run.sh`: tracking benchmark on the CPU, Metal and CUDA GPUs, with a LaTeX table.
- **RF edge focusing in `RFCavity` and `AccelCavity`** (`RFCavity` also in `GPULattice`),
  with `fringe_entrance=1` and `fringe_exit=1`. The kicks at the two ends of the
  accelerating field almost cancel; what is left focuses with the square of the voltage,
  `f = 4L (P0c/qV)²` on crest for `β0 = 1`. Off by default, and an error for `L = 0`. The orbit
  in a linac from 100 MeV with 10 MV per metre now agrees with the integrated Lorentz force to
  2e-4 of its amplitude instead of 1e-1.
  The edges turn the spin too.
- **Transverse RF focusing in `RFCavity` and `AccelCavity`** (`RFCavity` also in
  `GPULattice`), of first order in the voltage: `π q V cosφ/[mc²(βγ)³λ]`, with the speed of
  each particle. The kick now derives from one Hamiltonian with the `I0(kr/βγ)` dependence of
  the field across the aperture, and stays symplectic. 100 kV at 500 MHz have a focal length of
  2.4 m at 350 keV; for GeV electrons nothing changes. Hadron rings with strong RF at
  low energy see a small tune shift.

### Changed

- Enzyme 0.13.243 or newer is required for derivatives. Julia 1.12 or newer, as before.
- The README and the manual install PolySeries and TrackPad in one step. The first command they
  gave before, for TrackPad alone, failed on Julia 1.12.

### Fixed

- **`detuning=true` was wrong with the default `method=:tpsa` when the closed orbit is not zero**,
  with orbit errors or off momentum: the Taylor map was iterated about the wrong point. A kick of
  10 µrad could change ∂Q/∂J from 0.01 to -1700. `method=:fd` was right.
- **Enzyme in reverse mode failed on every Taylor map** (`Illegal calling convention fixup`, and
  `EnzymeNoTypeError` on Julia 1.13), so the gradient of `twiss` and `getchrom` needed
  `method=:fd`. It works with the default method now. The Enzyme extension has reverse rules for
  the operations of series, and the rotation of a misaligned element is a loop for series.
  Tracking is bit-for-bit unchanged.
- **Enzyme in reverse mode could crash Julia** after reading `alphac`, `slip`, `chromx` or `chromy`
  of a `TwissResult`, for example in `transition_gamma`: an optional number stored in the result made
  Enzyme corrupt the memory. They are stored in a vector now and read as before, but inside a
  derivative reading one of an open line is an error, not `nothing`.
- **The gradient of `track!` with `threaded=true` could be zero, without an error, in Enzyme's
  reverse mode if the lattice has `timed` elements**, for example a quadrupole with
  `k1 = p[1] + 0.1 * sin(Time())`; other lattices gave an error. It is right now. If you used such a
  gradient, compute it again. Forward mode was right.
- **Enzyme in reverse mode failed on `timed` elements, `materialize_lattice`, and the optics of a
  ring whose magnets have `rad=1` or `rad=2`** (`EnzymeNoTypeError`). All of these work, and
  `refine_lattice` on Julia 1.13. In forward mode `refine_lattice` works on Julia 1.12 too.
  Tracking is bit-for-bit unchanged.
- **Enzyme could not differentiate `track!` with `threaded=true` and `cpu_batch_linepass!` on
  Julia 1.13** (`IllegalTypeAnalysisException`). The turn counter of the threaded loop had no
  concrete type. Tracking is bit-for-bit unchanged.
- **Enzyme could not differentiate the periodic `twiss` and `getchrom`.** Both work now, with
  `second_order` and `detuning`. The derivative includes the change of the closed orbit, and the
  tune of the amplitude detuning ends with two Newton steps, because the derivative of a search is
  zero. The optional results of `TwissResult` read as before, but are stored as vectors.
- **Enzyme could not differentiate a Taylor map that contains a quadrupole, sextupole, octupole or
  bend** (`IllegalTypeAnalysisException`, Enzyme 0.13.201): the fringe kick changed the type of its
  variables. The derivatives of map coefficients with respect to the parameters of the lattice work
  again, as in example 04, and compile several times faster. Tracking is unchanged.
- **TPSA maps of a round beam-beam kick were wrong beyond a separation of 5σ**: the power series
  of the field about zero loses all its digits there, and the focusing was off by 2000 times at
  6σ and by 10¹³ at 8σ. `twiss` and the other optics with `method=:tpsa`, the default, were
  wrong for long-range encounters; tracking was not. The field is now expanded about the position
  of the reference particle, exact at any separation and order.
- **Packed `GPULattice` tracking did not lose particles.** `track!`, `batch_linepass!` and
  `param_sweep_linepass!` never applied the coordinate limits, although the manual said so, and
  returned finite coordinates for particles that `track!` on a `Lattice` returns as `NaN`. The
  limits now apply after every element. Repeat dynamic aperture and survival studies
  made with a `GPULattice`. A stopped particle is lost as well, where the kernel kept it or,
  on the CPU backend, ended with a `DomainError`. `batch_jacobian!` and `batch_hessian!` return
  `NaN` for a lost particle.
- **Wrong array shapes were not noticed**: `linepass!` with a matrix that is not `N x 6` or too few
  `lost_flags`, and `track!` with a `GPULattice`, read and wrote outside the arrays, which could
  crash Julia. They are an `ArgumentError` now.
- **Wigglers with a high harmonic were tracked with too few steps.** With a 5th harmonic, the 10
  steps per period all fell on nodes of its field: no radiation, and half the focusing. `Nsteps`
  now follows the highest harmonic: by default 11 for each of its periods, and a value that
  gives fewer than 7 is raised. The odd number also makes the quantum excitation more accurate. For the
  fundamental alone the default is 11 instead of 10, and `Nsteps` from 7 on is kept.
- **`fastfindm66_refpts` and `findm66_refpts` took every segment about the initial reference**, so
  the product of the maps was not that of the line when the trajectory leaves the axis: a
  corrector or an off-momentum reference followed by a sextupole. The reference now moves along.
- **`twissPropagate`, and `twissline` with an entrance, returned the dispersion of the entrance
  unchanged.** They now propagate it. `twissPropagate(tin, M; beta)` takes the `β` of the beam if the
  dispersion is with respect to `δP`, as `twiss` reports it. `periodicEdwardsTengTwiss` returned
  zero dispersion and now returns that of the ring.
- `gettune` converted `reference[6]` from `δP` to `δE` although it is `δE` already: wrong
  off-momentum tunes for slow beams. For electrons in the GeV range nothing changes.
- A particle without momentum ended the tracking with a `DomainError` in a `Solenoid` or an
  `LBend`. It is lost now.
- **`CrabCavity` with a length was not symplectic**: it took the RF phase from `z` at its
  entrance and kicked in the middle. The phase is now that of the middle, as in `RFCavity`
  and `AccelCavity`. For 5 MV at 400 MHz and 0.4 m the error of the symplectic condition was
  4e-6 for 3 GeV electrons and 0.25 for 62 MeV protons. `L = 0` is unchanged.
- **`write_pals` dropped `philag` of an `RFCavity`**: a cavity with its phase in `philag` came back
  with phase zero, or with that of `lag` alone. The file now has the sum. Files written before from
  such a cavity have to be written again. `philag` without a frequency is an error.
- **`read_madx` took the wrong beam for many `BEAM` commands.** `MASS`, `CHARGE`, `GAMMA`, `BETA`,
  `BRHO` and `SEQUENCE` were not read: ions and muons became electrons, and a beam given by `GAMMA`
  had 1 GeV. `PC` counted before `ENERGY`, a missing `PARTICLE` was an electron instead of a
  positron, and `PMASS` and the other constants of MAD-X were 0. The beam now follows the rules of
  MAD-X, checked against 5.09.03. `BV=-1` is an error. A file without `BEAM` gives a warning.
- **Cavities from MAD-X had the wrong phase**: the kick had the opposite slope for positive charges,
  so that a stable `LAG` became unstable, and the opposite energy gain for negative ones unless
  `LAG` was 0 or 0.5. MAD-X does not multiply `VOLT` by the charge, and the imported cavity now has
  the kick of MAD-X. `HARMON` without `FREQ` was a cavity without a kick. Crab cavities were wrong
  for negative charges.
- **The beam-beam kick on ions was too strong by the square of their charge**, 6241 times for
  gold: `beambeam_amplitude`, `StrongGaussianBeam(...; weak_beam)` and PALS `BeamBeam` multiplied
  the classical radius, which contains `q_w²`, by `q_w q_s`. Tracked particles of charge ±1 were
  right, also against ions. If you compute `amplitude` or `kick_scale` yourself from the formula
  in the manual, divide by `q_w²`.
- **Skew multipoles of a bend were ignored** unless `max_order` was given: `SBend`, `RBend`,
  `ExactSBend` and `SBendSC` raised the order of the kick for `polynom_b` only, on the CPU and the
  GPU. `polynom_a` now counts too, and so do multipoles that a `timed` bend gets after it was built.
  Lattices read from MAD-X and PALS files were not affected.
- **`write_pals` lost `fint2 = 0` of a bend with `fint1 ≠ 0`**: it left the zero out, and a missing
  exit value is read as that of the entrance.
- **`LongitudinalRFMap` slipped too much for `β0 < 1`**, by `1/β0`: 14 % for 1 GeV protons and
  4.9 times for 20 MeV protons. It took the circumference as `h c/f` where the RF of a
  synchronous particle has `C = h β0 c/f`. The slip is now `−h c η δE/(β0 f)`, as it was before
  0.2.0. Ultrarelativistic rings are not affected. Check any `f` that was set to `h c/C`: the
  synchronous one is `h β0 c/C`.
- `write_pals` warns if the energy or charge of a cavity is not that of the beam in the file.
  They are read back as those of the beam, which is a 1 GeV electron if `beam` was left out.
- **`read_madx` ignored attributes without a warning.** Now read: `K1`, `K2`, `E1`, `E2` of an
  `RBEND`, `K2` of an `SBEND`, and `TILT` of magnets and kickers. `-line` reverses a line,
  parenthesized groups and `-n*name` are understood, classes may be derived from classes, and a
  negative drift is kept. An error with `strict=true`, a warning otherwise: `K0` different from
  `ANGLE/L`, `K0S`, `H1`, `H2`, `TILT` of a crab cavity, `ANGLE` of a multipole, `KSI` of a
  thin solenoid, `SINKICK`, and a `DIPEDGE` with an `H`, which used to become a marker.
  `name->attribute` is an error; it used to count as 0.
- `read_madx` picked an arbitrary line of a file without `USE`. It takes the one line that is
  not part of another, and asks for `sequence=` if there are several. Of several `USE`
  statements the last counts, as in MAD-X.
- `read_pals` and `write_pals` keep the sextupole and octupole of a bend. A tilt, and face
  angles of an `RBend`, are errors with `strict=true`; both were ignored.
- **`read_madx` dropped the drifts of a `SEQUENCE`**: only the elements were kept, so
  the lattice was shorter than the machine and its optics wrong. The space between
  the elements is now filled, with `L`, `REFER`, `FROM`, `REFPOS` and nested sequences
  understood; overlaps, a missing `L` or `AT`, and elements outside the sequence are
  errors. Files using `LINE` were not affected.
- **Skew sextupoles and octupoles from MAD-X and PALS files were 2 and 6 times too
  strong**: `K2S` and `K3S` went into `polynom_a` without the `1/n!`. `write_pals` had the
  inverse error, so PALS files with skew sextupoles or octupoles written by earlier
  versions have to be written again.
- **MAD-X `MULTIPOLE` was imported with zero strengths**, without a warning: arrays such as
  `KNL := {0, 0.1}` were not parsed. They are now, with the `1/n!` and all orders up to
  the octupole that the kick needs; the PALS thin multipole had lost both, and ignored
  `Kn1L`. Unsupported components are an error with `strict=true`.
- `ThinMultipole` drifts over a nonzero length (CPU and GPU), and `Translation` and
  `YRotation` reject one. All three counted it in the lattice without tracking it.
- `AccelCavity` counted its length `L` in the lattice but did not drift over it. It is
  now drift-kick-drift like `RFCavity`; `L = 0` is unchanged.
- **Off-energy particles slip in every magnet.** `Solenoid`, `Corrector`, `LBend`
  (CPU and GPU where supported) and `Wiggler` kept the path length but left out
  the velocity, `Δz ≈ L δE/(β0γ0)²`: 0.11 mm over 0.2 m at `δE = 1e-3` for a
  350 keV electron, 0.19 mm for a 400 MeV proton, 2e-12 m for a 5 GeV electron.
  Momentum compaction, slip factor and synchrotron motion of a low-energy line
  or ring containing them change.
- The dipole fringe models with a fringe integral (Brown, SOLEIL, THOMX) scaled with
  `1 + δE`, and the hard-edge multipole fringes with `E/(P0c)`, instead of the
  momentum `P/P0`: the latter made the fringe kick too small by `β0`. The internal
  `edge_fringe_entrance`/`edge_fringe_exit` take `beti` after `method`.
- The packed kernel applied Brown's edge to every bend whatever its
  `fringe_bend_entrance`/`_exit` model, and left out the longitudinal term that makes
  the edge symplectic. It now calls the scalar edge.
- New `test/verify_low_energy.jl` compares every magnet with the Lorentz force from
  10 keV to 5 GeV; the conventions page says what limits low-energy use.

## [0.2.0] — 2026-09-18

First public release. Earlier development snapshots (0.1.0) were never
tagged or registered; the notes below describe what changed relative to them,
for anyone who used the repository directly.

### Breaking

- **`SpaceCharge` is removed.** It applied no kick, and it added its length to
  the lattice without drifting over it. The `DriftSC`, `QuadrupoleSC`, ...
  elements stay, but are now documented as what they are: ordinary magnets that
  store space-charge parameters without using them.
- **`Beam(energy)` takes the total energy.** The positional argument is now
  `E0` in eV — what MAD-X `ENERGY` and PALS `E_tot_ref` mean — instead of the
  kinetic energy inherited from JuTrack. `Beam(kinetic=K, mass=m)` and
  `Beam(pc=P0c, mass=m)` cover low-energy machines; `kinetic_energy(beam)` and
  `p0c(beam)` read the derived quantities back. A positional energy below the
  rest mass throws, which catches a kinetic energy passed by mistake. The
  `energy` field of `RFCavity`, `CrabCavity`, `AccelCavity` and `Wiggler` is
  likewise total (the Wiggler already was, so the elements are now consistent
  with each other), and `P0c = β0 E0` replaces the kinetic-energy formula in
  the RF normalisation on CPU and GPU. Readers map MAD-X `ENERGY`/`PC` and PALS
  `E_tot_ref`/`pc_ref` onto the new forms directly; `examples/data/fodo.madx`
  now says `ENERGY=3.0`. For a 3 GeV electron the shift is 1.7e-4 in γ0.
  `Beam(kinetic=3.0e9)` reproduces the old `Beam(3.0e9)` bit for bit.
- **Momentum convention at the interface.** Every `dp` argument
  (`getchrom`, `find_closed_orbit_4d`, `findm66`, `fastfindm66`,
  `findm66_refpts`, `fastfindm66_refpts`, `twissring`, `twissline`,
  `periodicEdwardsTengTwiss`), the `dpp` step of `getchrom`, and the values
  returned by `getchrom` and the dispersion of `periodic_twiss` are now relative momentum
  `δP = (P-P0)/P0`, matching MAD-X, elegant and AT. Coordinate vectors, `orb`,
  `reference` and returned Jacobians keep the stored `δE = (E-E0)/(P0c)`.
  Conversion is exact, via `(1+δP)^2 = 1 + 2δE/β0 + δE^2`. Pass `wrt=:deltae`
  to any of these for the previous behaviour, and drop hand-applied `beam.beta`
  factors. Invisible for ultrarelativistic beams (β0 = 1 − 1.4e-8 at 3 GeV
  electrons), a 12.5 % effect for a 1 GeV proton.
- **Chromaticity is always measured about the off-momentum closed orbit.**
  `getchrom` (and the chromaticities, dispersion and momentum compaction of
  `periodic_twiss`) re-solve the 4-D closed orbit at every momentum step, so
  the sextupole feed-down is sampled where the beam actually sits — the
  chromaticity of the ring. The previous default, an on-axis launch (JuTrack's
  convention), samples the feed-down along a trajectory that betatron-
  oscillates about the closed orbit and is off by a few percent of the
  sextupole contribution (on a ring corrected to ξ = 0 it reported
  (+0.30, −0.47)); the `closed_orbit` keyword is removed and there is no
  on-axis option. `getchrom` throws on a lattice with no stable off-momentum
  closed orbit and on a non-periodic lattice. The finite difference is now
  centered by default (`centered=false` for one-sided).
- **PolySeries.jl is a hard dependency** and Taylor maps are the default
  `method` of `getchrom` and `periodic_twiss` (see
  Added). Code that relied on the finite-difference numbers to the bit should
  pass `method=:fd`; installations must add PolySeries by URL until it is
  registered.
- **One tracking interface.** `track(lat, r_or_coords, beam; nturns=1, ...)`
  and `track!(coords, lat, beam; nturns=1, lost=nothing, threaded=false, ...)`
  replace the line/ring split: one particle or an `N x 6` matrix, one pass or
  many turns (`nturns > 1` requires a periodic lattice), serial or threaded,
  and `track!(coords, gpulattice; nturns)` for a packed `GPULattice`. Lost
  particles come back as `NaN` from every path, with the optional `lost`
  vector carrying a flag per particle. **`ringpass`, `ringpass!` and
  `batch_ringpass!` are removed** — `track(...; nturns=n)` and
  `track!(...; nturns=n)` replace them. `linepass`, `linepass!`,
  `cpu_batch_linepass!` and `batch_linepass!` remain as the single-pass /
  positional spellings, `linepass`/`linepass!` keeping JuTrack's loss
  convention (a flag, coordinates left as they were). `linepass!` now accepts
  any flag vector and a `Beam` whose precision differs from the coordinates.
- **One Twiss interface.** `twiss(lat, beam; entrance=nothing, kwargs...)`
  replaces the pair `TwissLineResult`/`TransportTwissResult` with a single
  `TwissResult` for rings and lines. Without `entrance` it is the periodic
  solution (`periodic_twiss`, `twissline`), with `entrance` — an `optics4DUC`
  (now read with its `eta`/`etap`) or another `TwissResult` to chain from —
  the propagation through a line (`transport_twiss`), dispersion included.
  The result gained the fields `periodic`, `method`, `dx`, `dpx`, `dy`, `dpy`,
  `length` (was `circumference`), `alphac`, `slip`, `chromx`, `chromy`, and
  the optional `chrom2x`, `chrom2y` (`second_order=true`),
  `radiation = (I1, …, I5)` (`radiation_integrals=true`) and `detuning`
  (2×2 `∂Q/∂J`, `detuning=true`); ring-only fields are `nothing` for a line,
  and a line's `tunex`/`tuney` are its total phase advance over 2π. Both
  cases accept the same keywords.
- **Sampling keywords.** `slices=n` splits every element of finite length
  into at least `n` pieces for smooth optics inside thick elements; `max_step`
  now also splits thick multipoles, not only drifts and bends. Neither ever
  integrates an element in fewer steps than configured (`refine_lattice` has
  the same keywords).
- **`periodic_dispersion` and `DispersionLineResult` are removed.** The
  dispersion is the `dx`, `dpx`, `dy`, `dpy` of `periodic_twiss`, computed from
  the same Jacobians as the Twiss functions with the same `wrt`, `method` and
  sampling keywords; the wrapper only re-packaged those arrays at the full
  cost of `periodic_twiss`. Replace `periodic_dispersion(lat, beam; kw...).dx`
  by `periodic_twiss(lat, beam; kw...).dx`.
- **`LongitudinalRFMap` slip corrected to `Δz = −C η δE / β0²`** (was `/β0`)
  [this change was wrong, as `C` was not taken from the synchronous frequency; undone in the next
  version]:
  the stored `z = s/β0 − ct` needs a second `1/β0` on top of the `δE → δP`
  conversion. Ultrarelativistic rings are unaffected; a `β0 = 0.875` proton
  ring was slipping 12.5 % too little. The corrected map matches the path
  length of the tracked off-momentum closed orbit.
- **Integration-step defaults** are per element type: `Quadrupole`,
  `QuadrupoleSC`, `SBend`, `SBendSC`, `ExactSBend` use 4 (was 10);
  `Sextupole`, `SextupoleSC` use 2 (was 10); `Octupole`, `OctupoleSC` use 1
  (was 10; a thin-kick element, converged at one step). On a
  240-element arc this is a 2.9x speed-up for a 1.8e-4 tune offset against a
  200-step reference; raise `num_int_steps` for precision optics. `read_madx`
  now defaults `num_int_steps` to `nothing` (per-type defaults) like
  `read_pals`; an explicit value still forces one count everywhere.
- **AT-style dipole edges are symplectic.** Edge maps with a fringe integral
  (Brown, SOLEIL, THOMX) now carry the longitudinal term their Hamiltonian
  implies, `z += y²/2 ∂fy/∂δ` (and `x += y²/2 ∂fy/∂px` for THOMX), which AT and
  JuTrack omit. Jacobian symplecticity error goes from 3.5e-7 / 1.2e-5 to the
  finite-difference floor. The correction is `O(y²)` and confined to `z`, so
  tunes, Twiss, chromaticity, dispersion and RF-free tracking are bit-for-bit
  unchanged; it matters only where `z` feeds back (6-D tracking with RF).
  `const SYMPLECTIC_BEND_EDGE = true`; `Val(false)` restores the AT map.
- Removed the exports `drift6!` and `strthinkick!`, which referred to functions
  that did not exist.
- Single-particle `linepass`/`ringpass` now enforce element apertures and
  return `NaN` coordinates on an aperture loss (`check_apertures=false` tracks
  through apertures as before). `cpu_batch_linepass!` enforces apertures and
  resolves turn-dependent parameters every turn; both previously ignored them.
- `find_closed_orbit_4d`/`_6d` throw when the Newton iteration does not
  converge (`strict=false` warns and returns the last iterate); they previously
  returned unconverged orbits silently.
- `ParamSweepLattice` rejects sweeping a bend's curvature slot, which the
  kernel derives from `angle/L`; the sweep would otherwise have been ignored.
- The longitudinal coordinate is the canonical `z = s/β0 − ct` (positive for
  an early particle); JuTrack's positive-delay convention is recovered with
  `diag(1,1,1,1,-1,1)`. All maps use the exact `δE`-to-momentum conversion at
  finite β0.

- Julia 1.12 or newer is required (PolySeries.jl, the TPSA companion, needs
  it).

### Added

- Thick multipoles, bends, SC magnets, and wigglers now implement classical
  synchrotron-radiation damping with `rad=1` and seeded Gaussian quantum
  excitation with `rad=2`. The kicks use the exact stored `delta_E` to
  momentum conversion, are reproducible across serial and threaded tracking,
  and reject unsupported packed-GPU use. The excitation follows Sands' photon
  diffusion, so a ring tracked to equilibrium reproduces
  `Cq γ² I3/(J_E I2)` and `Cq γ² I5/(J_x I2)`. Wiggler radiation no longer
  applies an extra entrance loss and requires an integral number of periods.
  Optics functions (`twiss`, `gettune`, `getchrom`, `one_turn_map`,
  `transfer_map`, `findm66` and friends, `find_closed_orbit_4d/6d`,
  `tpsa_map`) ignore `rad` and describe the radiation-free machine; only
  tracking radiates.
- `track!` observes the bunch as beam position monitors do: with `observe`,
  increasing element indices, and `observed`, a `3 x length(observe) x nturns`
  array, it writes after each of those elements, on every turn, the number of
  particles still alive and the sums of their `x` and `y`. Serial and threaded
  tracking count the same particles (the threaded sums add each thread's chunk
  first, so they agree to rounding), with one synchronisation per turn as
  before, so turn-by-turn readings no longer need the ring cut into stretches.
- Threaded `track!` no longer pays for dynamic dispatch on every element of
  every thread's chunk: a chunk travels through the turn as one object (one
  dispatch per element, nothing boxed), and the check for collective elements
  resolves only time-varying ones. On the EIC RCS (3244 elements, radiating,
  192 observation points) a threaded turn allocates 0.2 MB instead of 8 MB, and
  16 particles on 8 threads take 1.2 ms a turn instead of 2.7 ms.
- Radiation is taken once per integration step, after it, with the field and
  the path at the step's mean position, as Xsuite takes it; a step is no longer
  split around the radiation kick. A radiating magnet then costs about a
  quarter more than a conservative one instead of three times as much, and the
  damping partition and quantum equilibrium tests pass unchanged. `LBend`
  takes `rad` as well: its closed-form body is one step, so a thick
  quadrupole (`LBend(L, 0.0; K=k1)`) radiates without integration steps.
- `Wiggler` takes `mass` and `charge` (electron defaults) and normalises its
  map to the reference particle — kinematics through `E/m`, the wiggler
  parameter through `|q|·Bmax·lw/m`, radiation through the particle's
  classical radius — instead of hard-coding the electron. Electron results
  are unchanged bit for bit.
- `deltap_from_deltae`, `deltae_from_deltap`: exact, cancellation-free
  conversions between the stored and momentum conventions.
- `periodic_twiss` computes, besides the Twiss functions, the dispersion,
  momentum compaction and slip factor (from the closed-orbit path length),
  chromaticity, and on request the second-order chromaticity (3-point
  stencil), the synchrotron-radiation integrals I1–I5 over the bend bodies,
  and the amplitude-dependent tune shift `∂Q_i/∂J_j` from tracking at several
  actions with a NAFF tune estimate. `transition_gamma(tw)` derives γ_tr.
- **Ring optics default to Taylor maps.** `getchrom` and `periodic_twiss`
  take `method=:tpsa` (default) or `method=:fd`. With
  `:tpsa` every quantity is an exact derivative of a truncated Taylor map
  about the closed orbit: closed orbit and transfer matrices from the order-1
  map, chromaticities from the order-2 map including the closed-orbit term
  Σ D_k ∂Q/∂x_k, detuning from the order-3 map — no step sizes and no noise
  floor. `:fd` (finite differences of tracking, the previous behaviour) agrees
  to its truncation error (tunes 1e-12, β 1e-11, ξ ~1e-6 absolute, ξ₂ ~1e-3),
  is 1.5–4× faster for the linear/chromatic quantities and 5–20× slower for
  the detuning; it remains the route for elements without a series map
  (`LBend`). Each quantity uses the lowest order that contains it (1 for
  closed orbit and Jacobians, 2 for ξ, 3 for ∂Q/∂J), a reference that already
  closes skips the Newton solve, and off-momentum orbits are seeded from the
  linear dispersion.
  **PolySeries.jl is therefore a hard dependency** (formerly the optional
  `TrackPadPolySeriesExt`; its code is now `src/tpsa_polyseries.jl` and
  `tpsa_map`, `polyseries_variables`, `polyseries_one_turn_map` are always
  available). Until PolySeries is registered, add it by URL before TrackPad.
- The hard-edge dipole fringe of `ExactSBend` has a Taylor map (PolySeries
  now provides `atan`), so the default `ExactSBend` works with `method=:tpsa`
  and `tpsa_map`.
- Strong beam–beam elements `StrongThinGaussianBeam` and `StrongGaussianBeam`
  with the Bassetti–Erskine field (Weideman Faddeeva), physical amplitude from
  `beambeam_amplitude`/`classical_radius`, Hirata synchro-beam slicing, a
  round-beam power series for TPSA maps, and a GPU kernel branch.
- `cpu_batch_linepass!` threads over contiguous particle chunks; function
  barriers in both matrix trackers remove one dynamic dispatch and one heap
  allocation per particle-element (2.3x faster, allocation-free, bit-identical
  results).
- Matched macroparticle generation (`matched_gaussian`, `matched_covariance`,
  `gaussian_distribution`) with exact finite-sample moments, and the covariance
  diagnostics `beam_covariance`, `projected_emittances`, `eigenemittances`.
- Sampled optics (`sample_integrator_steps`, `max_step`) and lattice glyphs for
  Makie (`plot_lattice!`, `lattice_plot_data`).
- Documentation: every exported symbol is documented and the build enforces it
  (`checkdocs = :exports`); new Performance page; conventions page
  restructured with a "Differences from JuTrack" section; MIT license,
  citation metadata, CI and documentation workflows.
- JuTrack is no longer a test dependency. The parity suite compares against
  frozen JuTrack output in `test/jutrack_reference.jl`, regenerated by
  `test/jutrack_reference/generate.jl` (the only file that uses JuTrack); every
  assertion and tolerance is unchanged, and `verify_elements.jl` fails if a
  parity case and the recorded data drift apart. PolySeries is now the package's
  only unregistered dependency. See `test/jutrack_reference/README.md`.

### Fixed

- **Metal tracking works again.** Since the beam-beam element joined the packed
  kernel, the kernel contained `Float64` arithmetic (a coefficient table, and
  Base's `ComplexF32` division), which Metal refuses, so no lattice could be
  tracked on an Apple GPU. The field is now evaluated entirely in the working
  precision; `Float64` results are bit-for-bit unchanged. The new `test/metal`
  environment, run in CI, compiles the kernels for Metal without Apple hardware.
- The first `twiss` of a ring containing an `SBend` compiled for more than a
  minute after the curved-frame multipoles were introduced. The bend kernels are
  now called rather than inlined for series coordinates.
- `test/verify_examples.jl` read the gitignored `examples/Manifest.toml`, so the
  suite failed on every fresh clone.
- `Wiggler` maps propagate TPSA coordinates (`tpsa_map`, `method=:tpsa`
  optics). The planar-wiggler sinc expansion asked for a type-level
  `one(CTPS)`, which cannot exist; it now builds the unit from the coordinate.
  Its kernels sit behind the same series-coordinate inlining barrier as the
  exact bend's, so the first TPSA map compiles in ~2 s rather than ~2 min.
- **Combined-function bends now carry the curvature of their gradient.** Inside
  a bend the field term of the Hamiltonian is ``-\psi`` with
  ``\psi=(1+hx)a_s``, and Maxwell's equations are
  ``\psi_{xx}+\psi_{yy}-\tfrac{h}{1+hx}\psi_x=0``, not Laplace's. TrackPad
  applied a *straight* multipole kick — as AT, JuTrack and PTC `exact=false` do
  — so the body field of a bend with a gradient was not a real field, missing
  ``\Delta p_x' = -hK_1x^2 + hK_1y^2/2`` and ``\Delta p_y' = +hK_1xy``:
  vertically a sextupole of strength ``k_2=hK_1``, horizontally that plus
  ``-hK_1x^2``. Both `SBend` and `ExactSBend` (and `RBend`, `SBendSC`,
  `RBendSC`, `ERBend`) now evaluate the curved-frame recursion for the full
  multipole set, on CPU and GPU. Linear optics are unchanged —
  ``x''+(h^2+K_1)x=h\delta`` was already right — so this moves only chromatic
  and geometric quantities, but it moves them a lot in a compact machine: on a
  24-cell gradient-dipole ring at ``\rho=11.5`` m, ``\xi_x`` goes from −4.7254
  to −1.4737, and `ExactSBend` now reproduces PTC (`exact=true`) and MAD-X
  exactly where before it gave −3.8693. The error scales with the curvature
  (26 % at ``\rho=23`` m, 0.3 % at 183 m), so storage rings are unaffected.
  `SBend` keeps the expanded kinetic term, so it still differs from PTC
  `exact=true` by the documented ``hx(p_x^2+p_y^2)/2(1+\delta)`` term, but it
  is no longer bit-compatible with pyAT/JuTrack for a bend *with a gradient* —
  `CURVED_MULTIPOLES = false`, or
  `_curved_multipole_field(..., Val(false))` per call, recovers their kick.
  Pure dipoles are bit-for-bit unchanged. The two JuTrack parity cases that use
  a gradient are now pinned as a deliberate, quantified divergence.
- `Lattice` recursed until it overflowed the stack when given a collection whose
  element type was not narrowed to `AbstractElement` — an `Any[...]` literal, or
  a vector built from locals the compiler had to box. It now narrows the element
  type, and rejects a non-element with an `ArgumentError` naming the offending
  types.
- The standard bend's dispersion kick used the linearised `δE/β0` for `δP`
  (AT's and JuTrack's `β0 = 1` form). It now uses the exact
  `δP = δE(2/β0 + δE)/(1 + P/P0)`, so the off-momentum optics of a finite-β0
  ring no longer depend on the species at `O(δ²)` (9e-6 in the tune at
  δP = 2e-3 for a β0 = 0.875 proton ring; zero for electrons).
- `ExactSBend`'s body formed `x_new = (pz_new − pzmx cos + px sin − 1)/h`
  literally, losing ~1e-14 m per step to cancellation; over a ring this
  corrupted finite-difference Jacobians at 1e-4 (tune noise 1e-5, chromaticity
  off by units). The algebra is unchanged but every `pz − 1` is now formed as
  `(p² − 1 − px² − py²)/(pz + 1)`; finite differences and Taylor maps now
  agree on exact-bend rings as they do on standard-bend rings.
- The drift's `z` update `L[(1/β0 + δE)/pz − 1/β0]` is evaluated through its
  conjugate form without subtracting two `O(L)` numbers (CPU, GPU and exact
  bend). This removes the 1e-6 floor of the finite-difference momentum
  compaction: `method=:fd` and `method=:tpsa` now agree on `αc` to 1e-12.
  JuTrack parity tests compare to JuTrack's roundoff (1e-14) instead of the
  bit.
- Radiation integrals sampled `D` and `H` only at element boundaries, which
  overestimates `I1`, `I4`, `I5` by `(hL)² D''/12D` — 4 % on a 7.5° bend and
  inconsistent with the ring's own `αc·C`. Each bend body is now sliced
  internally and integrated with Simpson; `I1 = αc·C` holds to 1e-9 and
  `I1`–`I5` match MAD-X `synch_1..5` to 1e-8.
- Cross-code reference: `test/verify_ring_optics.jl` pins tunes, Twiss,
  dispersion, `αc`, `ξ`, `ξ₂`, `I1`–`I5` and `∂Q/∂J` of a 24-cell ring
  against MAD-X 5.09.03, PTC, Xsuite 0.114 and pyAT (see the conventions page
  for which bend model each code corresponds to).
- The PALS reader's `Wiggler` branch called `Wiggler(len)` with no parameters
  and always threw an unrelated "lw must be positive" error. PALS carries no
  wiggler parameter group TrackPad maps, so a PALS wiggler is now handled as an
  unsupported element: a clear error with `strict=true`, a drift with a warning
  otherwise. The I/O guide no longer lists wigglers as supported.
- `StrongGaussianBeam` was being handed a kinetic `beam.energy` in its
  `total_energy` slot by callers; with `Beam.energy` now total the two agree.
- The PolySeries extension re-implemented every tracking kernel for `CTPS`
  coordinates; the copies were proven bit-identical to the generic core and
  removed (790 → 162 lines). Only the round-beam series, the `ExactSBend`
  fringe guard, the `LBend` rejection and the TPSA utilities remain.
- `pass!(::Marker, r)` failed for TPSA coordinates because its default `beti`
  was built from the coordinate type (`one(S)`), which `CTPS` cannot provide.
- Twiss and dispersion functions resolve time-varying elements at `t = 0`
  instead of failing on `timed` lattices; kernels are generic in the coordinate
  type so `Float32` and dual coordinates flow through every element.
- Longitudinal wake deposition uses cloud-in-cell weights and a
  bin-edge-interpolated kick on a padded grid.

## [0.1.0] — unreleased

Internal development snapshots migrated from JuTrack.jl: element kernels,
PALS and MAD-X readers, PolySeries and Enzyme extensions, CUDA and Metal
backends.
