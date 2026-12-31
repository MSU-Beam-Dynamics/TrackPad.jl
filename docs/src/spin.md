```@meta
CurrentModule = TrackPad
```

# [Spin](@id spin_guide)

TrackPad transports the spin along any orbit by the Thomas-BMT equation, in lines and in
rings, and finds for a ring

- the direction ``\hat n_0(s)`` that repeats itself on the closed orbit, and the spin tune;
- the invariant spin field ``\hat n(\vec z)`` at any phase-space point, with the
  amplitude-dependent spin tune and the highest polarization a torus can keep;
- for electrons, positrons and muons, the equilibrium polarization by synchrotron radiation and
  the time in which it builds up.

Tracking and the invariant spin field also run on a GPU.

The orbit is that of [`track`](@ref), bit for bit. The spin has no effect on it.

## Usage

```julia
using TrackPad, StaticArrays

beam = Beam(5.0e9)                    # beam.anomaly is a = (g-2)/2 of the electron
r = SVector(1e-3, 0.0, 1e-3, 0.0, 0.0, 0.0)

# A line or one turn: coordinates at the end, and the 3x3 rotation S_out = R * S_in
r1, R = spin_map(line, r, beam)

# Tracking: one particle, or an N x 6 matrix of coordinates and an N x 3 matrix of spins
r1, S1 = track_spin(ring, r, SVector(0.0, 1.0, 0.0), beam; nturns = 100)
track_spin!(coords, spins, ring, beam; nturns = 100, threaded = true)

# Ring: the closed-orbit direction at every element boundary, and the spin tune
spin = closed_orbit_spin(ring, beam)
spin.n0[1, :], spin.tune

# Ring: the invariant spin field at r
f = invariant_spin_field(ring, r, beam)
f.n, f.tune, f.plim, f.error

# Ring: radiative polarization
p = radiative_polarization(ring, beam)
p.polarization, p.time / 60           # equilibrium, and minutes to reach it
```

The spin components are those along ``x``, ``y`` and ``s`` of the local reference frame.

`Beam` knows the anomaly of the electron, muon, proton, deuteron, triton and helion from
the mass. Give it for any other particle: `Beam(E; mass, charge, anomaly)`.

With an RF cavity that acts on the closed orbit, pass the six-dimensional orbit:

```julia
co = find_closed_orbit_6d(ring, beam)
closed_orbit_spin(ring, beam; orbit = co)
invariant_spin_field(ring, co + SVector(1e-3, 0, 1e-3, 0, 0, 5e-4), beam; orbit = co)
```

`spin_map` accepts Taylor-series coordinates, which gives the derivatives of the rotation
with respect to the orbit.

### Derivatives with respect to the lattice

Enzyme differentiates all of these functions in forward and reverse mode. The parameters go into
a vector, and the lattice is built inside the function:

```julia
using TrackPad, Enzyme

ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(k) = closed_orbit_spin(ring(k), Beam(3e9)).n0[1, 3]
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-4])[1]      # [∂n₀ₛ/∂k1, ∂n₀ₛ/∂kick]
```

The docstring of each function has such an example, and the [guide](guide.md#What-Enzyme-can-differentiate)
lists the exceptions: Taylor-series coordinates in forward mode only, and no GPU arrays.

### On a GPU

```julia
using CUDA                                             # or Metal, with Float32

gl = gpu_adapt(ring, beam, CUDABackend(); dtype = Float64)
coords, spins = CuArray(coords), CuArray(spins)        # N x 6 and N x 3
track_spin!(coords, spins, gl; nturns = 1000)

on_orbit = closed_orbit_spin(ring, beam)               # on the CPU
f = invariant_spin_field(gl, coords, on_orbit; nturns = 4096)
```

The orbit is that of `track!(coords, gl)`, on a GPU up to rounding because the two kernels are compiled
separately, and the spin model is that of the CPU. The elements are those
of [`GPULattice`](@ref), so there is no radiation on the GPU, and no spin flips. The number of turns
for the invariant spin field is fixed there; `f.error` tells whether it was enough. `Float32`
gives it to about 1e-4.

## Conventions

For a reference particle in a bend of angle ``\theta`` the spin turns by
``-a\gamma\theta`` about ``y`` in the local frame, as ``x`` points away from the centre.

The spin tune ``\nu`` in ``[0,1)`` counts turns by ``-2\pi`` about ``\hat n_0``, so that a
flat ring of positive bends has ``\nu=a\gamma\bmod 1`` with ``\hat n_0=\hat y``. The pair
``(\hat n_0,\nu)`` describes the same motion as ``(-\hat n_0,1-\nu)``. TrackPad gives
``\hat n_0`` pointing up at the start of the lattice; Bmad gives ``\nu\le 1/2`` with the sign
of ``\hat n_0`` that goes with it, and Xsuite gives ``\hat n_0`` up with ``\min(\nu,1-\nu)``.

## Model

With ``\vec b=q\vec B/P_0``, ``p_s`` the kinetic momentum along ``s`` in units of ``P_0`` and
``h`` the curvature,

```math
\frac{d\vec S}{ds}=\left(-\frac{1+hx}{p_s}\left[(1+a\gamma)\,\vec b
-a(\gamma-1)(\vec b\cdot\hat p)\hat p\right]+h\hat y\right)\times\vec S .
```

The rotation is applied at every kick of the symplectic integrator, with the momentum halfway
through the kick, so its error is of fourth order in the step like that of the orbit. It
grows with ``a\gamma``: raise `num_int_steps` at high energy. With the default 4 steps, the
spin tune of the 24 GeV proton ring in the tests (``a\gamma=46``) is converged to 1e-5.

| Element | Spin model |
|---------|------------|
| `ExactSBend` | exact in the design field, at any ``a\gamma\theta`` |
| `SBend`, `LBend` | the field met along the orbit; limited by the expansion of the orbit in the slopes, 1e-7 per bend at 1 mrad |
| Ends of a bend | ``\int B_s\,ds=\pm hy`` from the field lines that leave the magnet, whenever `fringe_bend_*` is on |
| Ends of quadrupoles, sextupoles, octupoles | the same from their potential, with `fringe_*` on |
| `Solenoid` | exact inside, with the radial field at the ends |
| `RFCavity`, `AccelCavity` | the accelerating field on a particle with a slope, any energy gain; the transverse fields of the synchronous wave; the electric field at the ends, with `fringe_*` on |
| `CrabCavity` | deflection by the magnetic field of a TM110 mode |
| `Wiggler` | the field of the element, in the steps of its integrator |
| `StrongThinGaussianBeam`, `StrongGaussianBeam` | electric and magnetic field of the opposing beam |
| `Patch`, `YRotation`, `r1`/`r2`, px and py offsets in `t1`/`t2` | the rotation of the frame |

The field of the bunch itself in the `*SC` elements does not act on the spin. Collective elements
and Lorentz boosts are not supported and give an error.

A beam-beam lens deflects with the electric and the magnetic field of a beam that comes from the
front, in equal parts at high energy, and turns the spin by ``a\gamma+1-\frac{1}{2(\gamma+1)}``
times the deflection, where a magnet turns it by ``a\gamma+1`` times. `StrongGaussianBeam` uses the
speed of the strong beam it is built with, `StrongThinGaussianBeam` that of light.

``\gamma`` is that of the particle, ``(E_0+\delta_E P_0c)/mc^2``. In a linac, accelerate with
`RFCavity`, which leaves the gain in ``\delta_E``; `AccelCavity` takes the gain of the reference
particle out, so the spin downstream would turn as at ``E_0``.

In a cavity the deflection by the wave turns the spin by ``-(\gamma-1)`` times its angle, with
``\gamma`` of the particle: the electric and magnetic forces nearly cancel and the Thomas precession
is left. In a linac, switch on the [RF edge focusing](@ref rf_edges) with `fringe_entrance=1` and
`fringe_exit=1`. The deflection at the edges comes from the electric field alone and turns the spin
by ``\beta^2[a\gamma+\gamma/(\gamma+1)]`` times its angle. Without the edges, a linac of twenty 1 m
cavities with 10 to 20 MV each has an error of a few per cent of the rotation at 100 MeV, and of
2e-3 of it at 10 GeV.

## Invariant spin field

``\hat n(\vec z)`` is the unit vector field that one turn maps into itself,
``\hat n(M(\vec z))=R(\vec z)\,\hat n(\vec z)``. TrackPad finds it by stroboscopic averaging
(Heinemann and Hoffstaetter, [Phys. Rev. E 54, 4240
(1996)](https://doi.org/10.1103/PhysRevE.54.4240)): the direction ``\hat n_0`` met on each turn
is carried back to the start and averaged. The average uses the smooth weights
``\exp[-1/(t(1-t))]`` in place of equal ones; its error then falls faster than any power of the
number of turns, and reached 1e-9 within some thousand turns in the examples below, where the
error with equal weights falls as one over the number of turns.

Turns double until the result changes by less than `tol`. Near a spin resonance this takes longer
and a warning tells when `max_turns` was not enough. For a chaotic orbit there is no such
average.

## Radiation

Magnets with `rad=1` or `rad=2` radiate as in `track`, and the spin follows the orbit that results.
Quantum excitation (`rad=2`) spreads the spins: this is the depolarization by radiation. The
spin flips of the Sokolov-Ternov effect, which polarize the beam, are a separate switch:

```julia
track_spin!(coords, spins, ring, beam; nturns, sokolov_ternov = :average)   # or :random
```

With `:average`, `spins` holds the polarization that belongs to each particle and relaxes by the
equation of Baier, Katkov and Strakhovenko,

```math
\frac{d\vec P}{dl}=-\frac{5\sqrt3}{8}\frac{r_e\bar\lambda_C\gamma^5}{\beta}\,\kappa^3
\left[\vec P-\tfrac29\hat v(\hat v\cdot\vec P)-\tfrac{8}{5\sqrt3}\hat u\right],\qquad
\hat u=-\hat v\times\dot{\hat v}/|\dot{\hat v}| .
```

With `:random`, single spins flip with the probability of their direction. The build-up takes
1e7 turns and more, which is too long to track; `radiative_polarization` evaluates the formula of
Derbenev and Kondratenko on the closed orbit instead, from the same rates and the derivative
``\partial\hat n/\partial\delta`` of the invariant spin field. That derivative comes from the linear
motion, so it shows the resonances ``\nu=k\pm Q`` and not those of higher order, such as the
synchrotron sidebands that matter when ``a\gamma\sigma_\delta`` is not small against ``Q_s``. Tracking
with `rad=2` contains them all.

A photon takes momentum along the direction of flight, so ``\partial\hat n/\partial\delta`` is taken with
``p_x`` and ``p_y`` shrinking in proportion. Bmad and Xsuite keep them fixed; the difference is 0.3 %
in the test ring. The rates hold for ``g`` close to 2 and are refused for hadrons.

## Accuracy

The reference is the Thomas-BMT equation itself, integrated together with the Lorentz force through
the field of every element. `test/thomas_bmt.jl` does this independently of the tracking code, and
`test/verify_spin.jl` compares the rotation matrices and what follows from them, for 5 GeV
electrons (``a\gamma=11.3``) and 24 GeV protons (``a\gamma=45.9``) unless noted. The ring has
24 bends, a vertical kicker, a solenoid and sextupoles; its orbit reaches 4 mm.

| Quantity | Difference from the Thomas-BMT equation: electrons | protons |
|----------|-----------|---------|
| Rotation in quadrupoles, sextupoles, octupoles, solenoids, `ExactSBend` | 5e-11 | 2e-10 |
| Rotation in a corrector of 1 mrad | 1e-9 | 4e-9 |
| Rotation in bends and quadrupoles with smooth fringes | 1e-10 | 9e-10 |
| Closed-orbit spin tune | 5e-12 | 3e-10 |
| ``\hat n_0`` | 5e-10 | 4e-9 |
| Invariant spin field, carried once around by the equation, 4-D and 6-D | 2e-9 | 2e-8 |
| Cavity with edges, 350 keV and 100 MeV electrons, 20 MeV protons, 20 pieces | 4e-10 | 9e-9 |
| Linac of ten cells, from 100 MeV, 1 GeV and 10 GeV, orbit 0.1 mm | 4e-9 | |
| Beam-beam lens, electrons and 275 GeV protons | 3e-12 | 3e-8 |

As a check of the polarization without its formula, 1000 electrons of 2.5 GeV were tracked for
64000 turns with quantum excitation in a ring with a strong solenoid: their polarization fell with a
time constant of 3.4e7 turns, for which `radiative_polarization` gives 3.3e7. The statistical error
is 4.5 %.

### Other codes

Bmad (20261217) and Xsuite (0.122) were compared as well. They make approximations of their own, so
a difference does not say which side is wrong; the equation does.

| Quantity | Code | Difference: electrons | protons |
|----------|------|-----------|---------|
| Closed-orbit spin tune | Bmad | 1e-9 | 6e-8 |
| | Xsuite, without the solenoid | 7e-10 | 2e-9 |
| ``\hat n_0`` | Bmad | 1e-9 | 1e-7 |
| Invariant spin field, 4-D | average of Bmad tracking | 3e-9 | 1e-7 |
| Invariant spin field, 6-D | Bmad `spin_stroboscope` | 1e-6 | 5e-5 (its convergence) |
| Beam-beam lens, 18 GeV e⁻ on 275 GeV p | Bmad `beambeam` | 1e-10 | |
| Equilibrium polarization (0.09 and 0.12) | Bmad, Xsuite | 1e-3, 2e-3 of it | |
| Polarization time without depolarization | Bmad, Xsuite | their digits, 4e-6 | |

Where they leave the equation:

- Bmad leaves out a term of second order in the bend fringe, the transverse part
  ``(p_y/p_s)\int B_s\,ds`` of the field that bulges out of the magnet. It changes the spin tune of
  this ring by 8e-6 (electrons) and 3e-5 (protons). The rings are compared without the fringe.
- The spin of Bmad's Runge-Kutta tracking through a travelling-wave cavity is off by 9e-5 in a linac
  of twenty cavities from 1 GeV, with the right orbit. Its `bmad_standard` tracking is not.
- Xsuite leaves out the spin rotation by the end fields of bends and solenoids.
- For the polarization both take one or a few points per magnet. Their bends had to be cut into
  slices, 8 for Bmad and 40 for Xsuite, because the spin turns by 3 rad in a bend of the test ring.
