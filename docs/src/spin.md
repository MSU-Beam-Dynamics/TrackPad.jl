```@meta
CurrentModule = TrackPad
```

# [Spin](@id spin_guide)

TrackPad transports the spin along any orbit by the Thomas-BMT equation, in lines and in
rings, and finds for a ring

- the direction ``\hat n_0(s)`` that repeats itself on the closed orbit, and the spin tune;
- the invariant spin field ``\hat n(\vec z)`` at any phase-space point, with the
  amplitude-dependent spin tune and the highest polarization a torus can keep.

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
with respect to the orbit, and Enzyme differentiates it.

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
| `RFCavity`, `AccelCavity` | the accelerating field on a particle with a slope, any energy gain; the transverse fields of the synchronous wave |
| `CrabCavity` | deflection by the magnetic field of a TM110 mode |
| `Wiggler` | the field of the element, in the steps of its integrator |
| `Patch`, `YRotation`, `r1`/`r2`, px and py offsets in `t1`/`t2` | the rotation of the frame |

Magnets with `rad=1` or `rad=2` radiate as in `track`, and the spin follows the orbit that
results: spin diffusion by quantum excitation is included, the Sokolov-Ternov spin flips are
not. The field of the bunch itself in the `*SC` elements does not act on the spin.
Collective elements, beam-beam lenses, Lorentz boosts and the GPU are not supported and give
an error.

``\gamma`` is that of the particle, ``(E_0+\delta_E P_0c)/mc^2``. In a linac, accelerate with
`RFCavity`, which leaves the gain in ``\delta_E``; `AccelCavity` takes the gain of the reference
particle out, so the spin downstream would turn as at ``E_0``. As in the orbit, the focusing at the
two ends of an accelerating structure is left out.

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

## Comparison with other codes

Pinned in `test/verify_spin.jl`, for 5 GeV electrons (``a\gamma=11.3``) and 24 GeV protons
(``a\gamma=45.9``). The ring has 24 bends, a vertical kicker, a solenoid and sextupoles.

| Quantity | Reference | Difference: electrons | protons |
|----------|-----------|-----------|---------|
| Rotation in bends and quadrupoles with their fringes | direct integration of smooth fringe fields | 1e-10 | 9e-10 |
| Rotation in other magnets | Bmad, Runge-Kutta | 1e-8 | 1e-7 |
| Closed-orbit spin tune | Bmad | 1e-9 | 6e-8 |
| | Xsuite, without the solenoid | 7e-10 | 2e-9 |
| ``\hat n_0`` | Bmad | 1e-9 | 1e-7 |
| Invariant spin field, 4-D | average of Bmad tracking | 3e-9 | 1e-7 |
| Invariant spin field, 6-D | Bmad `spin_stroboscope` | 1e-6 | 5e-5 (its convergence) |

The codes differ in two places. The ring is compared without the bend fringe because Bmad leaves
out a term of second order there, the transverse part ``(p_y/p_s)\int B_s\,ds`` of the field
that bulges out of the magnet. It changes the spin tune of this ring, whose vertical orbit reaches
4 mm, by 8e-6 (electrons) and 3e-5 (protons); direct integration confirms it. Xsuite leaves out
the spin rotation by the end fields of bends and solenoids.
