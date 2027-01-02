"""
    TrackPad

Symplectic 6-D particle tracking and linear optics for accelerator lattices.

The core is a set of allocation-free element kernels on `SVector{6}`
coordinates `(x, px, y, py, z, δE)` that are generic in the coordinate type, so
one implementation serves scalar `Float64`/`Float32` tracking, truncated
power series maps (PolySeries `CTPS` coordinates, the backend of the default
optics method), automatic differentiation (Enzyme, via `TrackPadEnzymeExt`)
and packed multi-particle tracking on CPU threads or GPUs (KernelAbstractions;
`TrackPadCUDAExt`, `TrackPadMetalExt`).

Start with `Beam`, `Lattice`, `track`/`track!`, and the optics functions
`gettune`, `getchrom`, `twiss` (`periodic_twiss`/`transport_twiss`). Ring optics are
computed from Taylor maps by default (`method=:tpsa`) or from finite
differences of tracking (`method=:fd`). Physics and data conventions are
documented in the manual; the interface speaks the relative momentum
`δP = (P-P0)/P0` while the tracked state stores `δE`.
"""
module TrackPad

# Core dependencies
using LinearAlgebra
using StaticArrays
using Adapt
using PolySeries

# Element definitions (types and constructors)
include("elements.jl")

# Time-dependent parameter utilities
include("time_dependence.jl")

# Tracking physics (pass! functions for each element)
include("tracking.jl")

# Lattice and beam definitions
include("lattice.jl")

# Backend-independent lattice illustration geometry
include("lattice_plot.jl")

# Linear optics utilities
include("optics.jl")

# Matched macroparticle distributions and moment diagnostics
include("distributions.jl")

# TPSA map API and the PolySeries backend (default optics method)
include("tpsa.jl")
include("tpsa_polyseries.jl")

# Lattice I/O: PALS YAML and MAD-X readers/writers
include("io.jl")

# GPU-accelerated tracking (KernelAbstractions - Metal / CUDA / CPU)
include("gpu.jl")

# Re-export key symbols
export AbstractElement, AbstractMagnet, AbstractDrift, AbstractCavity
export AbstractTransferMap, AbstractTransverseMap, AbstractLongitudinalRFMap
export Marker, Patch, Drift, Quadrupole, Sextupole, Octupole
export SBend, RFCavity, ThinMultipole, Solenoid, Corrector
export DriftSC, QuadrupoleSC, SextupoleSC, OctupoleSC, SBendSC
export RBend, RBendSC, ERBend, LBend
export Translation, YRotation
export HKicker, VKicker
export Wiggler, CrabCavity, AccelCavity, LongitudinalRFMap
export LorentzBoost, InvLorentzBoost
export StrongThinGaussianBeam, StrongGaussianBeam
export classical_radius, beambeam_amplitude, gaussian_beam_field, faddeeva_w, CLASSICAL_RADIUS_EV_M
export LongitudinalRLCWake, LongitudinalWake, wakefieldfunc_RLCWake, wakefieldfunc
export physical_wake_scale
export TimeContext, TimeFunction, TimeDependentParam, Time, RealTime, Turn
export teval, time_lower, static_timecheck
export TimeVaryingElement, timed, materialize

export Beam, kinetic_energy, p0c, Lattice, isperiodic, refine_lattice
export pass!, track, track!, linepass, linepass!
export total_length, spos, findelem, get_length, materialize_lattice
export LatticeGlyph, lattice_plot_data, plot_lattice!
export AbstractOptics, AbstractOptics2D, AbstractOptics4D, optics2D, optics4DUC
export TwissResult
export transfer_map, one_turn_map, findm66, fastfindm66, findm66_refpts, fastfindm66_refpts
export twissPropagate, periodicEdwardsTengTwiss, twissring
export gettune, getchrom, twiss, periodic_twiss, transport_twiss, twissline
export find_closed_orbit_4d, find_closed_orbit_6d
export gaussian_distribution, matched_gaussian, matched_covariance
export match_moments!, beam_covariance, projected_emittances, eigenemittances
export check_lost, drift6, strthinkick, symplectic4_pass
export tpsa_map

# GPU acceleration
export GPULattice, ParamSweepLattice
export gpu_adapt
export batch_linepass!, param_sweep_linepass!
export cpu_batch_linepass!

# Automatic differentiation (implemented by TrackPadEnzymeExt)
"""
    batch_jacobian!(jacobian, coordinates, gl; nturns=1)

Compute one tracking Jacobian per initial condition using Enzyme.
Requires `using Enzyme`.

# Enzyme

This is already a derivative taken with Enzyme; do not differentiate it again.

```julia
using Enzyme
gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0)]), Beam(3e9); dtype=Float64)
coordinates = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
batch_jacobian!(zeros(2, 6, 6), coordinates, gl)[1, 1, 2]      # ∂x/∂px of the first particle
```
"""
function batch_jacobian! end

"""
    batch_hessian_vector_product!(result, coordinates, vectors, gl; kwargs...)

Compute one tracking Hessian-vector product per initial condition.
Requires `using Enzyme`.

# Enzyme

This is already a derivative taken with Enzyme; do not differentiate it again.

```julia
using Enzyme
gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0)]), Beam(3e9); dtype=Float64)
coordinates = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
vectors = [1.0 0.0 0.0 0.0 0.0 0.0; 1.0 0.0 0.0 0.0 0.0 0.0]
batch_hessian_vector_product!(zeros(2, 6, 6), coordinates, vectors, gl)[1, 5, 1]      # ∂²z/∂x² of the first particle
```
"""
function batch_hessian_vector_product! end

"""
    batch_hessian!(hessian, coordinates, gl; kwargs...)

Compute the full tracking Hessian for each initial condition.
Requires `using Enzyme`.

# Enzyme

This is already a derivative taken with Enzyme; do not differentiate it again.

```julia
using Enzyme
gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0)]), Beam(3e9); dtype=Float64)
coordinates = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
batch_hessian!(zeros(2, 6, 6, 6), coordinates, gl)[1, 5, 1, 1]      # ∂²z/∂x² of the first particle
```
"""
function batch_hessian! end

"""
    batch_gradient!(dloss, gradient, coordinates, gl, parameters;
                    nturns=1, batch_size=nothing) -> gradient

Gradient of a loss of the tracked bunch with respect to any number of parameters of the lattice,
on the CPU or on an NVIDIA GPU. Requires `using Enzyme`, and CUDA 6 for the GPU.

The loss is a number that depends on the coordinates after `nturns` turns. `dloss(final)` gets
these as an `N x 6` matrix and returns the derivative of the loss with respect to each of them,
another `N x 6` matrix, on the CPU or on the device. It may also compute the loss itself, and may
overwrite `final`.

- `gradient`: a vector with one entry for each parameter, on the CPU or on the device
- `coordinates`: the `N x 6` coordinates at the start, on the device of `gl`; not changed
- `parameters`: a vector of `(element, slot)`, with the slots of [`ParamSweepLattice`](@ref):
  1 is the length, and 2 the strength (`k1`, `k2`, `k3`, `ks`, `angle`, `volt`, `xkick`)
- `batch_size`: the number of particles that go backwards at the same time. More need more
  memory. By default as many as fit in 1 GiB

The strengths of all magnets together cost about 35 times as much as the tracking on an A100, and
about 6 times on the CPU. For a few parameters forward mode through [`track!`](@ref) is faster, on
both: see the [GPU guide](@ref gpu_lattice_gradient), also for the derivatives with respect to
variables of your own.

A lost particle has `NaN` in `final` and does not contribute to the gradient. `dloss` has to
leave it out of sums and means over the bunch.

```julia
using Enzyme
ring = Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0),
                               Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
gl = GPULattice(ring, Beam(3e9); dtype=Float64)
coordinates = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
quadrupoles = [(i, 2) for i in 1:length(ring) if ring[i] isa Quadrupole]
# loss = Σ x² + y² after 10 turns
batch_gradient!(zeros(2), coordinates, gl, quadrupoles; nturns=10) do final
    final[:, [2, 4, 5, 6]] .= 0
    2 .* final
end      # [∂loss/∂k1 of the first quadrupole, ∂loss/∂k1 of the second]
```

This is already a derivative taken with Enzyme; do not differentiate it again.
"""
function batch_gradient! end
export batch_jacobian!, batch_hessian_vector_product!, batch_hessian!, batch_gradient!

# Physical constants
export M_ELECTRON, M_PROTON

# TPSA utilities (implemented in tpsa_polyseries.jl)
"""
    polyseries_variables(T; order=1) -> SVector{6,CTPS{T}}
    polyseries_variables(x0::SVector{6,T}; order=1) -> SVector{6,CTPS{T}}

The six TPSA coordinate variables about the origin, or about the expansion
point `x0`, truncated at `order`. Sets the global PolySeries descriptor to
`(6, order)`.

# Enzyme

Forward and reverse mode, also with respect to `x0`:

```julia
using Enzyme, PolySeries, StaticArrays
line = Lattice(AbstractElement[Sextupole(0.2, 8.0), Drift(1.0)])
function f(x)
    r = polyseries_variables(SVector(x[1], 0.0, 0.0, 0.0, 0.0, 0.0))
    return element(linepass(line, r, Beam(3e9))[2], [1, 0, 0, 0, 0, 0])
end
gradient(set_runtime_activity(Reverse), f, [1e-3])[1]      # [∂M21/∂x] of the feed-down
```
"""
function polyseries_variables end

"""
    polyseries_one_turn_map(lat, beam; r0=zeros, order=1) -> SVector{6,CTPS}

Track the TPSA variables from [`polyseries_variables`](@ref) once through `lat`.
Equivalent to [`tpsa_map`](@ref) with `closed_orbit = r0`; kept for the
JuTrack-style call signature.

# Enzyme

Forward and reverse mode, as for [`tpsa_map`](@ref):

```julia
using Enzyme, PolySeries
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = element(polyseries_one_turn_map(fodo(k), Beam(3e9))[1], [0, 1, 0, 0, 0, 0])
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k
```
"""
function polyseries_one_turn_map end
export polyseries_variables, polyseries_one_turn_map

end # module TrackPad
