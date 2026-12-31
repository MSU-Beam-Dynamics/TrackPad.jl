"""
    optics.jl

Linear optics utilities migrated from JuTrack concepts:
- one-turn map estimation
- tune extraction
- chromaticity (finite-difference)
- uncoupled 2D Twiss propagation along a lattice

These routines are numerical (finite-difference Jacobians) and intentionally
backend-agnostic for the current migration stage.
"""

using LinearAlgebra
using StaticArrays

export AbstractOptics, AbstractOptics2D, AbstractOptics4D, optics2D, optics4DUC
export TwissResult, transition_gamma
export transfer_map, one_turn_map, gettune, getchrom
export deltap_from_deltae, deltae_from_deltap
export twiss, periodic_twiss, transport_twiss, twissline
export find_closed_orbit_4d, find_closed_orbit_6d
export findm66, fastfindm66, findm66_refpts, fastfindm66_refpts
export periodicEdwardsTengTwiss, twissring, twissPropagate

"""Abstract supertype for TrackPad optics data."""
abstract type AbstractOptics end

"""Abstract supertype for one-plane optics data."""
abstract type AbstractOptics2D <: AbstractOptics end

"""Abstract supertype for transverse four-dimensional optics data."""
abstract type AbstractOptics4D <: AbstractOptics end

"""
    optics2D(beta, alpha, phase=0, eta=0, etap=0)

Courant-Snyder and dispersion data for one uncoupled transverse plane.
`gamma` is calculated as `(1 + alpha^2)/beta`.
"""
struct optics2D{T} <: AbstractOptics2D
    beta::T
    alpha::T
    gamma::T
    phase::T
    eta::T
    etap::T
end

function optics2D(beta::Real, alpha::Real, phase::Real, eta::Real, etap::Real)
    T = promote_type(typeof(beta), typeof(alpha), typeof(phase), typeof(eta), typeof(etap))
    b = T(beta)
    a = T(alpha)
    g = (one(T) + a^2) / b
    return optics2D{T}(b, a, g, T(phase), T(eta), T(etap))
end

optics2D(beta::Real, alpha::Real) = optics2D(beta, alpha, 0.0, 0.0, 0.0)

"""
    optics4DUC(bx, ax, by, ay)

Uncoupled transverse optics containing horizontal and vertical [`optics2D`](@ref)
values.
"""
struct optics4DUC{T} <: AbstractOptics4D
    optics_x::optics2D{T}
    optics_y::optics2D{T}
end

function optics4DUC(bx::Real, ax::Real, by::Real, ay::Real)
    T = promote_type(typeof(bx), typeof(ax), typeof(by), typeof(ay))
    ox = optics2D(T(bx), T(ax), zero(T), zero(T), zero(T))
    oy = optics2D(T(by), T(ay), zero(T), zero(T), zero(T))
    return optics4DUC(ox, oy)
end

"""
    TwissResult

Uncoupled optics along a lattice, returned by [`twiss`](@ref) (and its aliases
[`periodic_twiss`](@ref) and [`transport_twiss`](@ref)) at every boundary of
the sampled lattice (arrays have length `number of pieces + 1`; see the
`slices`, `max_step` and `sample_integrator_steps` keywords).

`periodic` records whether the result is the periodic solution of a ring
(evaluated about its closed orbit) or the propagation of supplied entrance
optics through an open line; `method` how the maps were obtained (`:tpsa`,
Taylor maps through PolySeries, the default, or `:fd`, finite differences of
tracking).

Linear optics: `s`, `betax`, `alphax`, `betay`, `alphay`, `mux`, `muy`
(accumulated phase, rad), `tunex`, `tuney` (the fractional tunes of a ring;
the total phase advance over 2π of a line) and `length` (the path length; the
circumference of a ring).

Dispersion `dx`, `dpx`, `dy`, `dpy` along `s`, as derivatives with respect to
the relative momentum `δP` (the `wrt` keyword selects the stored `δE`
instead). For a line it is propagated from the entrance dispersion.

Ring-only quantities are `nothing` for a line: the momentum compaction
`alphac = (1/C) dC/dδP`, the slip factor `slip = alphac − 1/γ0²`
([`transition_gamma`](@ref) derives γ_tr), the chromaticities `chromx`,
`chromy` `= dQ/dδP` about the off-momentum closed orbit, and — when requested —
`chrom2x`, `chrom2y` (the `δP²` Taylor coefficients of `Q(δP)`, i.e.
`½ d²Q/dδP²`; `second_order=true`) and `detuning`, the 2×2 amplitude-dependent
tune shift `∂Q_i/∂J_j` (`detuning=true`).

`radiation` holds the synchrotron-radiation integrals `(I1, I2, I3, I4, I5)`
over the bend bodies when `radiation_integrals=true` (ring or line), otherwise
`nothing`.
"""
struct TwissResult{T}
    periodic::Bool
    method::Symbol
    s::Vector{T}
    betax::Vector{T}
    alphax::Vector{T}
    betay::Vector{T}
    alphay::Vector{T}
    mux::Vector{T}
    muy::Vector{T}
    tunex::T
    tuney::T
    dx::Vector{T}
    dpx::Vector{T}
    dy::Vector{T}
    dpy::Vector{T}
    length::T
    # The results that may be missing: `alphac`, `slip`, `chromx` and `chromy` of a ring, and on
    # request `chrom2x`, `chrom2y`, `radiation` and `detuning`. The vectors are empty when there
    # is no result. Enzyme cannot handle a struct that stores an optional `NamedTuple` or
    # `SMatrix`, and with an optional number its reverse mode corrupts the memory.
    _ring::Vector{T}
    _chrom2::Vector{T}
    _radiation::Vector{T}
    _detuning::Vector{T}
end

@inline function Base.getproperty(tw::TwissResult{T}, name::Symbol) where T
    if name === :alphac
        return _of_ring(v -> v[1], tw, name)
    elseif name === :slip
        return _of_ring(v -> v[2], tw, name)
    elseif name === :chromx
        return _of_ring(v -> v[3], tw, name)
    elseif name === :chromy
        return _of_ring(v -> v[4], tw, name)
    elseif name === :chrom2x
        return _requested(v -> v[1], getfield(tw, :_chrom2), name)
    elseif name === :chrom2y
        return _requested(v -> v[2], getfield(tw, :_chrom2), name)
    elseif name === :radiation
        return _requested(v -> (I1=v[1], I2=v[2], I3=v[3], I4=v[4], I5=v[5]),
                          getfield(tw, :_radiation), name)
    elseif name === :detuning
        return _requested(v -> SMatrix{2,2,T,4}(v[1], v[2], v[3], v[4]),
                          getfield(tw, :_detuning), name)
    end
    return getfield(tw, name)
end

# `nothing` if not requested. Inside an Enzyme derivative the value has to have one type.
@inline function _requested(read::F, values::Vector, name::Symbol) where F
    if isempty(values)
        _within_autodiff() && throw(ArgumentError("twiss: `$name` was not requested"))
        return nothing
    end
    return read(values)
end

# `nothing` for an open line, and an error inside an Enzyme derivative as above.
@inline function _of_ring(read::F, tw::TwissResult, name::Symbol) where F
    values = getfield(tw, :_ring)
    if isempty(values)
        _within_autodiff() && throw(ArgumentError("twiss: an open line has no `$name`"))
        return nothing
    end
    return read(values)
end

Base.propertynames(::TwissResult) =
    (filter(name -> !startswith(string(name), "_"), fieldnames(TwissResult))...,
     :alphac, :slip, :chromx, :chromy, :chrom2x, :chrom2y, :radiation, :detuning)

@noinline function _as_vector(::Type{T}, values) where T
    v = Vector{T}(undef, length(values))
    for i in eachindex(v)
        v[i] = values[i]
    end
    return v
end

# True inside a derivative taken with Enzyme; the Enzyme extension adds the method that knows.
@inline _within_autodiff() = _within_autodiff(Val(:enzyme))
@inline _within_autodiff(::Val) = false

# The periodic dispersion: (1 - M44) D = M[1:4, 6]. The matrices have a fixed size because `\`
# of a `Matrix` contains a QR branch that Enzyme cannot compile.
@inline _periodic_dispersion(M::AbstractMatrix{T}) where T =
    (I - SMatrix{4,4,T}(@view M[1:4, 1:4])) \ SVector{4,T}(@view M[1:4, 6])

"""
    transition_gamma(tw::TwissResult) -> γ_tr

`1/sqrt(alphac)` of a periodic result; `Inf` when the momentum compaction is
zero and `NaN` when it is negative (imaginary transition energy). Throws for
the optics of an open line, which has no momentum compaction.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
arc(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.1),
                                 Quadrupole(0.25, k[2]), Drift(0.5), SBend(1.0, 0.1)]; periodic=true)
f(k) = transition_gamma(twiss(arc(k), Beam(3e9)))
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂γ_tr/∂k
```
"""
function transition_gamma(tw::TwissResult{T}) where T
    a = tw.alphac
    a === nothing && throw(ArgumentError("transition_gamma: an open line has no momentum compaction"))
    a > zero(T) && return one(T) / sqrt(a)
    return iszero(a) ? T(Inf) : T(NaN)
end

@inline _unit6(::Type{T}, i::Int) where T = SVector{6,T}(ntuple(j -> (j == i ? one(T) : zero(T)), 6))
@inline _as_lattice(lat::Lattice) = lat
@inline _as_lattice(seq::AbstractVector{<:AbstractElement}) = Lattice(seq)

@inline function _check_wrt(wrt::Symbol)
    wrt === :deltap || wrt === :deltae || throw(ArgumentError(
        "wrt must be :deltap (relative momentum (P-P0)/P0, the default) or " *
        ":deltae (TrackPad's stored sixth coordinate), got :$wrt"))
    return wrt
end

# Convert a momentum offset supplied at the interface into the stored sixth
# coordinate. `deltae_from_deltap` is defined below, next to `getchrom`.
@inline function _deltae_input(dp::Real, β0::Real, wrt::Symbol)
    _check_wrt(wrt)
    return wrt === :deltae ? dp : deltae_from_deltap(dp, β0)
end

function _reference6(::Type{T}, dp::Real, orb::AbstractVector, β0::Real,
                     wrt::Symbol=:deltap) where T
    if length(orb) != 6
        throw(ArgumentError("orb must have length 6"))
    end
    # `dp` is an interface momentum offset (δP unless `wrt=:deltae`); `orb` is
    # a coordinate vector already in the stored δE, so only `dp` is converted.
    dpeff = (dp == 0 && orb[6] != 0) ? T(orb[6]) : T(_deltae_input(dp, β0, wrt))
    return SVector{6,T}(T(orb[1]), T(orb[2]), T(orb[3]), T(orb[4]), T(orb[5]), dpeff)
end

function _beam_from_energy_mass(E0::Real, m0::Real)
    T = promote_type(typeof(E0), typeof(m0))
    return Beam(T(E0); mass = T(m0))
end

function _validate_refpts(refpts::AbstractVector{<:Integer}, n::Int)
    isempty(refpts) && return
    prev = 0
    for rp in refpts
        if rp < 1 || rp > n
            throw(ArgumentError("refpts entries must be in [1, $n]"))
        end
        if rp < prev
            throw(ArgumentError("refpts must be non-decreasing"))
        end
        prev = rp
    end
end

# Optics describe the conservative machine. Radiation damping makes the
# one-turn map non-symplectic and quantum excitation makes it random, so every
# public optics entry point runs on a copy of the lattice with each magnet's
# `rad` flag cleared; only tracking radiates. A lattice without radiating
# elements is returned as is.
_radiates(elem::AbstractElement) = _radiation_mode(elem) != 0
_radiates(elem::TimeVaryingElement) = _radiates(elem.base) || haskey(elem.updates, :rad)

# Which of the two it is depends on the type alone: Enzyme cannot differentiate a choice between
# an element and its copy.
_without_radiation(elem::E) where {E<:AbstractElement} =
    hasfield(E, :rad) ? _replace_element_fields(elem, (rad=0,)) : elem

function _without_radiation(elem::TimeVaryingElement)
    haskey(elem.updates, :rad) && throw(ArgumentError(
        "optics cannot clear a time-dependent `rad`; give the base element a static `rad`"))
    _radiates(elem.base) || return elem
    return TimeVaryingElement(_without_radiation(elem.base), elem.updates)
end

# Clearing `rad` keeps every element's concrete type, so the lattice keeps its
# type and the optics code calling this stays type-stable.
function _without_radiation(lat::Lattice{E}) where {E}
    any(_radiates, lat.elements) || return lat
    elements = Vector{E}(undef, length(lat.elements))        # see `_elements_at`
    for i in eachindex(lat.elements)
        elements[i] = _without_radiation(lat.elements[i])
    end
    return Lattice{E}(elements, lat.name, lat.periodic)
end

"""
    transfer_map(lat, beam; reference=zeros, h=1e-8)

Finite-difference estimate of the 6x6 map through an open line or periodic
ring, evaluated about `reference`. Like every optics function it ignores the
magnets' `rad` flags: the map is that of the radiation-free machine.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
f(k) = transfer_map(line(k), Beam(3e9))[1, 2]
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂M12/∂k1]
```
"""
function transfer_map(lat::Lattice, beam::Beam{T};
                      reference::SVector{6,T}=zero(SVector{6,T}),
                      h::T=T(1e-8)) where T
    lat = _without_radiation(lat)
    M = Matrix{T}(undef, 6, 6)
    for i in 1:6
        ei = _unit6(T, i)
        rp = linepass(lat, reference + h * ei, beam)
        rm = linepass(lat, reference - h * ei, beam)
        @inbounds M[:, i] = (rp - rm) / (2h)
    end
    return M
end

"""
    one_turn_map(lat, beam; reference=zeros, h=1e-8)

Finite-difference estimate of a periodic lattice's 6x6 one-turn Jacobian.
Use [`transfer_map`](@ref) for an open line.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = one_turn_map(fodo(k), Beam(3e9))[1, 2]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k
```
"""
function one_turn_map(lat::Lattice, beam::Beam{T}; kwargs...) where T
    _require_periodic(lat, "one_turn_map")
    return transfer_map(lat, beam; kwargs...)
end

function _twiss_from_2x2(M::AbstractMatrix{T}) where T
    tr = (M[1,1] + M[2,2]) / 2
    if abs(tr) >= one(T)
        throw(DomainError(tr, "Unstable 2x2 map: |trace/2| >= 1"))
    end

    mu = acos(clamp(tr, -one(T), one(T)))
    sinmu = sin(mu)

    if abs(sinmu) < sqrt(eps(T))
        throw(DomainError(sinmu, "Degenerate map: sin(mu) too small"))
    end

    beta = M[1,2] / sinmu
    alpha = (M[1,1] - M[2,2]) / (2sinmu)

    if beta <= zero(T)
        mu = T(2π) - mu
        sinmu = sin(mu)
        beta = M[1,2] / sinmu
        alpha = (M[1,1] - M[2,2]) / (2sinmu)
    end

    tune = mod(mu / T(2π), one(T))
    return beta, alpha, mu, tune
end

@inline function _propagate_twiss(beta::T, alpha::T, A::AbstractMatrix{T}) where T
    gamma = (one(T) + alpha^2) / beta
    beta2 = A[1,1]^2 * beta - 2A[1,1]*A[1,2]*alpha + A[1,2]^2 * gamma
    alpha2 = -A[1,1]*A[2,1]*beta + (A[1,1]*A[2,2] + A[1,2]*A[2,1])*alpha - A[1,2]*A[2,2]*gamma

    dmu = atan(A[1,2], A[1,1]*beta - A[1,2]*alpha)
    if dmu < zero(T)
        dmu += T(2π)
    end

    return beta2, alpha2, dmu
end

"""
    twissPropagate(tin, M; beta=1)

Propagate uncoupled optics through a 4x4 or 6x6 transfer map: the Twiss
functions by the diagonal 2x2 blocks, and the dispersion `D = (Dx, Dx', Dy, Dy')`
by

    D_out = M[1:4, 1:4] * D + beta * M[1:4, 6]

A map without a sixth column has no source of dispersion, so only the first term
is left.

The sixth column of a TrackPad map is the response to `δE = (E-E0)/(P0*c)`, and
with `beta = 1` the dispersion is the derivative with respect to `δE` as well.
`twiss`, `twissring` and `twissline` report it with respect to `δP` by default;
to propagate that one, pass the `beta` of the reference particle (`beam.beta`),
since `dδE/dδP = β`. For ultra-relativistic beams the two are the same.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
entrance = optics4DUC(5.0, 0.3, 4.0, -0.2)
f(k) = twissPropagate(entrance, transfer_map(line(k), Beam(3e9))).optics_x.beta
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂βx/∂k1]
```
"""
function twissPropagate(tin::optics4DUC{T}, M::AbstractMatrix{T}; beta::Real=one(T)) where T
    size(M, 1) >= 4 && size(M, 2) >= 4 || throw(ArgumentError("M must be at least 4x4"))
    bx2, ax2, dmx = _propagate_twiss(tin.optics_x.beta, tin.optics_x.alpha, @view M[1:2, 1:2])
    by2, ay2, dmy = _propagate_twiss(tin.optics_y.beta, tin.optics_y.alpha, @view M[3:4, 3:4])
    D = SVector{4,T}(tin.optics_x.eta, tin.optics_x.etap, tin.optics_y.eta, tin.optics_y.etap)
    D = SMatrix{4,4,T}(@view M[1:4, 1:4]) * D
    if size(M, 2) >= 6
        D += T(beta) * SVector{4,T}(M[1, 6], M[2, 6], M[3, 6], M[4, 6])
    end
    ox = optics2D(bx2, ax2, tin.optics_x.phase + dmx, D[1], D[2])
    oy = optics2D(by2, ay2, tin.optics_y.phase + dmy, D[3], D[4])
    return optics4DUC(ox, oy)
end

function twissPropagate(tin::optics4DUC, M::AbstractMatrix; beta::Real=1)
    T = promote_type(typeof(tin.optics_x.beta), eltype(M))
    tin_T = optics4DUC(
        optics2D(T(tin.optics_x.beta), T(tin.optics_x.alpha), T(tin.optics_x.phase), T(tin.optics_x.eta), T(tin.optics_x.etap)),
        optics2D(T(tin.optics_y.beta), T(tin.optics_y.alpha), T(tin.optics_y.phase), T(tin.optics_y.eta), T(tin.optics_y.etap)),
    )
    return twissPropagate(tin_T, Matrix{T}(M); beta=beta)
end

"""
    fastfindm66(lat, dp=0.0; E0=3e9, m0=M_ELECTRON, orb=zeros(6), h=3e-8,
                wrt=:deltap)

JuTrack-compatible finite-difference 6x6 map API. `h` is the full separation
between the positive and negative perturbations, matching JuTrack's `scaling`.
`E0` is the reference **total** energy in eV (JuTrack's `energy` is kinetic;
pass `E0 = K + m0` to match a JuTrack call).

`dp` is the relative momentum `δP = (P-P0)/P0` (the interface convention of
MAD-X, elegant and AT); pass `wrt=:deltae` to supply TrackPad's stored sixth
coordinate instead. `orb` is a coordinate vector and is always in the stored
`δE`. The returned matrix is the Jacobian in tracking coordinates, so its sixth
row and column refer to `δE` regardless of `wrt`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = fastfindm66(fodo(k), 1e-3)[1, 2]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k
```
"""
function fastfindm66(lat_in, dp::Real=0.0;
                     E0::Real=3.0e9,
                     m0::Real=M_ELECTRON,
                     orb::AbstractVector=zeros(6),
                     h::Real=3e-8,
                     wrt::Symbol=:deltap)
    lat = _as_lattice(lat_in)
    beam = _beam_from_energy_mass(E0, m0)
    T = typeof(beam.energy)
    ref = _reference6(T, dp, orb, beam.beta, wrt)
    return transfer_map(lat, beam; reference=ref, h=T(h) / 2)
end

"""
    findm66(lat, dp, order; E0=3e9, m0=M_ELECTRON, orb=zeros(6), h=3e-8)

JuTrack-compatible map API. `order > 0` (TPSA path) is deferred and falls back to finite-difference.

# Enzyme

Forward and reverse mode, as for [`fastfindm66`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = findm66(fodo(k), 1e-3, 0)[1, 2]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k
```
"""
function findm66(lat_in, dp::Real, order::Integer;
                 E0::Real=3.0e9,
                 m0::Real=M_ELECTRON,
                 orb::AbstractVector=zeros(6),
                 h::Real=3e-8,
                 wrt::Symbol=:deltap)
    if order != 0
        @warn "findm66: order > 0 TPSA map is deferred; using finite-difference fallback."
    end
    return fastfindm66(lat_in, dp; E0=E0, m0=m0, orb=orb, h=h, wrt=wrt)
end

"""
    fastfindm66_refpts(lat, dp, refpts; E0=3e9, m0=M_ELECTRON, orb=zeros(6), h=3e-8)

Return 6x6 segment maps at each reference point index. `h` is the full
positive-to-negative perturbation separation.

Each map is taken about the trajectory that starts at `orb` (and `dp`) at the
beginning of the lattice, so their product is the map of [`fastfindm66`](@ref).

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = fastfindm66_refpts(fodo(k), 0.0, [2, 4])[1, 2, 1]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k of the first segment
```
"""
function fastfindm66_refpts(lat_in, dp::Real, refpts::AbstractVector{<:Integer};
                            E0::Real=3.0e9,
                            m0::Real=M_ELECTRON,
                            orb::AbstractVector=zeros(6),
                            h::Real=3e-8,
                            wrt::Symbol=:deltap)
    # The magnets do not radiate in a map, and the reference follows the same magnets.
    lat = _without_radiation(_as_lattice(lat_in))
    _validate_refpts(refpts, length(lat))
    beam = _beam_from_energy_mass(E0, m0)
    T = typeof(beam.energy)
    ref = _reference6(T, dp, orb, beam.beta, wrt)

    maps = zeros(T, 6, 6, length(refpts))
    prev = 0
    for (i, rp) in enumerate(refpts)
        seg = prev == 0 ? lat.elements[1:rp] : lat.elements[prev+1:rp]
        seg_lat = Lattice(seg)
        maps[:, :, i] = transfer_map(seg_lat, beam; reference=ref, h=T(h) / 2)
        ref = linepass(seg_lat, ref, beam)
        prev = rp
    end
    return maps
end

"""
    findm66_refpts(lat, dp, order, refpts; E0=3e9, m0=M_ELECTRON, orb=zeros(6), h=3e-8)

JuTrack-compatible map-at-refpts API. `order > 0` TPSA path is deferred.

# Enzyme

Forward and reverse mode, as for [`fastfindm66_refpts`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = findm66_refpts(fodo(k), 0.0, 0, [2, 4])[1, 2, 2]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂M12/∂k of the second segment
```
"""
function findm66_refpts(lat_in, dp::Real, order::Integer, refpts::AbstractVector{<:Integer};
                        E0::Real=3.0e9,
                        m0::Real=M_ELECTRON,
                        orb::AbstractVector=zeros(6),
                        h::Real=3e-8,
                        wrt::Symbol=:deltap)
    if order != 0
        @warn "findm66_refpts: order > 0 TPSA map is deferred; using finite-difference fallback."
    end
    return fastfindm66_refpts(lat_in, dp, refpts; E0=E0, m0=m0, orb=orb, h=h, wrt=wrt)
end

@inline function _tune_from_map(M::AbstractMatrix{T}) where T
    M44 = @view M[1:4, 1:4]
    cos_mu_x = (M44[1,1] + M44[2,2]) / 2
    cos_mu_y = (M44[3,3] + M44[4,4]) / 2
    sin_mu_x = sign(M44[1,2]) * sqrt(abs(-M44[1,2] * M44[2,1] - (M44[1,1] - M44[2,2])^2 / 4))
    sin_mu_y = sign(M44[3,4]) * sqrt(abs(-M44[3,4] * M44[4,3] - (M44[3,3] - M44[4,4])^2 / 4))
    qx = mod(atan(sin_mu_x, cos_mu_x) / T(2π), one(T))
    qy = mod(atan(sin_mu_y, cos_mu_y) / T(2π), one(T))
    return qx, qy
end

"""
    gettune(lat, beam; reference=zeros, h=3e-8)

Return `(Qx, Qy)` from the uncoupled blocks of the one-turn map.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = gettune(fodo(k), Beam(3e9))[1]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂Qx/∂k
```
"""
function gettune(lat::Lattice, beam::Beam{T};
                 reference::SVector{6,T}=zero(SVector{6,T}),
                 h::T=T(3e-8)) where T
    _require_periodic(lat, "gettune")
    return _tune_from_map(transfer_map(lat, beam; reference=reference, h=h / 2))
end

function _unwrap_tune_delta(q1::T, q0::T) where T
    dq = q1 - q0
    if dq > 0.5
        dq -= one(T)
    elseif dq < -0.5
        dq += one(T)
    end
    return dq
end

"""
    deltap_from_deltae(δE, β0) -> δP

Exact conversion from TrackPad's stored sixth coordinate `δE = (E - E0)/(P0*c)`
to the relative momentum `δP = (P - P0)/P0`, from

    (1 + δP)^2 = 1 + 2δE/β0 + δE^2.

Written in rationalized form, so it avoids the cancellation of
`sqrt(1 + small) - 1` and stays accurate to full precision at
finite-difference-sized arguments (1e-8 and below). To first order
`δE = β0 δP`; the relation is *not* linear away from the reference energy.
See also [`deltae_from_deltap`](@ref).

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
f(d) = deltap_from_deltae(d[1], 0.9)
gradient(set_runtime_activity(Reverse), f, [1e-3])[1]      # [∂δP/∂δE]
```
"""
@inline function deltap_from_deltae(δE::Real, β0::Real)
    t = δE * (2 / β0 + δE)                      # (1 + δP)^2 - 1
    return t / (sqrt(one(t) + t) + one(t))
end

"""
    deltae_from_deltap(δP, β0) -> δE

Exact inverse of [`deltap_from_deltae`](@ref): the stored sixth coordinate for a
relative momentum offset `δP`, also in cancellation-free form. This is the
conversion applied to every `dp`/`dpp` argument of the optics functions before
tracking, so that the interface speaks `δP` while the state vector stores `δE`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
f(d) = deltae_from_deltap(d[1], 0.9)
gradient(set_runtime_activity(Reverse), f, [1e-3])[1]      # [∂δE/∂δP]
```
"""
@inline function deltae_from_deltap(δP::Real, β0::Real)
    t = δP * (2 + δP)                           # (1 + δP)^2 - 1
    bi = inv(β0)
    return t / (sqrt(bi * bi + t) + bi)
end

# dδE/dδP at the point whose stored coordinate is δE. This is the local β
# there (β0 at the reference energy), and is the factor that converts any
# first derivative with respect to δE into one with respect to δP.
@inline function _beta_at_deltae(δE::Real, β0::Real)
    δP = deltap_from_deltae(δE, β0)
    return (one(δP) + δP) / (inv(β0) + δE)
end

# Factor from a dispersion with respect to δE, the variable of the maps, to one
# with respect to the interface variable `wrt`, at the stored coordinate δE.
@inline _dispersion_scale(δE::Real, β0::Real, wrt::Symbol) =
    _check_wrt(wrt) === :deltap ? _beta_at_deltae(δE, β0) : one(δE)

# The same for a line entered on the axis at the interface offset `dp`.
function _line_dispersion_scale(dp::Real, E0::Real, m0::Real, wrt::Symbol)
    β0 = _beam_from_energy_mass(E0, m0).beta
    return _dispersion_scale(_deltae_input(dp, β0, wrt), β0, wrt)
end

# ── Optics building blocks, dispatched on the map method ──────────────────────
# `:tpsa` (default) uses Taylor maps through PolySeries CTPS coordinates and is
# implemented in src/tpsa_polyseries.jl; `:fd` uses finite differences of
# tracking (implemented here).

@inline function _check_optics_method(method::Symbol)
    method === :fd || method === :tpsa || throw(ArgumentError(
        "method must be :tpsa (Taylor map through PolySeries, the default) or " *
        ":fd (finite differences of tracking), got :$method"))
    return method
end

# 4-D closed orbit at stored momentum δE, seeded by x0.
_closed_orbit_4d(lat::Lattice, beam::Beam{T}, δE::T, x0::SVector{4,T}, ::Val{:fd}) where T =
    find_closed_orbit_4d(lat, beam; dp=δE, wrt=:deltae, x0=x0)

# One-turn Jacobian about the coordinate vector `ref` (stored coordinates).
_one_turn_jacobian(lat::Lattice, beam::Beam{T}, ref::SVector{6,T}, h::T, ::Val{:fd}) where T =
    transfer_map(lat, beam; reference=ref, h=h / 2)

# Per-element Jacobians along the trajectory starting at `ref`.
_optics_jacobians(lat::Lattice, beam::Beam{T}, ref::SVector{6,T}, h::T, ::Val{:fd}) where T =
    _element_jacobians(lat, beam, ref, h)

# The `Val{:tpsa}` methods of these primitives, and `_getchrom_tpsa`, live in
# src/tpsa_polyseries.jl.

"""
Tunes of the ring at stored momentum `δE`, about the off-momentum closed orbit
seeded by `reference[1:4]` with `z = reference[5]`. Returns `(qx, qy), ref`.
"""
function _closed_orbit_tunes(lat::Lattice, beam::Beam{T}, δE::T,
                             reference::SVector{6,T}, h::T, method::Val) where T
    M, ref = _closed_orbit_jacobian(lat, beam, δE, reference, h, method)
    return _tune_from_map(M), ref
end

# Closed orbit at δE (seeded by `reference`, which also supplies z) together
# with the one-turn Jacobian about it. The Taylor-map version (tpsa_polyseries.jl)
# gets the Jacobian for free from the last Newton iteration.
function _closed_orbit_jacobian(lat::Lattice, beam::Beam{T}, δE::T,
                                reference::SVector{6,T}, h::T, method::Val{:fd}) where T
    co = _closed_orbit_4d(lat, beam, δE,
                          SVector{4,T}(reference[1], reference[2], reference[3], reference[4]),
                          method)
    ref = SVector{6,T}(co[1], co[2], co[3], co[4], reference[5], δE)
    return _one_turn_jacobian(lat, beam, ref, h, method), ref
end

# Seed for the closed orbit at a nearby momentum: the linear dispersion of the
# one-turn Jacobian `M` about `ref` extrapolated by ΔδE. Saves one Newton
# iteration (one Taylor-map turn) per off-momentum evaluation.
function _dispersion_seed(M::AbstractMatrix{T}, ref::SVector{6,T}, ΔδE::T) where T
    D = _periodic_dispersion(M)
    return SVector{6,T}(ref[1] + D[1] * ΔδE, ref[2] + D[2] * ΔδE,
                        ref[3] + D[3] * ΔδE, ref[4] + D[4] * ΔδE, ref[5], ref[6] + ΔδE)
end

# Local β and γ at stored momentum δE (β0, γ0 at the reference).
function _local_beta_gamma(beam::Beam{T}, δE::T) where T
    E = beam.energy + δE * p0c(beam)
    pc = sqrt(max(E * E - beam.mass * beam.mass, zero(T)))
    return pc / E, E / beam.mass
end

"""
    getchrom(lat, beam; dp=0, reference=zeros, method=:tpsa, wrt=:deltap,
             h=3e-8, dpp=1e-8, centered=false) -> (ξx, ξy)

Chromaticity of a periodic lattice, `ξ = dQ/dδP`, measured about the
off-momentum closed orbit at each momentum. This is the only meaningful
definition for a ring: on the closed orbit every sextupole sits at `x = D·δP`
and acts as a quadrupole of gradient `k2·D·δP`, which *is* the sextupole
chromaticity correction. A trajectory launched on-axis instead (JuTrack's
convention) samples that feed-down along a betatron-oscillating path and is off
by a few percent of the sextupole contribution; TrackPad does not offer it.
An open line has no closed orbit and no chromaticity; `getchrom` requires
`periodic=true`.

`wrt` selects the variable the tune is differentiated with respect to, and is
also the variable `dp` (evaluation point) and `dpp` (step) are expressed in:

  * `:deltap` (default) — `δP = (P-P0)/P0`, the definition MAD-X, elegant and
    AT use;
  * `:deltae` — TrackPad's stored sixth coordinate `δE = (E-E0)/(P0*c)`.

Offsets are converted exactly through `(1+δP)^2 = 1 + 2δE/β0 + δE^2`.

`method` selects how the tunes are obtained:

  * `:tpsa` (default) — the derivative is read off an order-2 Taylor map about
    the exact closed orbit: `ξ = ∂Q/∂δ + Σ_k D_k ∂Q/∂x_k` with no
    finite-difference step at all (agreement with PTC to 1e-6 relative on the
    reference ring of the test suite). `dpp`, `h` and `centered` are unused.
  * `:fd` — finite differences of tracking: a 4-D Newton closed-orbit solve
    and a finite-difference Jacobian (`h`) at `dp` and `dp + dpp`
    (`centered=true`: at `dp ± dpp`). The forward difference has error
    ≈ (truncation ∝ `dpp`) + (roundoff ≈ 2e-15/`dpp`) and `dpp = 1e-8` sits at
    that optimum (~7 correct digits); `centered=true` has error ≈ `dpp²` +
    1e-15/`dpp`, optimum near `dpp = 1e-6`. About 3× faster than `:tpsa` and
    the only method for elements without a series map (`LBend`).

`reference` is a tracking coordinate vector (its sixth entry is the stored
`δE`); its transverse part seeds the closed-orbit search and `reference[5]`
sets `z`. A lattice with no stable off-momentum closed orbit throws (pass
`strict=false` to [`find_closed_orbit_4d`](@ref) directly if you need the last
iterate).

See also [`periodic_twiss`](@ref), which returns the chromaticity together with
the dispersion and momentum compaction, and [`gettune`](@ref).

# Enzyme

Forward and reverse mode, with both methods. The derivative includes the change of the closed orbit:

```julia
using Enzyme
cell(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Sextupole(0.1, k[2]), SBend(1.0, 0.1),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(k) = getchrom(cell(k), Beam(3e9))[1]
gradient(set_runtime_activity(Reverse), f, [1.4, 5.0])[1]      # [∂ξx/∂k1, ∂ξx/∂k2]
```
"""
function getchrom(lat::Lattice, beam::Beam{T};
                  dp::T=zero(T),
                  reference::SVector{6,T}=zero(SVector{6,T}),
                  h::T=T(3e-8),
                  dpp::T=T(1e-8),
                  centered::Bool=false,
                  wrt::Symbol=:deltap,
                  method::Symbol=:tpsa) where T
    _require_periodic(lat, "getchrom")
    lat = _without_radiation(lat)
    dpp > zero(T) || throw(ArgumentError("dpp must be positive"))
    _check_wrt(wrt)
    _check_optics_method(method)
    if method === :tpsa
        return _getchrom_tpsa(lat, beam, Val(:tpsa); dp=dp, reference=reference, wrt=wrt)
    end

    # `dp` and `dpp` are offsets and steps in the variable being differentiated;
    # tracking always needs the stored coordinate δE.
    to_deltae(x::T) = wrt === :deltae ? x : T(deltae_from_deltap(x, beam.beta))

    # Chromaticity is a property of the ring: the tune is measured about the
    # off-momentum closed orbit at each momentum, never about a trajectory
    # launched on-axis (which samples the sextupole feed-down along a
    # betatron-oscillating path and is off by a few percent of it).
    tune_at(momentum::T) = _closed_orbit_tunes(lat, beam, momentum, reference, h, Val(:fd))[1]

    if centered
        qminus = tune_at(to_deltae(dp - dpp))
        qplus = tune_at(to_deltae(dp + dpp))
        return (
            _unwrap_tune_delta(qplus[1], qminus[1]) / (2dpp),
            _unwrap_tune_delta(qplus[2], qminus[2]) / (2dpp),
        )
    end

    q0 = tune_at(to_deltae(dp))
    q1 = tune_at(to_deltae(dp + dpp))
    return (
        _unwrap_tune_delta(q1[1], q0[1]) / dpp,
        _unwrap_tune_delta(q1[2], q0[2]) / dpp,
    )
end

function _numerical_jacobian(f::Function, x::Vector{T}; h::T=T(1e-6)) where T
    n = length(x)
    y0 = f(x)
    J = Matrix{T}(undef, n, n)
    for j in 1:n
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[j] += h
        x_minus[j] -= h
        y_plus = f(x_plus)
        y_minus = f(x_minus)
        @inbounds J[:, j] = (y_plus .- y_minus) ./ (2h)
    end
    return J, y0
end

# `A \ b` for the 4-D and the 6-D orbit, with fixed sizes for Enzyme.
_newton_step(A, b) = length(b) == 4 ? _newton_step(A, b, Val(4)) : _newton_step(A, b, Val(6))
_newton_step(A, b, ::Val{N}) where N =
    Vector(SMatrix{N,N,eltype(A)}(A) \ SVector{N,eltype(b)}(b))

"""
    _newton_closed_orbit(f, x0, tol, maxiter, h, reg, strict, label) -> Vector

Newton iteration on the fixed-point residual `f(x) - x` with finite-difference
Jacobians. Returns the converged iterate.

The final iterate is always re-tested: the loop updates `x` after evaluating
the residual, so the value returned when the iteration limit is reached had
never been checked. A non-converged result is an error rather than a silently
returned vector, because an unconverged "orbit" (a ring with no fixed point
returns whatever the last Newton step produced, often metres off) is
indistinguishable downstream from a real closed orbit.
"""
function _newton_closed_orbit(f::Function, x0::Vector{T}, tol::T, maxiter::Int,
                              h::T, reg::T, strict::Bool,
                              label::AbstractString) where T
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive"))
    tol > zero(T) || throw(ArgumentError("tol must be positive"))
    x = copy(x0)
    eye = Matrix{T}(I, length(x), length(x))
    # The Newton step carries the change of the orbit with the parameters, so a derivative
    # takes one more from the converged orbit, also when `x0` closes already.
    done = !_within_autodiff()

    for _ in 1:maxiter
        J, x_out = _numerical_jacobian(f, x; h=h)
        Δ = x_out .- x
        residual = norm(Δ)
        if residual < tol
            done && return x
            done = true
        end
        Δx = _newton_step(eye - J + reg * eye, Δ)
        all(isfinite, Δx) || break
        x .+= Δx
    end

    residual = norm(f(x) .- x)
    residual < tol && return x

    message = "$label did not converge: |x_out - x| = $residual after " *
              "$maxiter iterations (tol = $tol). The lattice may have no " *
              "closed orbit, or the search needs a different starting point, " *
              "a larger maxiter, or a looser tol. Pass strict=false to accept " *
              "the last iterate."
    strict && error(message)
    @warn message
    return x
end

"""
    find_closed_orbit_6d(lat, beam; x0=zeros, tol=1e-10, maxiter=20, h=1e-6,
                         reg=1e-12, strict=true)

Find a 6-D closed orbit using Newton iterations with finite-difference Jacobians.
Radiation is ignored (magnets' `rad` flags are cleared), so this is the orbit of
the conservative machine, without the synchronous-phase shift that restores the
radiated energy; track a radiating lattice to equilibrium to find that one.

Throws when the iteration does not reach `tol`; pass `strict=false` to warn and
return the last iterate instead.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
ring(p) = Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0), Corrector(0.0, p[1], 0.0), SBend(1.0, 0.1),
                                  RFCavity(0.0, 1e6, 5e8; energy=3e9, charge=-1.0),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(p) = find_closed_orbit_6d(ring(p), Beam(3e9))[1]
gradient(set_runtime_activity(Reverse), f, [1e-4])[1]      # [∂x/∂kick]
```
"""
function find_closed_orbit_6d(lat::Lattice, beam::Beam{T};
                              x0::SVector{6,T}=zero(SVector{6,T}),
                              tol::T=T(1e-10),
                              maxiter::Int=20,
                              h::T=T(1e-6),
                              reg::T=T(1e-12),
                              strict::Bool=true) where T
    _require_periodic(lat, "find_closed_orbit_6d")
    lat = _without_radiation(lat)

    f(θ::Vector{T}) = collect(linepass(lat, SVector{6,T}(θ...), beam))

    x = _newton_closed_orbit(f, collect(x0), tol, maxiter, h, reg, strict,
                             "find_closed_orbit_6d")
    return SVector{6,T}(x...)
end

"""
    find_closed_orbit_4d(lat, beam; dp=0, x0=zeros, tol=1e-10, maxiter=20,
                         h=1e-6, reg=1e-12, strict=true, wrt=:deltap)

Find a 4-D closed orbit `(x, px, y, py)` at the fixed momentum offset `dp`.
`dp` is the relative momentum `δP = (P-P0)/P0` by default, matching the
interface convention of MAD-X, elegant and AT; pass `wrt=:deltae` to give it in
TrackPad's stored sixth coordinate instead. The returned orbit is transverse
only, so it carries no convention.

Throws when the iteration does not reach `tol`; pass `strict=false` to warn and
return the last iterate instead.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
ring(p) = Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0), Corrector(0.0, p[1], 0.0),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(p) = find_closed_orbit_4d(ring(p), Beam(3e9))[1]
gradient(set_runtime_activity(Reverse), f, [1e-4])[1]      # [∂x/∂kick]
```
"""
function find_closed_orbit_4d(lat::Lattice, beam::Beam{T};
                              dp::T=zero(T),
                              x0::SVector{4,T}=zero(SVector{4,T}),
                              tol::T=T(1e-10),
                              maxiter::Int=20,
                              h::T=T(1e-6),
                              reg::T=T(1e-12),
                              strict::Bool=true,
                              wrt::Symbol=:deltap) where T
    _require_periodic(lat, "find_closed_orbit_4d")
    lat = _without_radiation(lat)
    δE = T(_deltae_input(dp, beam.beta, wrt))

    function f(θ::Vector{T})
        rin = SVector{6,T}(θ[1], θ[2], θ[3], θ[4], zero(T), δE)
        rout = linepass(lat, rin, beam)
        return T[rout[1], rout[2], rout[3], rout[4]]
    end

    x = _newton_closed_orbit(f, collect(x0), tol, maxiter, h, reg, strict,
                             "find_closed_orbit_4d")
    return SVector{4,T}(x...)
end

function _element_jacobian(elem::AbstractElement, r0::SVector{6,T}, β_inv::T, h::T) where T
    J = Matrix{T}(undef, 6, 6)
    for i in 1:6
        ei = _unit6(T, i)
        rp = pass!(elem, r0 + h * ei, β_inv)
        rm = pass!(elem, r0 - h * ei, β_inv)
        @inbounds J[:, i] = (rp - rm) / (2h)
    end
    return J
end

function _element_jacobians(lat::Lattice, beam::Beam{T},
                            reference::SVector{6,T}, h::T) where T
    n = length(lat)
    β_inv = beti(beam)
    s = zeros(T, n + 1)
    jacobians = Vector{Matrix{T}}(undef, n)
    r = reference
    # Optics are evaluated at the same (time, turn) = (0, 0) that `linepass`
    # uses by default; time-varying elements are resolved here so that a
    # lattice containing `timed(...)` elements works in the Twiss/dispersion
    # functions exactly as it does in tracking.
    ctx = TimeContext(zero(T))
    for (i, elem_raw) in enumerate(lat.elements)
        elem = _resolve_for_time(elem_raw, ctx)
        s[i + 1] = s[i] + T(get_length(elem))
        jacobians[i] = _element_jacobian(elem, r, β_inv, h)
        r = pass!(elem, r, β_inv)
    end
    # `pass!` of an `AbstractElement` has no known type; the result needs one for Enzyme.
    return s, jacobians, SVector{6,T}(r)::SVector{6,T}
end

"""
    twiss(lat, beam; entrance=nothing, reference=zeros, method=:tpsa, wrt=:deltap,
          slices=1, max_step=nothing, sample_integrator_steps=false,
          second_order=false, radiation_integrals=false, detuning=false,
          detuning_actions=(1e-8, 2e-8, 3e-8, 4e-8), detuning_turns=1024,
          h=1e-8, dpp=1e-6, dpp2=1e-4) -> TwissResult

Uncoupled optics of a lattice as a [`TwissResult`](@ref).

Without `entrance` the lattice must be periodic (`Lattice(...; periodic=true)`)
and the result is the periodic solution of the ring, evaluated about its closed
orbit: Twiss functions, dispersion, momentum compaction and slip factor,
chromaticity, and optionally the second-order chromaticity, the radiation
integrals and the amplitude-dependent tune shift. Every momentum derivative is
taken about the off-momentum closed orbit, so sextupole feed-down is included.
The optics are those of the radiation-free machine: magnets' `rad` flags are
ignored here, as in every optics function, and act only in tracking.

With `entrance` the supplied optics are propagated once through `lat` (open
line or a single pass through a ring) from the coordinate `reference`.
`entrance` is either an [`optics4DUC`](@ref) — `beta`, `alpha`, `phase` of
both planes and the horizontal dispersion `eta`, `etap` (in the `wrt`
convention) — or another `TwissResult`, whose exit values (β, α, phase,
dispersion) become the entrance, so that consecutive lines chain. The
ring-only fields of the result are `nothing`, and `second_order` and
`detuning` are errors.

Sampling — the arrays are returned at every boundary of the sampled lattice:

- `slices=n`: split every element of finite length (drifts, thick multipoles,
  bends) into at least `n` pieces. A cheap way to get smooth curves inside
  thick elements for plotting without touching the lattice.
- `max_step=Δs`: split them into pieces no longer than `Δs` (uniform sampling
  in `s`).
- `sample_integrator_steps=true`: one piece per configured integration step.

The three combine (the largest count wins), and none of them replaces a
configured integrator by fewer, larger steps: a bend with `num_int_steps=10`
split into 4 slices still integrates in 10 steps. Entrance pole-face, fringe,
offset and rotation maps sit on the first piece, their exit counterparts on
the last ([`refine_lattice`](@ref) exposes the sampled lattice itself).

Other keywords:

- `reference`: 6-vector in the stored coordinates. For a ring its transverse
  part seeds the closed-orbit search and its sixth component is the momentum
  (stored `δE`) at which the optics are evaluated; for a line it is the launch
  coordinate.
- `method`: `:tpsa` (default; Taylor maps through PolySeries) or `:fd`
  (finite differences of tracking). `:tpsa` has no step parameters and no
  noise floor — the closed orbit, Jacobians, chromaticities and detuning are
  exact derivatives of the truncated maps; `:fd` reproduces it to the
  finite-difference truncation (tunes 1e-12, ξ ~1e-6 absolute, ξ₂ ~1e-3) and
  is 1.5–4× faster for the linear and chromatic quantities but 5–20× slower
  for the detuning, which it obtains by tracking. `:fd` is the only method
  for lattices with elements that have no series map (`LBend`). Series orders
  are the minimum each quantity needs: 1 for the closed orbit and Jacobians, 2
  for the chromaticity, 3 for the detuning.
- `wrt`: `:deltap` (default) reports every momentum derivative — dispersion,
  chromaticities, `alphac`, `slip` — with respect to `δP = (P − P0)/P0`;
  `:deltae` reports them with respect to the stored `δE = (E − E0)/(P0 c)`.
  An `optics4DUC` entrance dispersion is read in the same convention.
- `second_order=true`: also fill `chrom2x`, `chrom2y`, the `δP²` Taylor
  coefficients of the tune, i.e. `½ d²Q/dδP²` (three-point stencil, `dpp2`).
- `radiation_integrals=true`: also fill `radiation = (I1, I2, I3, I4, I5)`,
  integrated over the bend bodies with the dispersion of the result. Each
  bend is sliced internally (64 slices or its integration-step count) and
  integrated with composite Simpson, independently of the output sampling;
  `I4` omits the pole-face contribution of dipole edges.
- `detuning=true`: also fill `detuning`, the 2×2 matrix `∂Q_i/∂J_j` of the
  amplitude-dependent tune shift. With `method=:fd` it is obtained from
  `detuning_turns` turns of tracking at the actions `detuning_actions`
  (m·rad) and a NAFF tune estimate; with `method=:tpsa` from the order-3
  one-turn map.
- `h`: finite-difference step for the Jacobians (`method=:fd` only);
  `dpp`: momentum step for the first-order chromaticity (`method=:fd` only);
  `dpp2`: step of the second-order chromaticity stencil (both methods). Steps
  are in the `wrt` variable.

[`periodic_twiss`](@ref) and [`transport_twiss`](@ref) are the same function
with the two use cases spelled out.

See also [`getchrom`](@ref), [`transition_gamma`](@ref).

# Enzyme

Forward and reverse mode, with both methods, `entrance`, `second_order` and `detuning`. The derivative includes
the change of the closed orbit. `slices`, `max_step`, `sample_integrator_steps` and
`radiation_integrals` are an error inside a derivative, and so is reading a result that was not
requested or that a line does not have.

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
function f(k)
    tw = twiss(fodo(k), Beam(3e9))
    return (tw.tunex - 0.2)^2 + (tw.tuney - 0.2)^2
end
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # for matching the tunes
```

The first call compiles for about a minute, with `method=:fd` for half of that. The guide has more
under "Derivatives with respect to lattice parameters".
"""
function twiss(lat::Lattice, beam::Beam{T};
               entrance::Union{Nothing,optics4DUC,TwissResult}=nothing,
               reference::SVector{6,T}=zero(SVector{6,T}),
               h::T=T(1e-8),
               slices::Int=1,
               max_step::Union{Nothing,Real}=nothing,
               sample_integrator_steps::Bool=false,
               dpp::T=T(1e-6),
               dpp2::T=T(1e-4),
               second_order::Bool=false,
               radiation_integrals::Bool=false,
               detuning::Bool=false,
               detuning_actions=(1.0e-8, 2.0e-8, 3.0e-8, 4.0e-8),
               detuning_turns::Int=1024,
               wrt::Symbol=:deltap,
               method::Symbol=:tpsa) where T
    periodic = entrance === nothing
    if periodic
        lat.periodic || throw(ArgumentError(
            "twiss: the lattice is an open line; pass `entrance` (an optics4DUC or a " *
            "TwissResult) to propagate optics through it, or construct it with " *
            "`periodic=true` for the periodic solution"))
    else
        second_order && throw(ArgumentError("twiss: second_order chromaticity needs a periodic lattice, not an entrance"))
        detuning && throw(ArgumentError("twiss: amplitude detuning needs a periodic lattice, not an entrance"))
    end
    _check_wrt(wrt)
    _check_optics_method(method)
    slices >= 1 || throw(ArgumentError("slices must be at least 1"))
    lat = _without_radiation(lat)
    mth = Val(method)
    β0 = beam.beta
    δE = reference[6]
    scale = T(_dispersion_scale(δE, β0, wrt))

    resampled = sample_integrator_steps || max_step !== nothing || slices > 1
    if _within_autodiff() && (resampled || radiation_integrals)
        # The pieces of a magnet are values too large for Enzyme's type analysis.
        throw(ArgumentError("twiss: `slices`, `max_step`, `sample_integrator_steps` and " *
            "`radiation_integrals` split the magnets, which Enzyme cannot differentiate"))
    end
    sampled_lat = if !_within_autodiff() && resampled
        refine_lattice(lat; sample_integrator_steps, max_step, slices)
    else
        lat
    end
    n = length(sampled_lat)

    ref = SVector{6,T}(reference[1], reference[2], reference[3], reference[4], reference[5], δE)
    if periodic
        # Everything is evaluated about the closed orbit at this momentum; the
        # transverse part of `reference` only seeds the search. The per-element
        # Jacobian pass also returns the orbit after one turn, so when `reference`
        # already closes (a ring without orbit errors, or an orbit found earlier)
        # no separate Newton solve is run; the closed-orbit solve is on `lat`, so
        # the shortcut applies only when the optics are not resampled. A derivative
        # needs the solve: it carries the change of the orbit with the parameters.
        s, Jlist, rend = _optics_jacobians(sampled_lat, beam, ref, h, mth)
        if _within_autodiff() || sampled_lat !== lat || maximum(abs(rend[i] - ref[i]) for i in 1:4) >= T(1e-13)
            _, ref = _closed_orbit_jacobian(lat, beam, δE, reference, h, mth)
            s, Jlist, _ = _optics_jacobians(sampled_lat, beam, ref, h, mth)
        end
    else
        s, Jlist, _ = _optics_jacobians(sampled_lat, beam, ref, h, mth)
    end

    M = Matrix{T}(I, 6, 6)
    for J in Jlist
        M = J * M
    end

    # ── entrance values ──
    DE = Matrix{T}(undef, 4, n + 1)          # dispersion as the stored-δE response
    betax = zeros(T, n + 1); alphax = zeros(T, n + 1)
    betay = zeros(T, n + 1); alphay = zeros(T, n + 1)
    mux = zeros(T, n + 1); muy = zeros(T, n + 1)
    if periodic
        betax[1], alphax[1], _, _ = _twiss_from_2x2(@view M[1:2, 1:2])
        betay[1], alphay[1], _, _ = _twiss_from_2x2(@view M[3:4, 3:4])
        DE[:, 1] .= _periodic_dispersion(M)
    elseif entrance isa optics4DUC
        betax[1] = T(entrance.optics_x.beta); alphax[1] = T(entrance.optics_x.alpha)
        betay[1] = T(entrance.optics_y.beta); alphay[1] = T(entrance.optics_y.alpha)
        mux[1] = T(entrance.optics_x.phase);  muy[1] = T(entrance.optics_y.phase)
        DE[:, 1] .= (T(entrance.optics_x.eta) / scale, T(entrance.optics_x.etap) / scale,
                     T(entrance.optics_y.eta) / scale, T(entrance.optics_y.etap) / scale)
    else
        e = entrance::TwissResult
        betax[1] = T(e.betax[end]); alphax[1] = T(e.alphax[end])
        betay[1] = T(e.betay[end]); alphay[1] = T(e.alphay[end])
        mux[1] = T(e.mux[end]);     muy[1] = T(e.muy[end])
        DE[:, 1] .= (T(e.dx[end]) / scale, T(e.dpx[end]) / scale,
                     T(e.dy[end]) / scale, T(e.dpy[end]) / scale)
    end

    # ── propagation ──
    for i in 1:n
        J = Jlist[i]
        betax[i+1], alphax[i+1], dmx = _propagate_twiss(betax[i], alphax[i], @view J[1:2, 1:2])
        betay[i+1], alphay[i+1], dmy = _propagate_twiss(betay[i], alphay[i], @view J[3:4, 3:4])
        mux[i+1] = mux[i] + dmx
        muy[i+1] = muy[i] + dmy
        DE[:, i + 1] .= @view(J[1:4, 1:4]) * @view(DE[:, i]) .+ @view(J[1:4, 6])
    end
    dx  = DE[1, :] .* scale; dpx = DE[2, :] .* scale
    dy  = DE[3, :] .* scale; dpy = DE[4, :] .* scale
    C0 = s[end]

    rad = if !_within_autodiff() && radiation_integrals
        _as_vector(T, _radiation_integrals(sampled_lat, beam, ref, h, mth, betax, alphax, DE, scale))
    else
        T[]
    end

    if !periodic
        return TwissResult{T}(false, method, s, betax, alphax, betay, alphay, mux, muy,
                              (mux[end] - mux[1]) / T(2π), (muy[end] - muy[1]) / T(2π),
                              dx, dpx, dy, dpy, C0,
                              T[], T[], rad, T[])
    end

    qx, qy = _tune_from_map(M)

    # ── momentum compaction ──
    # Along the off-momentum closed orbit Δz per turn = M56 δE + Σ M5k D_k δE,
    # and with z = s/β0 − ct this equals −(C/β) η δP, δP = δE/β. Hence
    # η = −(β²/C) dΔz/dδE and αc = η + 1/γ².  (Verified against the path length
    # of the closed orbit and ∮D/ρ ds on a β0 = 0.875 ring.)
    βl, γl = _local_beta_gamma(beam, δE)
    dz_dδE = M[5, 6] + dot(@view(M[5, 1:4]), @view(DE[:, 1]))
    slip = -(βl * βl / C0) * dz_dδE
    alphac = slip + one(T) / (γl * γl)

    # ── chromaticity ──
    dp_wrt = wrt === :deltae ? δE : T(deltap_from_deltae(δE, β0))
    chromx, chromy = getchrom(lat, beam; dp=dp_wrt, reference=ref, h=h, dpp=dpp,
                              centered=true, wrt=wrt, method=method)
    # (the on-momentum tune must come from `lat` itself, like the ±dpp2 ones;
    # a resampled lattice integrates slightly differently)
    chrom2 = second_order ?
        _as_vector(T, _second_order_chromaticity(lat, beam, ref, h, dpp2, wrt, mth;
                                                 M0=(sampled_lat === lat ? M : nothing))) : T[]

    det = detuning ?
        _as_vector(T, _amplitude_detuning(lat, beam, ref, betax[1], alphax[1], betay[1], alphay[1],
                                          qx, qy, detuning_actions, detuning_turns, mth)) : T[]

    return TwissResult{T}(true, method, s, betax, alphax, betay, alphay, mux, muy, qx, qy,
                          dx, dpx, dy, dpy, C0, T[alphac, slip, chromx, chromy],
                          chrom2, rad, det)
end

"""
    periodic_twiss(lat, beam; kwargs...) -> TwissResult

The periodic optics of a ring: [`twiss`](@ref) without an `entrance`. The
lattice must be periodic.

# Enzyme

Forward and reverse mode, with the limits of [`twiss`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = periodic_twiss(fodo(k), Beam(3e9)).betax[1]
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂βx/∂k
```
"""
function periodic_twiss(lat::Lattice, beam::Beam; kwargs...)
    _require_periodic(lat, "periodic_twiss")
    return twiss(lat, beam; kwargs...)
end

"""
    transport_twiss(lat, beam, entrance; kwargs...) -> TwissResult

Optics propagated from `entrance` (an [`optics4DUC`](@ref) or a
[`TwissResult`](@ref) to continue from) through `lat`: [`twiss`](@ref) with
that `entrance`. Valid for an open line and for a single pass through a ring.

# Enzyme

Forward and reverse mode, also with respect to `entrance`, with the limits of [`twiss`](@ref):

```julia
using Enzyme
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
f(p) = transport_twiss(line(p), Beam(3e9), optics4DUC(p[2], 0.3, 4.0, -0.2)).betax[end]
gradient(set_runtime_activity(Reverse), f, [1.2, 5.0])[1]      # [∂βx/∂k1, ∂βx/∂βx(0)]
```
"""
transport_twiss(lat::Lattice, beam::Beam, entrance::Union{optics4DUC,TwissResult}; kwargs...) =
    twiss(lat, beam; entrance=entrance, kwargs...)

"""
    twissline(lat, beam; kwargs...)

Historic name of [`periodic_twiss`](@ref).

# Enzyme

Forward and reverse mode, as for [`twiss`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = twissline(fodo(k), Beam(3e9)).tunex
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂Qx/∂k
```
"""
function twissline(lat::Lattice, beam::Beam; kwargs...)
    _require_periodic(lat, "twissline(lat, beam)")
    return twiss(lat, beam; kwargs...)
end

# Second-order chromaticity as the δP² Taylor coefficient of Q(δP): a centered
# three-point second difference of the closed-orbit tunes. `dpp2` is a step in
# the `wrt` variable; 1e-4 balances the ~2e-15 tune noise against truncation.
# `M0`, when given, is the one-turn Jacobian about `ref` (already the closed
# orbit at ref[6]); otherwise both are computed here. The ±dpp2 closed orbits
# are seeded from its dispersion.
function _second_order_chromaticity(lat::Lattice, beam::Beam{T}, ref::SVector{6,T},
                                    h::T, dpp2::T, wrt::Symbol, mth::Val;
                                    M0::Union{Nothing,AbstractMatrix{T}}=nothing) where T
    β0 = beam.beta
    δE0 = ref[6]
    x0 = wrt === :deltae ? δE0 : T(deltap_from_deltae(δE0, β0))
    to_δE(x) = wrt === :deltae ? x : T(deltae_from_deltap(x, β0))
    if M0 === nothing
        M0, ref = _closed_orbit_jacobian(lat, beam, δE0, ref, h, mth)
    end
    q0 = _tune_from_map(M0)
    δEp = to_δE(x0 + dpp2); δEm = to_δE(x0 - dpp2)
    qp, _ = _closed_orbit_tunes(lat, beam, δEp, _dispersion_seed(M0, ref, δEp - δE0), h, mth)
    qm, _ = _closed_orbit_tunes(lat, beam, δEm, _dispersion_seed(M0, ref, δEm - δE0), h, mth)
    d2(i) = (_unwrap_tune_delta(qp[i], q0[i]) + _unwrap_tune_delta(qm[i], q0[i])) / (dpp2 * dpp2)
    return d2(1) / 2, d2(2) / 2
end

# Curvature 1/ρ and body gradient k1 of a bend piece; `nothing` for anything else.
_bend_curvature(el::Union{SBend,ExactSBend,SBendSC}) = (el.angle / el.L, el.polynom_b[2])
_bend_curvature(el::LBend) = (el.angle / el.L, el.K)
_bend_curvature(::AbstractElement) = nothing

# Synchrotron-radiation integrals over the bend bodies. Each bend is sliced
# internally into `_RAD_INT_SLICES` (or its integration-step count, if larger)
# pieces, the closed-orbit Jacobians of the pieces propagate β, α and the
# stored-δE dispersion from the bend entrance, and D/ρ, D(1/ρ² + 2k1)/ρ and
# H/|ρ|³ are integrated with composite Simpson. The end nodes are quadratic
# (cubic) extrapolations of the interior nodes, so that the entrance/exit pole-face maps
# (which sit on the first/last piece) do not contaminate the body integrand;
# their own contribution to I4 is not included. Sampling only at element
# boundaries, as before, overestimated I1, I4 and I5 by (hL)²/12·D''/D ≈ 4 %
# on a 7.5° bend.
const _RAD_INT_SLICES = 64

@inline function _simpson_weights(::Type{T}, m::Int) where T
    w = fill(T(2), m + 1)
    w[2:2:m] .= T(4)
    w[1] = w[end] = one(T)
    return w ./ T(3)
end

# Cubic extrapolation of equally spaced samples to the node before f1 (O(h⁴),
# matching Simpson; a quadratic one dominated the error at 1e-6).
@inline _extrap_left(f1, f2, f3, f4) = 4 * f1 - 6 * f2 + 4 * f3 - f4   # (not `4f1`: a Float32 literal)

function _radiation_integrals(lat::Lattice, beam::Beam{T}, ref::SVector{6,T}, h::T, mth::Val,
                              betax::Vector{T}, alphax::Vector{T},
                              DE::AbstractMatrix{T}, scale::T) where T
    I1 = I2 = I3 = I4 = I5 = zero(T)
    β_inv = beti(beam)
    ctx = TimeContext(zero(T))
    r = ref
    for (i, elem_raw) in enumerate(lat.elements)
        elem = _resolve_for_time(elem_raw, ctx)
        c = _bend_curvature(elem)
        if c !== nothing
            irho, k1 = c
            L = T(get_length(elem))
            if !iszero(irho) && !iszero(L)
                m = max(_RAD_INT_SLICES, _has_tracking_steps(elem) ? getfield(elem, :num_int_steps) : 0)
                isodd(m) && (m += 1)
                pieces = _slice_for_optics(elem, m)
                _, Jsub, _ = _optics_jacobians(Lattice(pieces; periodic=false), beam, r, h, mth)
                βs = Vector{T}(undef, m + 1); αs = similar(βs); Ds = similar(βs); Dps = similar(βs)
                βs[1] = betax[i]; αs[1] = alphax[i]; Ds[1] = DE[1, i]; Dps[1] = DE[2, i]
                for j in 1:m
                    J = Jsub[j]
                    βs[j+1], αs[j+1], _ = _propagate_twiss(βs[j], αs[j], @view J[1:2, 1:2])
                    Ds[j+1]  = J[1, 1] * Ds[j] + J[1, 2] * Dps[j] + J[1, 6]
                    Dps[j+1] = J[2, 1] * Ds[j] + J[2, 2] * Dps[j] + J[2, 6]
                end
                fD = Vector{T}(undef, m + 1); fH = similar(fD)
                for j in 1:m+1
                    D = Ds[j] * scale; Dp = Dps[j] * scale
                    γ = (one(T) + αs[j]^2) / βs[j]
                    fD[j] = D
                    fH[j] = γ * D * D + 2αs[j] * D * Dp + βs[j] * Dp * Dp
                end
                # Replace the nodes that sit outside the pole-face maps.
                fD[1] = _extrap_left(fD[2], fD[3], fD[4], fD[5]);   fD[end] = _extrap_left(fD[end-1], fD[end-2], fD[end-3], fD[end-4])
                fH[1] = _extrap_left(fH[2], fH[3], fH[4], fH[5]);   fH[end] = _extrap_left(fH[end-1], fH[end-2], fH[end-3], fH[end-4])
                w = _simpson_weights(T, m) .* (L / m)
                ∫D = dot(w, fD); ∫H = dot(w, fH)
                I1 += ∫D * irho
                I2 += irho^2 * L
                I3 += abs(irho)^3 * L
                I4 += ∫D * irho * (irho^2 + 2k1)
                I5 += ∫H * abs(irho)^3
            end
        end
        r = pass!(elem, r, β_inv)
    end
    return (I1=I1, I2=I2, I3=I3, I4=I4, I5=I5)
end

# Amplitude-dependent tune shift; implemented below (tracking) and in the
# PolySeries extension (Taylor-map iteration).
# ── Amplitude-dependent tune shift ──────────────────────────────────────────
# Both methods launch particles at a few actions about the closed orbit, take
# the turn-by-turn tune of the normalized coordinate with a NAFF-style
# estimator, and fit Q linearly in J. `:fd` tracks; `:tpsa` (tpsa_polyseries.jl)
# iterates the order-3 Taylor map. `_detuning_from_turns` is the shared part.

"""
Fundamental frequency in turns⁻¹, in ``[0, 1)``, of a complex turn-by-turn
signal: Hann-windowed DFT maximum on the grid, refined by golden-section search
and two Newton steps (Laskar's NAFF for the leading line). Resolution ≈ 1e-4/N² … 1e-9 for N = 1024.
"""
function _naff_tune(z::AbstractVector{<:Complex})
    N = length(z)
    N >= 8 || throw(ArgumentError("need at least 8 turns"))
    zw = [z[n] * (0.5 - 0.5cospi(2(n - 1) / (N - 1))) for n in 1:N]
    amp(ν) = abs(sum(zw[n] * cispi(-2ν * (n - 1)) for n in 1:N))
    best, bestν = -1.0, 0.0
    for k in 0:N-1
        a = amp(k / N)
        a > best && (best = a; bestν = k / N)
    end
    lo, hi = bestν - 1 / N, bestν + 1 / N
    φ = (sqrt(5.0) - 1) / 2
    c = hi - φ * (hi - lo); d = lo + φ * (hi - lo)
    fc, fd = amp(c), amp(d)
    for _ in 1:60
        if fc > fd
            hi, d, fd = d, c, fc
            c = hi - φ * (hi - lo); fc = amp(c)
        else
            lo, c, fc = c, d, fd
            d = lo + φ * (hi - lo); fd = amp(d)
        end
    end
    # Newton steps on the maximum of |S(ν)|². The search only compares numbers, so its result
    # is a constant for automatic differentiation; these steps depend on the signal. The first
    # one leaves an error in the derivative that is large after the division by an action.
    ν = (lo + hi) / 2
    for _ in 1:2
        S = S1 = S2 = zero(eltype(zw))
        for n in 1:N
            w = -2im * π * (n - 1)
            t = zw[n] * cispi(-2ν * (n - 1))
            S += t; S1 += w * t; S2 += w * w * t
        end
        slope = real(conj(S) * S1)
        curvature = abs2(S1) + real(conj(S) * S2)
        curvature < 0 || break
        ν -= slope / curvature
    end
    return mod(ν, 1.0)
end

# Choose between ν and 1−ν the branch closest to the linear tune q.
@inline _tune_branch(ν, q) = abs(ν - q) <= abs((1 - ν) - q) ? ν : 1 - ν

"""
    _detuning_from_turns(turns!, ref, βx, αx, βy, αy, qx, qy, actions, nturns)

`turns!(buf, r0)` must fill `buf::Matrix` (nturns × 4) with `x, px, y, py`
after each turn starting from the 6-vector `r0`. Returns the 2×2 matrix
`[∂Qx/∂Jx ∂Qx/∂Jy; ∂Qy/∂Jx ∂Qy/∂Jy]` from linear fits of the tunes against the
action, scanning one plane at a time with the other held at the smallest
action.
"""
function _detuning_from_turns(turns!, ref::SVector{6,T}, βx::T, αx::T, βy::T, αy::T,
                              qx::T, qy::T, actions, nturns::Int) where T
    J = collect(T, actions)
    length(J) >= 2 || throw(ArgumentError("detuning needs at least two actions"))
    buf = Matrix{T}(undef, nturns, 4)
    launch(Jx, Jy) = SVector{6,T}(ref[1] + sqrt(2Jx * βx), ref[2] - αx * sqrt(2Jx / βx),
                                  ref[3] + sqrt(2Jy * βy), ref[4] - αy * sqrt(2Jy / βy),
                                  ref[5], ref[6])
    function tunes(r0)
        turns!(buf, r0)
        ux = [complex((buf[n, 1] - ref[1]) / sqrt(βx),
                      αx * (buf[n, 1] - ref[1]) / sqrt(βx) + sqrt(βx) * (buf[n, 2] - ref[2])) for n in 1:nturns]
        uy = [complex((buf[n, 3] - ref[3]) / sqrt(βy),
                      αy * (buf[n, 3] - ref[3]) / sqrt(βy) + sqrt(βy) * (buf[n, 4] - ref[4])) for n in 1:nturns]
        return _tune_branch(_naff_tune(ux), qx), _tune_branch(_naff_tune(uy), qy)
    end
    slope(x, y) = (n = length(x); (n * dot(x, y) - sum(x) * sum(y)) / (n * dot(x, x) - sum(x)^2))
    Jmin = minimum(J)
    tx = [tunes(launch(j, Jmin)) for j in J]      # x scan
    ty = [tunes(launch(Jmin, j)) for j in J]      # y scan
    return SMatrix{2,2,T,4}(slope(J, first.(tx)), slope(J, last.(tx)),
                            slope(J, first.(ty)), slope(J, last.(ty)))
end

function _amplitude_detuning(lat::Lattice, beam::Beam{T}, ref::SVector{6,T},
                             βx::T, αx::T, βy::T, αy::T, qx::T, qy::T,
                             actions, nturns::Int, ::Val{:fd}) where T
    function turns!(buf, r0)
        r = r0
        @inbounds for n in 1:size(buf, 1)
            r = linepass(lat, r, beam)
            check_lost(r) && throw(ArgumentError("detuning: particle lost during tracking; reduce `detuning_actions`"))
            buf[n, 1] = r[1]; buf[n, 2] = r[2]; buf[n, 3] = r[3]; buf[n, 4] = r[4]
        end
    end
    return _detuning_from_turns(turns!, ref, βx, αx, βy, αy, qx, qy, actions, nturns)
end

"""
    periodicEdwardsTengTwiss(seq_or_lat, dp, order; E0=3e9, m0=M_ELECTRON, orb=zeros(6), h=3e-8)

JuTrack-style periodic optics interface (uncoupled 4D projection), with the
periodic dispersion with respect to `δP`, or `δE` for `wrt=:deltae`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = periodicEdwardsTengTwiss(fodo(k), 0.0, 0).optics_x.beta
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂βx/∂k
```
"""
function periodicEdwardsTengTwiss(lat_in, dp::Real, order::Integer;
                                  E0::Real=3.0e9,
                                  m0::Real=M_ELECTRON,
                                  orb::AbstractVector=zeros(6),
                                  h::Real=3e-8,
                                  wrt::Symbol=:deltap)
    lat_in isa Lattice && _require_periodic(lat_in, "periodicEdwardsTengTwiss")
    M = findm66(lat_in, dp, order; E0=E0, m0=m0, orb=orb, h=h, wrt=wrt)
    bx, ax, _, _ = _twiss_from_2x2(@view M[1:2, 1:2])
    by, ay, _, _ = _twiss_from_2x2(@view M[3:4, 3:4])
    T = eltype(M)
    beam = _beam_from_energy_mass(E0, m0)
    δE = _reference6(T, dp, orb, beam.beta, wrt)[6]
    D = _dispersion_scale(δE, beam.beta, wrt) .* _periodic_dispersion(M)
    return optics4DUC(optics2D(bx, ax, zero(T), D[1], D[2]),
                      optics2D(by, ay, zero(T), D[3], D[4]))
end

"""
    twissring(seq_or_lat, dp, order; E0=3e9, m0=M_ELECTRON, h=1e-8)

JuTrack-style ring Twiss API mapped to [`TwissResult`](@ref) (`dp` is δP unless `wrt=:deltae`).

# Enzyme

Forward and reverse mode, as for [`twiss`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = twissring(fodo(k), 0.0, 0).tunex
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂Qx/∂k
```
"""
function twissring(lat_in, dp::Real, order::Integer;
                   E0::Real=3.0e9,
                   m0::Real=M_ELECTRON,
                   h::Real=1e-8,
                   wrt::Symbol=:deltap)
    if order != 0
        @warn "twissring: order > 0 TPSA optics is deferred; using finite-difference fallback."
    end
    lat = _as_lattice(lat_in)
    _require_periodic(lat, "twissring")
    beam = _beam_from_energy_mass(E0, m0)
    T = typeof(beam.energy)
    ref = SVector{6,T}(zero(T), zero(T), zero(T), zero(T), zero(T),
                       T(_deltae_input(dp, beam.beta, wrt)))
    return twissline(lat, beam; reference=ref, h=T(h))
end

"""
    twissring(seq_or_lat, dp, order, refpts; E0=3e9, m0=M_ELECTRON, h=1e-8)

JuTrack-style Twiss-at-reference-points interface.

# Enzyme

Forward and reverse mode, as for [`twiss`](@ref):

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
f(k) = twissring(fodo(k), 0.0, 0, [2, 4])[1].optics_x.beta
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂βx/∂k after the second element
```
"""
function twissring(lat_in, dp::Real, order::Integer, refpts::AbstractVector{<:Integer};
                   E0::Real=3.0e9,
                   m0::Real=M_ELECTRON,
                   h::Real=1e-8,
                   wrt::Symbol=:deltap)
    lat = _as_lattice(lat_in)
    _validate_refpts(refpts, length(lat))
    tw = twissring(lat, dp, order; E0=E0, m0=m0, h=h, wrt=wrt)
    T = eltype(tw.s)
    out = Vector{optics4DUC{T}}(undef, length(refpts))
    for (i, rp) in enumerate(refpts)
        k = rp + 1
        out[i] = optics4DUC(
            optics2D(tw.betax[k], tw.alphax[k], tw.mux[k], tw.dx[k], tw.dpx[k]),
            optics2D(tw.betay[k], tw.alphay[k], tw.muy[k], tw.dy[k], tw.dpy[k]),
        )
    end
    return out
end

"""
    twissline(tin, seq_or_lat, dp, order, endindex; E0=3e9, m0=M_ELECTRON, h=3e-8)

JuTrack-style optics propagation through the first `endindex` elements. The
dispersion of `tin` and of the result is with respect to `δP`, or `δE` for
`wrt=:deltae`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
f(k) = twissline(optics4DUC(5.0, 0.3, 4.0, -0.2), line(k), 0.0, 0, 2).optics_x.beta
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂βx/∂k1]
```
"""
function twissline(tin::optics4DUC, lat_in, dp::Real, order::Integer, endindex::Integer;
                   E0::Real=3.0e9,
                   m0::Real=M_ELECTRON,
                   h::Real=3e-8,
                   wrt::Symbol=:deltap)
    lat = _as_lattice(lat_in)
    1 <= endindex <= length(lat) || throw(ArgumentError("endindex must be in [1, $(length(lat))]"))
    used = Lattice(lat.elements[1:endindex])
    M = findm66(used, dp, order; E0=E0, m0=m0, h=h, wrt=wrt)
    return twissPropagate(tin, M; beta=_line_dispersion_scale(dp, E0, m0, wrt))
end

"""
    twissline(tin, seq_or_lat, dp, order, refpts; E0=3e9, m0=M_ELECTRON, h=3e-8)

JuTrack-style optics propagation at specified reference points. The dispersion
of `tin` and of the results is with respect to `δP`, or `δE` for `wrt=:deltae`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
f(k) = twissline(optics4DUC(5.0, 0.3, 4.0, -0.2), line(k), 0.0, 0, [1, 2])[2].optics_x.beta
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂βx/∂k1]
```
"""
function twissline(tin::optics4DUC, lat_in, dp::Real, order::Integer, refpts::AbstractVector{<:Integer};
                   E0::Real=3.0e9,
                   m0::Real=M_ELECTRON,
                   h::Real=3e-8,
                   wrt::Symbol=:deltap)
    lat = _as_lattice(lat_in)
    _validate_refpts(refpts, length(lat))
    Mlist = findm66_refpts(lat, dp, order, refpts; E0=E0, m0=m0, h=h, wrt=wrt)
    out = Vector{typeof(tin)}(undef, length(refpts))
    cur = tin
    scale = _line_dispersion_scale(dp, E0, m0, wrt)
    for i in eachindex(refpts)
        cur = twissPropagate(cur, @view(Mlist[:, :, i]); beta=scale)
        out[i] = cur
    end
    return out
end
