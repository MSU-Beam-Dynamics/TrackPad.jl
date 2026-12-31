"""
    gpu.jl

GPU-accelerated particle tracking for TrackPad.jl.

Built on KernelAbstractions.jl for backend-agnostic kernels that run on:
  - Apple Metal  (Float32 only — Apple GPU constraint)
  - NVIDIA CUDA  (Float32 or Float64)
  - CPU          (fallback, multi-threaded via Threads.@threads)

Three packed-tracking use cases are supported:
  1. **Multi-particle tracking**   — `track!(coords, gl; nturns)`:
     N particles through the same lattice.  One GPU thread per particle.

  2. **Parameter sweep**           — `param_sweep_linepass!(out, r0, ps)`:
     One (or N) particles through N different lattice configurations.
     One GPU thread per configuration.

  3. **Batched derivatives**       — Enzyme extension APIs for Jacobians,
     Hessian-vector products, and Hessians of supported packed tracking.

GPU TPSA is not implemented. TPSA power-series objects carry algebraic state
that cannot be packed into the current float parameter arrays.

## Typical workflow (Metal / Apple GPU)

```julia
using TrackPad, Metal, StaticArrays

lat  = read_madx("ring.madx")
beam = Beam(18e9)

# -- Use case 1: 1 million particles --
gl     = gpu_adapt(lat, beam, MetalBackend())   # Float32 on MtlArray
coords = MtlArray(zeros(Float32, 1_000_000, 6)) # N×6
track!(coords, gl)                              # in-place

# -- Use case 3: scan quad strength over 1 000 values --
N       = 1000
k1_vals = MtlArray(Float32.(range(0.5, 0.6; length=N)))
qf_idx  = findfirst(e -> isa(e, Quadrupole) && string(e.name) == "QF", lat.elements)
ps      = ParamSweepLattice(gl, [(qf_idx, 2, k1_vals)])  # slot 2 = k1
out     = MtlArray(zeros(Float32, N, 6))
input   = MtlArray(repeat(zeros(Float32, 1, 6), N, 1))
param_sweep_linepass!(out, input, ps)
```
"""

using KernelAbstractions
using Adapt

# ============================================================
# Element type codes  (Int32 — safe for Metal kernels)
# ============================================================
const GPU_DRIFT  = Int32(1)
const GPU_MARKER = Int32(2)
const GPU_QUAD   = Int32(3)
const GPU_SEXT   = Int32(4)
const GPU_OCT    = Int32(5)
const GPU_SBEND  = Int32(6)
const GPU_RFCAV  = Int32(7)
const GPU_CORR   = Int32(8)
const GPU_SOL    = Int32(9)
const GPU_THIN   = Int32(10)
const GPU_PATCH  = Int32(11)
const GPU_BEAMBEAM = Int32(12)   # StrongThinGaussianBeam

# ============================================================
# Parameter layout
# ============================================================
#
# fparams : Matrix{T},   shape (N_GPU_FPARAMS, n_elems)  — float params
# iparams : Matrix{Int32}, shape (2, n_elems)             — int params
#
# Float param slots (1-indexed):
#   All:       [1] = L
#   QUAD/SEXT/OCT:
#              [2]=k  [3..6]=pa[1..4]  [7..10]=pb[1..4]
#              (k is added to pb[2] for QUAD, pb[3]/2 for SEXT, pb[4]/6 for OCT)
#   SBEND:
#              [2]=angle  [3]=e1  [4]=e2  [5]=fint1  [6]=fint2  [7]=gap
#              [8]=irho (DERIVED: the kernel recomputes angle/L; stored only
#                        for inspection and never read back, so it must not be
#                        swept -- vary `angle` (slot 2) or `L` (slot 1))
#              [9..12]=pa[1..4]  [13..16]=pb[1..4]
#              [17]=fringe_entrance  [18]=fringe_exit
#   RFCAV:
#              [2]=volt  [3]=freq  [4]=lag  [5]=energy  [6]=h  [7]=philag
#              [8]=charge  [9]=fringe_entrance  [10]=fringe_exit
#   CORR:      [2]=xkick  [3]=ykick
#   SOL:       [2]=ks
#   THIN:      [2..5]=pa[1..4]  [6..9]=pb[1..4]
#   PATCH:     [2]=x_offset  [3]=y_offset  [4]=z_offset
#              [5]=x_pitch   [6]=y_pitch   [7]=tilt  [8]=t_offset
#   BEAMBEAM:  [2]=amplitude [3]=rmssizex  [4]=rmssizey
#              [5]=xoffset   [6]=yoffset   (thin kick; L = 0)
#
# Int param slots:
#   [1] = num_int_steps
#   [2] = (reserved / max_order — not used in kernel; always 3 hardcoded)
#
const N_GPU_FPARAMS = Int32(18)
const N_GPU_IPARAMS = Int32(2)

# ============================================================
# GPULattice  —  flat-array representation of a Lattice
# ============================================================

"""
    GPULattice{T, VI, MF, MI}

Lattice encoded as plain arrays for GPU kernel consumption.

- `T`  : float type (`Float32` for Metal, `Float64` for CUDA/CPU)
- `VI` : integer vector type (`Vector{Int32}`, `MtlArray{Int32}`, …)
- `MF` : float matrix type (`Matrix{T}`, `MtlArray{T,2}`, …)
- `MI` : int matrix type (`Matrix{Int32}`, …)

The source lattice's open/periodic boundary is retained for multi-pass
validation.

Construct with [`gpu_adapt`](@ref) or `GPULattice(lat, beam; dtype=Float32)`.
"""
struct GPULattice{T,
                  VI <: AbstractVector{Int32},
                  MF <: AbstractMatrix{T},
                  MI <: AbstractMatrix{Int32}}
    elem_types :: VI          # (n_elems,)
    fparams    :: MF          # (N_GPU_FPARAMS, n_elems)
    iparams    :: MI          # (N_GPU_IPARAMS, n_elems)
    n_elems    :: Int32
    beti       :: T           # 1/β from Beam
    periodic   :: Bool
    betagamma  :: T           # βγ and (g-2)/2 from Beam, for spin tracking only
    anomaly    :: T
end

Adapt.@adapt_structure GPULattice

# ============================================================
# ParamSweepLattice  —  N configurations for parameter scans
# ============================================================

"""
    ParamSweepLattice{T, VI, MF, MI, MV, VE, VV}

Lattice with N distinct parameter configurations.
All configurations share the base `fparams`, `elem_types`, and `iparams`.
Only the selected parameter values are stored per configuration:

- `variation_index[slot, element]` maps a parameter to a variation row, or zero
  when the base value is used.
- `varied_elements[element]` marks elements that need an override lookup.
- `variation_values[configuration, variation]` stores the selected values.

Construct with
```julia
ps = ParamSweepLattice(gl, [(elem_idx, param_slot, values_vector), ...])
```
"""
struct ParamSweepLattice{T,
                         VI  <: AbstractVector{Int32},
                         MF  <: AbstractMatrix{T},
                         MI  <: AbstractMatrix{Int32},
                         MV  <: AbstractMatrix{Int32},
                         VE  <: AbstractVector{Int32},
                         VV  <: AbstractMatrix{T}}
    elem_types :: VI
    fparams    :: MF          # shared base: (N_GPU_FPARAMS, n_elems)
    iparams    :: MI
    variation_index  :: MV    # (N_GPU_FPARAMS, n_elems)
    varied_elements  :: VE    # nonzero when an element has an override
    variation_values :: VV    # (n_configs, n_variations)
    n_elems    :: Int32
    n_configs  :: Int32
    n_variations :: Int32
    beti       :: T
end

Adapt.@adapt_structure ParamSweepLattice

struct _SweepParameterView{MF, MV, VV}
    base::MF
    variation_index::MV
    variation_values::VV
    config::Int32
end

@inline function Base.getindex(params::_SweepParameterView,
                               slot::Integer,
                               element::Integer)
    variation = @inbounds params.variation_index[slot, element]
    if iszero(variation)
        return @inbounds params.base[slot, element]
    end
    return @inbounds params.variation_values[params.config, variation]
end

# ============================================================
# Inline GPU physics helpers
# ============================================================
# All functions are @inline and use scalar arguments only.
# Metal/CUDA compile these to native GPU code via KernelAbstractions.
#
# Convention: (x, px, y, py, z, d), z=s/β0-c*t and d=ΔE/(P0*c).
# The exact Hamiltonian is always used: pz = sqrt(1+2δ/β+δ²−px²−py²)
#
# Lost-particle handling: a particle that has no longitudinal momentum left
# gets a NaN momentum (`_gpu_sqrt`; a plain `sqrt` of a negative number is an
# error on the CPU backend), so its coordinates turn NaN. `_gpu_track_all`
# applies `check_lost` after every element, as the CPU loops do, and returns
# NaN for a lost particle.

@inline _gpu_sqrt(p2::T) where T = p2 > zero(T) ? sqrt(p2) : T(NaN)

@inline function _gpu_drift(x::T, px::T, y::T, py::T, z::T, d::T,
                              L::T, beti::T) where T
    pz2 = one(T) + T(2)*d*beti + d*d - px*px - py*py
    pz = _gpu_sqrt(pz2)
    NormL = L / pz
    return x + NormL*px,
           px,
           y + NormL*py,
           py,
           z - L*((one(T) - beti*beti)*d*(2*beti + d) + beti*beti*(px*px + py*py)) / (pz*((beti + d) + beti*pz)),
           d
end

# Horner's method for polynomial evaluation (max_order = 3, 4 coeffs)
@inline function _gpu_horner(x::T, y::T,
                               pa0::T, pa1::T, pa2::T, pa3::T,
                               pb0::T, pb1::T, pb2::T, pb3::T) where T
    ReSum = pb3;  ImSum = pa3
    RS = ReSum*x - ImSum*y + pb2;  ImSum = ImSum*x + ReSum*y + pa2;  ReSum = RS
    RS = ReSum*x - ImSum*y + pb1;  ImSum = ImSum*x + ReSum*y + pa1;  ReSum = RS
    RS = ReSum*x - ImSum*y + pb0;  ImSum = ImSum*x + ReSum*y + pa0;  ReSum = RS
    return ReSum, ImSum
end

# Thin straight multipole kick
@inline function _gpu_strkick(px::T, py::T, x::T, y::T,
                                pa0::T, pa1::T, pa2::T, pa3::T,
                                pb0::T, pb1::T, pb2::T, pb3::T,
                                L::T) where T
    RS, IS = _gpu_horner(x, y, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3)
    return px - L*RS, py + L*IS
end

# Curved-frame multipole field, mirroring `_curved_multipole_field`: the kick
# per unit length of the multipoles alone, excluding the design dipole.
@inline function _gpu_curved_field(x::T, y::T,
                                   pa0::T, pa1::T, pa2::T, pa3::T,
                                   pb0::T, pb1::T, pb2::T, pb3::T,
                                   irho::T) where T
    # Taylor coefficients of the midplane polynomials at x (synthetic division).
    b0 = pb3; b1 = zero(T); b2 = zero(T); b3 = zero(T)
    a0 = pa3; a1 = zero(T); a2 = zero(T); a3 = zero(T)
    b3 = b3*x + b2; b2 = b2*x + b1; b1 = b1*x + b0; b0 = b0*x + pb2
    a3 = a3*x + a2; a2 = a2*x + a1; a1 = a1*x + a0; a0 = a0*x + pa2
    b3 = b3*x + b2; b2 = b2*x + b1; b1 = b1*x + b0; b0 = b0*x + pb1
    a3 = a3*x + a2; a2 = a2*x + a1; a1 = a1*x + a0; a0 = a0*x + pa1
    b3 = b3*x + b2; b2 = b2*x + b1; b1 = b1*x + b0; b0 = b0*x + pb0
    a3 = a3*x + a2; a2 = a2*x + a1; a1 = a1*x + a0; a0 = a0*x + pa0

    oh = one(T) + irho*x
    g  = irho == zero(T) ? zero(T) : irho/oh
    hg = irho*g

    psi1 = oh*a0
    psi2 = oh*b1/2
    psi3 = -(irho*a1 + 2*oh*a2 - hg*a0)/6
    psi4 = -(2*irho*b2 + 6*oh*b3 - hg*b1)/24

    psi1x = irho*a0 + oh*a1
    psi2x = irho*b1/2 + oh*b2
    psi3x = -(4*irho*a2 + 6*oh*a3 - hg*a1 + hg*g*a0)/6
    psi4x = -(12*irho*b3 - 2*hg*b2 + hg*g*b1)/24

    dpx = -oh*b0 + (psi1x + (psi2x + (psi3x + psi4x*y)*y)*y)*y
    dpy = psi1 + (2*psi2 + (3*psi3 + 4*psi4*y)*y)*y
    return dpx, dpy
end

# Thin bend kick (includes 1/ρ curvature term)
@inline function _gpu_bndkick(px::T, py::T, z::T, x::T, y::T, d::T,
                                pa0::T, pa1::T, pa2::T, pa3::T,
                                pb0::T, pb1::T, pb2::T, pb3::T,
                                L::T, irho::T, beti::T) where T
    dpx, dpy = _gpu_curved_field(x, y, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, irho)
    # Exact δP from the stored δE, as in `bndthinkick`.
    pnorm = _gpu_sqrt(one(T) + 2*d*beti + d*d)
    dp = d*(2*beti + d)/(one(T) + pnorm)
    px_new = px + L*(dpx + (dp - x*irho)*irho)
    py_new = py + L*dpy
    z_new  = z  - L*irho*x*(beti + d)/pnorm
    return px_new, py_new, z_new
end

# The spin is an optional state of the packed kernels: `q` is the rotation since the start
# of the turn and `sc` a `SpinContext`, or both are `nothing`, which compiles to the kernel
# without spin. `_gpu_spin(f, q, args...)` is `f(q, args...)`, or `nothing` without spin.
@inline _gpu_spin(f::F, ::Nothing, args...) where F = nothing
@inline _gpu_spin(f::F, q::SVector, args::Vararg{Any,N}) where {F,N} = f(q, args...)

@inline _gpu_design(::Nothing, irho, d) = nothing
@inline _gpu_design(sc::SpinContext, irho, d) = -sc.anomaly * irho * _spin_gamma(d, sc)
@inline _gpu_scale(::Nothing, L) = nothing
@inline _gpu_scale(design, L) = design * L

# Dipole edge: the scalar maps, with the fringe model (1, 2 or 3) read from the
# element's fringe slot. `sign` is +1 at the entrance and -1 at the exit.
@inline function _gpu_edge(edge::F, x::T, px::T, y::T, py::T, z::T, d::T,
                             irho::T, e::T, fint::T, gap::T, method::T, beti::T,
                             pa0::T, pb0::T, sign::T, q, sc) where {F,T}
    r0 = SVector{6,T}(x, px, y, py, z, d)
    r = edge(r0, irho, e, fint, gap, unsafe_trunc(Int, method), beti)
    q = _gpu_spin(_spin_edge, q, r0, r, sign*((irho + pb0)*y + pa0*x), method == T(3), sc)
    return r[1], r[2], r[3], r[4], r[5], q
end

# 4th-order Yoshida symplectic integrator — straight element
@inline function _gpu_symp4(x::T, px::T, y::T, py::T, z::T, d::T,
                              L::T, beti::T,
                              pa0::T, pa1::T, pa2::T, pa3::T,
                              pb0::T, pb1::T, pb2::T, pb3::T,
                              nsteps::Int32, q, sc) where T
    SL = L / T(nsteps)
    L1 = SL * T(0.6756035959798286638)
    L2 = SL * T(-0.1756035959798286639)
    K1 = SL * T(1.351207191959657328)
    K2 = SL * T(-1.702414383919314656)
    s = Int32(0)
    while s < nsteps
        s += Int32(1)
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L1, beti)
        px1, py1 = _gpu_strkick(px, py, x, y, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K1)
        q = _gpu_spin(_spin_kick, q, px, py, px1, py1, d, sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L2, beti)
        px1, py1 = _gpu_strkick(px, py, x, y, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K2)
        q = _gpu_spin(_spin_kick, q, px, py, px1, py1, d, sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L2, beti)
        px1, py1 = _gpu_strkick(px, py, x, y, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K1)
        q = _gpu_spin(_spin_kick, q, px, py, px1, py1, d, sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L1, beti)
    end
    return x, px, y, py, z, d, q
end

# 4th-order Yoshida symplectic integrator — bend element (uses bndthinkick)
@inline function _gpu_symp4_bend(x::T, px::T, y::T, py::T, z::T, d::T,
                                   L::T, beti::T,
                                   pa0::T, pa1::T, pa2::T, pa3::T,
                                   pb0::T, pb1::T, pb2::T, pb3::T,
                                   irho::T, nsteps::Int32, q, sc) where T
    SL = L / T(nsteps)
    L1 = SL * T(0.6756035959798286638)
    L2 = SL * T(-0.1756035959798286639)
    K1 = SL * T(1.351207191959657328)
    K2 = SL * T(-1.702414383919314656)
    design = _gpu_design(sc, irho, d)       # spin rotation per metre carried by the drifts
    s = Int32(0)
    while s < nsteps
        s += Int32(1)
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L1, beti)
        q = _gpu_spin(_rotate_y, q, _gpu_scale(design, L1))
        px1, py1, z = _gpu_bndkick(px, py, z, x, y, d, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K1, irho, beti)
        q = _gpu_spin(_spin_bend_kick, q, px, py, px1, py1, d, K1*irho, _gpu_scale(design, K1), sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L2, beti)
        q = _gpu_spin(_rotate_y, q, _gpu_scale(design, L2))
        px1, py1, z = _gpu_bndkick(px, py, z, x, y, d, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K2, irho, beti)
        q = _gpu_spin(_spin_bend_kick, q, px, py, px1, py1, d, K2*irho, _gpu_scale(design, K2), sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L2, beti)
        q = _gpu_spin(_rotate_y, q, _gpu_scale(design, L2))
        px1, py1, z = _gpu_bndkick(px, py, z, x, y, d, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, K1, irho, beti)
        q = _gpu_spin(_spin_bend_kick, q, px, py, px1, py1, d, K1*irho, _gpu_scale(design, K1), sc)
        px, py = px1, py1
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L1, beti)
        q = _gpu_spin(_rotate_y, q, _gpu_scale(design, L1))
    end
    return x, px, y, py, z, d, q
end

# Solenoid body map (linearised transverse dynamics, exact energy conversion)
@inline function _gpu_solenoid(x::T, px::T, y::T, py::T, z::T, d::T,
                                 L::T, ks::T, beti::T) where T
    if ks == zero(T)
        return _gpu_drift(x, px, y, py, z, d, L, beti)
    end
    momentum = _gpu_sqrt(one(T) + T(2)*d*beti + d*d)
    p_norm = one(T) / momentum
    momentum_jacobian = (beti + d) * p_norm
    xpr = px * p_norm;  ypr = py * p_norm
    H   = ks * p_norm / T(2)
    Sn  = sin(L * H);  Cn = cos(L * H)
    x_n  =  x*Cn*Cn + xpr*Cn*Sn/H + y*Cn*Sn + ypr*Sn*Sn/H
    px_n = (-x*H*Cn*Sn + xpr*Cn*Cn - y*H*Sn*Sn + ypr*Cn*Sn) / p_norm
    y_n  = -x*Cn*Sn - xpr*Sn*Sn/H + y*Cn*Cn + ypr*Cn*Sn/H
    py_n = ( x*H*Sn*Sn - xpr*Cn*Sn - y*Cn*Sn*H + ypr*Cn*Cn) / p_norm
    z_n  = z - _slip_dz(L, d, beti, momentum) - momentum_jacobian * L *
           (H*H*(x*x + y*y) + T(2)*H*(xpr*y - ypr*x) + xpr*xpr + ypr*ypr) / T(2)
    return x_n, px_n, y_n, py_n, z_n, d
end

# ============================================================
# Kernel: multi-particle tracking  (Use case 1)
# ============================================================
"""
One GPU thread tracks one particle through all elements of the lattice.

`coords` is a `N×6` matrix (mutated in-place).  Rows correspond to
particles; columns correspond to `[x, px, y, py, z, δ]`.

Lost particles are written back as `NaN` (all 6 coordinates).
"""
@kernel function _gpu_linepass_kernel!(coords,
                                        @Const(etypes),
                                        @Const(fparams),
                                        @Const(iparams),
                                        n_elems::Int32,
                                        beti)
    j = @index(Global, Linear)
    T = eltype(coords)

    x  = @inbounds coords[j, 1]
    px = @inbounds coords[j, 2]
    y  = @inbounds coords[j, 3]
    py = @inbounds coords[j, 4]
    z  = @inbounds coords[j, 5]
    d  = @inbounds coords[j, 6]

    x, px, y, py, z, d = _gpu_track_all(x, px, y, py, z, d,
                                          etypes, fparams, iparams,
                                          n_elems, T(beti))

    @inbounds coords[j, 1] = x
    @inbounds coords[j, 2] = px
    @inbounds coords[j, 3] = y
    @inbounds coords[j, 4] = py
    @inbounds coords[j, 5] = z
    @inbounds coords[j, 6] = d
end

# ============================================================
# Kernel: parameter sweep  (Use case 3)
# ============================================================
"""
One GPU thread processes one lattice configuration.

`in_r`     — `n_configs×6` initial coordinates (replicate if constant)
`out`      — `n_configs×6` output (written in-place)
`fparams` — shared `(N_GPU_FPARAMS, n_elems)` base parameters
`variation_index` — maps `(slot, element)` to a variation row
`varied_elements` — marks elements that require override lookup
`variation_values` — `(n_configs, n_variations)` selected parameter values
"""
@kernel function _gpu_param_sweep_kernel!(out,
                                           @Const(in_r),
                                           @Const(etypes),
                                           @Const(fparams),
                                           @Const(iparams),
                                           @Const(variation_index),
                                           @Const(varied_elements),
                                           @Const(variation_values),
                                           n_elems::Int32,
                                           beti)
    j = @index(Global, Linear)
    T = eltype(out)

    x  = @inbounds in_r[j, 1]
    px = @inbounds in_r[j, 2]
    y  = @inbounds in_r[j, 3]
    py = @inbounds in_r[j, 4]
    z  = @inbounds in_r[j, 5]
    d  = @inbounds in_r[j, 6]

    params = _SweepParameterView(fparams, variation_index, variation_values,
                                 Int32(j))
    x, px, y, py, z, d = _gpu_track_all_sweep(x, px, y, py, z, d,
                                                etypes, params, iparams,
                                                varied_elements,
                                                n_elems, T(beti))

    @inbounds out[j, 1] = x
    @inbounds out[j, 2] = px
    @inbounds out[j, 3] = y
    @inbounds out[j, 4] = py
    @inbounds out[j, 5] = z
    @inbounds out[j, 6] = d
end

# ============================================================
# Core tracking loop (called by both kernels)
# ============================================================

@inline function _gpu_track_all(x::T, px::T, y::T, py::T, z::T, d::T,
                                  etypes, fparams, iparams,
                                  n_elems::Int32, beti::T) where T
    x, px, y, py, z, d, _ = _gpu_track_all(x, px, y, py, z, d, etypes, fparams, iparams,
                                            n_elems, beti, nothing, nothing)
    return x, px, y, py, z, d
end

@inline function _gpu_track_all(x::T, px::T, y::T, py::T, z::T, d::T,
                                  etypes, fparams, iparams,
                                  n_elems::Int32, beti::T, q, sc) where T
    for i in Int32(1):n_elems
        x, px, y, py, z, d, q = _gpu_apply_elem(x, px, y, py, z, d,
                                                  etypes, fparams, iparams,
                                                  i, beti, q, sc)
        check_lost(SVector(x, px, y, py, z, d)) && return (_gpu_lost(T)..., _lost_rotation(q))
    end
    return x, px, y, py, z, d, q
end

# A particle can leave the limits and come back before the end of the line, so
# the loss has to be decided after each element, not on the final coordinates.
@inline _gpu_lost(::Type{T}) where T = (T(NaN), T(NaN), T(NaN), T(NaN), T(NaN), T(NaN))
@inline _lost_rotation(::Nothing) = nothing
@inline _lost_rotation(q::SVector{4,T}) where T = SVector(T(NaN), T(NaN), T(NaN), T(NaN))

@inline function _gpu_track_all_sweep(x::T, px::T, y::T, py::T, z::T, d::T,
                                       etypes, params, iparams, varied_elements,
                                       n_elems::Int32, beti::T) where T
    for i in Int32(1):n_elems
        if iszero(@inbounds varied_elements[i])
            x, px, y, py, z, d, _ = _gpu_apply_elem(
                x, px, y, py, z, d, etypes, params.base, iparams, i, beti, nothing, nothing)
        else
            x, px, y, py, z, d, _ = _gpu_apply_elem(
                x, px, y, py, z, d, etypes, params, iparams, i, beti, nothing, nothing)
        end
        check_lost(SVector(x, px, y, py, z, d)) && return _gpu_lost(T)
    end
    return x, px, y, py, z, d
end

# ============================================================
# Element dispatch (shared between both kernels)
# ============================================================

@inline function _gpu_apply_elem(x::T, px::T, y::T, py::T, z::T, d::T,
                                   etypes, fparams, iparams,
                                   i::Int32, beti::T, q, sc) where T
    etype  = @inbounds etypes[i]
    L      = @inbounds fparams[1, i]
    nsteps = @inbounds iparams[1, i]

    if etype == GPU_DRIFT
        x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L, beti)

    elseif etype == GPU_MARKER
        # no-op

    elseif etype == GPU_PATCH
        # Reuse the scalar kernel: an unnamed Patch is an isbits struct and the
        # SVector round trip is free inside the kernel.
        patch = Patch{T, Nothing}(
            nothing,
            @inbounds(fparams[2, i]),
            @inbounds(fparams[3, i]),
            @inbounds(fparams[4, i]),
            @inbounds(fparams[5, i]),
            @inbounds(fparams[6, i]),
            @inbounds(fparams[7, i]),
            @inbounds(fparams[8, i]),
        )
        r = pass!(patch, SVector{6,T}(x, px, y, py, z, d), beti)
        x = r[1]; px = r[2]; y = r[3]; py = r[4]; z = r[5]; d = r[6]
        q = _gpu_spin(_spin_patch, q, patch)

    elseif etype == GPU_QUAD || etype == GPU_SEXT || etype == GPU_OCT
        k   = @inbounds fparams[2, i]
        pa0 = @inbounds fparams[3, i]; pa1 = @inbounds fparams[4, i]
        pa2 = @inbounds fparams[5, i]; pa3 = @inbounds fparams[6, i]
        pb0 = @inbounds fparams[7, i]
        pb1 = @inbounds fparams[8, i] + (etype == GPU_QUAD ? k       : zero(T))
        pb2 = @inbounds fparams[9, i] + (etype == GPU_SEXT ? k/T(2)  : zero(T))
        pb3 = @inbounds fparams[10,i] + (etype == GPU_OCT  ? k/T(6)  : zero(T))
        x, px, y, py, z, d, q = _gpu_symp4(x, px, y, py, z, d, L, beti,
                                             pa0, pa1, pa2, pa3,
                                             pb0, pb1, pb2, pb3, nsteps, q, sc)

    elseif etype == GPU_SBEND
        angle  = @inbounds fparams[2, i]
        e1     = @inbounds fparams[3, i]; e2    = @inbounds fparams[4, i]
        fint1  = @inbounds fparams[5, i]; fint2 = @inbounds fparams[6, i]
        gap    = @inbounds fparams[7, i]
        # Curvature is DERIVED from the angle and length actually in force for
        # this element, so a parameter sweep of `angle` (slot 2) or `L`
        # (slot 1) stays self-consistent. Reading a separately stored `irho`
        # here made angle sweeps silently track the unswept curvature.
        irho   = L > zero(T) ? angle / L : zero(T)
        pa0    = @inbounds fparams[9, i];  pa1 = @inbounds fparams[10,i]
        pa2    = @inbounds fparams[11,i];  pa3 = @inbounds fparams[12,i]
        pb0    = @inbounds fparams[13,i];  pb1 = @inbounds fparams[14,i]
        pb2    = @inbounds fparams[15,i];  pb3 = @inbounds fparams[16,i]
        fringe_e = @inbounds fparams[17,i]
        fringe_x = @inbounds fparams[18,i]

        if fringe_e != zero(T)
            x, px, y, py, z, q = _gpu_edge(edge_fringe_entrance, x, px, y, py, z, d,
                                            irho, e1, fint1, gap, fringe_e, beti,
                                            pa0, pb0, one(T), q, sc)
        end
        x, px, y, py, z, d, q = _gpu_symp4_bend(x, px, y, py, z, d, L, beti,
                                                  pa0, pa1, pa2, pa3,
                                                  pb0, pb1, pb2, pb3,
                                                  irho, nsteps, q, sc)
        if fringe_x != zero(T)
            x, px, y, py, z, q = _gpu_edge(edge_fringe_exit, x, px, y, py, z, d,
                                            irho, e2, fint2, gap, fringe_x, beti,
                                            pa0, pb0, -one(T), q, sc)
        end

    elseif etype == GPU_RFCAV
        volt   = @inbounds fparams[2, i]
        freq   = @inbounds fparams[3, i]
        lag    = @inbounds fparams[4, i]
        energy = @inbounds fparams[5, i]
        philag = @inbounds fparams[7, i]
        charge = @inbounds fparams[8, i]
        fringe_e = @inbounds fparams[9, i]
        fringe_x = @inbounds fparams[10, i]
        powered = energy > zero(T)
        p0c = energy / beti                          # P0*c = β0 E0, `energy` is total
        v   = powered ? charge * volt / p0c : zero(T)
        k   = T(2*pi) * freq / T(2.99792458e8)
        if powered && fringe_e != zero(T)
            phase = -T(2*pi) * freq * (z + lag) / T(2.99792458e8) - philag
            dpx, dpy, dz, dd = _rf_edge_kick(x, y, d, phase, v, k, L, one(T), beti)
            q = _gpu_spin(_spin_electric_kick, q, px, py, dpx, dpy, d + dd, sc)
            px += dpx; py += dpy; z += dz; d += dd
        end
        if L > zero(T)
            x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L/T(2), beti)
        end
        if powered
            phase = -T(2*pi) * freq * (z + lag) / T(2.99792458e8) - philag
            edges = fringe_e != zero(T) || fringe_x != zero(T)
            dpx, dpy, dz, dd = _rf_gap_kick(x, y, d, phase, v, k, edges, beti)
            q = _gpu_spin(_spin_cavity_kick, q, px, py, d, dpx, dpy, dd, edges, sc)
            px += dpx; py += dpy; z += dz; d += dd
        end
        if L > zero(T)
            x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L/T(2), beti)
        end
        if powered && fringe_x != zero(T)
            phase = -T(2*pi) * freq * (z + lag) / T(2.99792458e8) - philag
            dpx, dpy, dz, dd = _rf_edge_kick(x, y, d, phase, v, k, L, -one(T), beti)
            q = _gpu_spin(_spin_electric_kick, q, px, py, dpx, dpy, d + dd, sc)
            px += dpx; py += dpy; z += dz; d += dd
        end

    elseif etype == GPU_CORR
        xkick  = @inbounds fparams[2, i]
        ykick  = @inbounds fparams[3, i]
        momentum = _gpu_sqrt(one(T) + T(2)*d*beti + d*d)
        p_norm = one(T) / momentum
        momentum_jacobian = (beti + d) * p_norm
        NormL  = L * p_norm
        z  = z - _slip_dz(L, d, beti, momentum) - momentum_jacobian * NormL * p_norm *
                 (xkick*xkick/T(3) + ykick*ykick/T(3) +
                  px*px + py*py + px*xkick + py*ykick) / T(2)
        x  = x  + NormL * (px + xkick/T(2))
        y  = y  + NormL * (py + ykick/T(2))
        q = _gpu_spin(_spin_kick, q, px, py, px + xkick, py + ykick, d, sc)
        px = px + xkick
        py = py + ykick

    elseif etype == GPU_SOL
        ks = @inbounds fparams[2, i]
        r0 = SVector{6,T}(x, px, y, py, z, d)
        x, px, y, py, z, d = _gpu_solenoid(x, px, y, py, z, d, L, ks, beti)
        if ks != zero(T)
            q = _gpu_spin(_spin_solenoid, q, r0, SVector{6,T}(x, px, y, py, z, d), ks, L, sc)
        end

    elseif etype == GPU_THIN
        pa0 = @inbounds fparams[2, i]; pa1 = @inbounds fparams[3, i]
        pa2 = @inbounds fparams[4, i]; pa3 = @inbounds fparams[5, i]
        pb0 = @inbounds fparams[6, i]; pb1 = @inbounds fparams[7, i]
        pb2 = @inbounds fparams[8, i]; pb3 = @inbounds fparams[9, i]
        if L != zero(T)
            x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L/T(2), beti)
        end
        px1, py1 = _gpu_strkick(px, py, x, y,
                                 pa0, pa1, pa2, pa3,
                                 pb0, pb1, pb2, pb3, one(T))
        q = _gpu_spin(_spin_kick, q, px, py, px1, py1, d, sc)
        px, py = px1, py1
        if L != zero(T)
            x, px, y, py, z, d = _gpu_drift(x, px, y, py, z, d, L/T(2), beti)
        end

    elseif etype == GPU_BEAMBEAM
        # Same Bassetti-Erskine kernel as the scalar path (pure arithmetic).
        amplitude = @inbounds fparams[2, i]
        sx  = @inbounds fparams[3, i]; sy = @inbounds fparams[4, i]
        xo  = @inbounds fparams[5, i]; yo = @inbounds fparams[6, i]
        Ex, Ey = gaussian_beam_field(x - xo, y - yo, sx, sy)
        q = _gpu_spin(_spin_strong_beam, q, px, py, amplitude * Ex, amplitude * Ey, d, one(T), sc)
        px += amplitude * Ex
        py += amplitude * Ey
    end  # GPULattice construction guarantees a supported element type code.

    return x, px, y, py, z, d, q
end

# ============================================================
# Parameter extraction: Julia element → (type_code, fvec, ivec)
# ============================================================

function _gpu_elem_type(elem)::Int32
    elem isa Drift         && return GPU_DRIFT
    elem isa Marker        && return GPU_MARKER
    elem isa Quadrupole    && return GPU_QUAD
    elem isa Sextupole     && return GPU_SEXT
    elem isa Octupole      && return GPU_OCT
    elem isa SBend         && return GPU_SBEND
    elem isa RFCavity      && return GPU_RFCAV
    elem isa Corrector     && return GPU_CORR
    elem isa Solenoid      && return GPU_SOL
    elem isa ThinMultipole && return GPU_THIN
    elem isa Patch         && return GPU_PATCH
    elem isa StrongThinGaussianBeam && return GPU_BEAMBEAM
    throw(ArgumentError("GPU tracking does not support $(typeof(elem))"))
end

function _validate_gpu_element(elem)
    for field in (:t1, :t2, :r1, :r2, :r_apertures, :e_apertures, :kick_angle)
        if hasproperty(elem, field) && !iszero(getproperty(elem, field))
            throw(ArgumentError("GPU tracking does not support nonzero `$field` for $(typeof(elem))"))
        end
    end
    for field in (:rad, :fringe_entrance, :fringe_exit,
                  :fringe_quad_entrance, :fringe_quad_exit)
        elem isa RFCavity && continue                 # its edges are in the kernel
        if hasproperty(elem, field) && !iszero(getproperty(elem, field))
            throw(ArgumentError("GPU tracking does not support `$field` for $(typeof(elem))"))
        end
    end
    return nothing
end

function _gpu_fparams(::Type{T}, elem) where T
    fp = zeros(T, N_GPU_FPARAMS)
    et = _gpu_elem_type(elem)

    if et == GPU_DRIFT || et == GPU_MARKER
        fp[1] = T(hasproperty(elem, :L) ? elem.L : 0)

    elseif et == GPU_QUAD
        fp[1] = T(elem.L);  fp[2] = elem.max_order >= 1 ? T(elem.k1) : zero(T)
        for k in 1:4
            active = k - 1 <= elem.max_order
            fp[2+k] = active ? T(elem.polynom_a[k]) : zero(T)
            fp[6+k] = active && k != 2 ? T(elem.polynom_b[k]) : zero(T)
        end

    elseif et == GPU_SEXT
        fp[1] = T(elem.L);  fp[2] = elem.max_order >= 2 ? T(elem.k2) : zero(T)
        for k in 1:4
            active = k - 1 <= elem.max_order
            fp[2+k] = active ? T(elem.polynom_a[k]) : zero(T)
            fp[6+k] = active && k != 3 ? T(elem.polynom_b[k]) : zero(T)
        end

    elseif et == GPU_OCT
        fp[1] = T(elem.L);  fp[2] = elem.max_order >= 3 ? T(elem.k3) : zero(T)
        for k in 1:4
            active = k - 1 <= elem.max_order
            fp[2+k] = active ? T(elem.polynom_a[k]) : zero(T)
            fp[6+k] = active && k != 4 ? T(elem.polynom_b[k]) : zero(T)
        end

    elseif et == GPU_SBEND
        L = T(elem.L)
        fp[1]  = L
        fp[2]  = T(elem.angle)
        fp[3]  = T(elem.e1);   fp[4]  = T(elem.e2)
        fp[5]  = T(hasproperty(elem, :fint1) ? elem.fint1 : 0)
        fp[6]  = T(hasproperty(elem, :fint2) ? elem.fint2 : 0)
        fp[7]  = T(hasproperty(elem, :gap)   ? elem.gap   : 0)
        fp[8]  = L > zero(T) ? T(elem.angle) / L : zero(T)  # derived; see layout note
        for k in 1:4
            active = k - 1 <= elem.max_order
            fp[8+k]  = active ? T(elem.polynom_a[k]) : zero(T)
            fp[12+k] = active ? T(elem.polynom_b[k]) : zero(T)
        end
        fp[17] = T(hasproperty(elem, :fringe_bend_entrance) ? elem.fringe_bend_entrance : 0)
        fp[18] = T(hasproperty(elem, :fringe_bend_exit)     ? elem.fringe_bend_exit     : 0)

    elseif et == GPU_RFCAV
        fp[1] = T(elem.L)
        fp[2] = T(elem.volt);  fp[3] = T(elem.freq)
        fp[4] = T(elem.lag);   fp[5] = T(elem.energy)
        fp[6] = T(hasproperty(elem, :h)      ? elem.h      : 0)
        fp[7] = T(hasproperty(elem, :philag) ? elem.philag : 0)
        fp[8] = T(hasproperty(elem, :charge) ? elem.charge : 1)
        fp[9]  = T(elem.fringe_entrance)
        fp[10] = T(elem.fringe_exit)

    elseif et == GPU_CORR
        fp[1] = T(elem.L)
        fp[2] = T(elem.xkick);  fp[3] = T(elem.ykick)

    elseif et == GPU_SOL
        fp[1] = T(elem.L);  fp[2] = T(elem.ks)

    elseif et == GPU_THIN
        fp[1] = T(elem.L)
        for k in 1:4
            active = k - 1 <= elem.max_order
            fp[1+k] = active ? T(elem.polynom_a[k]) : zero(T)
            fp[5+k] = active ? T(elem.polynom_b[k]) : zero(T)
        end

    elseif et == GPU_BEAMBEAM
        fp[1] = zero(T)
        fp[2] = T(elem.amplitude)
        fp[3] = T(elem.rmssizex); fp[4] = T(elem.rmssizey)
        fp[5] = T(elem.xoffset);  fp[6] = T(elem.yoffset)

    elseif et == GPU_PATCH
        fp[2] = T(elem.x_offset)
        fp[3] = T(elem.y_offset)
        fp[4] = T(elem.z_offset)
        fp[5] = T(elem.x_pitch)
        fp[6] = T(elem.y_pitch)
        fp[7] = T(elem.tilt)
        fp[8] = T(elem.t_offset)
    end

    return fp
end

function _gpu_iparams(elem)
    ip = ones(Int32, N_GPU_IPARAMS)  # default: 1 step
    if hasproperty(elem, :num_int_steps)
        ip[1] = Int32(max(1, elem.num_int_steps))
    end
    if hasproperty(elem, :max_order)
        ip[2] = Int32(elem.max_order)
    else
        ip[2] = Int32(3)
    end
    return ip
end

# ============================================================
# GPULattice constructor
# ============================================================

"""
    GPULattice(lat::Lattice, beam::Beam = Beam(1e9); dtype = Float32) -> GPULattice

Convert a CPU `Lattice` to a `GPULattice` using `dtype` for all float
parameters.  The result lives in CPU arrays and can be moved to a GPU
device with `Adapt.adapt(array_type, gl)`.

Metal requires `dtype = Float32`.  CUDA supports `Float32` or `Float64`.
"""
function GPULattice(lat::Lattice, beam::Beam = Beam(1e9); dtype::Type{T} = Float32) where T
    elems = lat.elements
    n     = length(elems)

    etypes_v  = Vector{Int32}(undef, n)
    fparams_m = zeros(T,     N_GPU_FPARAMS, n)
    iparams_m = zeros(Int32, N_GPU_IPARAMS, n)

    for (i, elem) in enumerate(elems)
        elem isa TimeVaryingElement && throw(ArgumentError(
            "GPU tracking does not support time-varying elements",
        ))
        raw = _resolve_for_time(elem, TimeContext(0.0))
        _validate_gpu_element(raw)
        etypes_v[i] = _gpu_elem_type(raw)
        fp = _gpu_fparams(T, raw)
        ip = _gpu_iparams(raw)
        for k in 1:N_GPU_FPARAMS;  fparams_m[k, i] = fp[k];  end
        for k in 1:N_GPU_IPARAMS;  iparams_m[k, i] = ip[k];  end
    end

    return GPULattice(
        etypes_v, fparams_m, iparams_m, Int32(n), T(beti(beam)), lat.periodic,
        T(beam.beta * beam.gamma), T(beam.anomaly),
    )
end

# ============================================================
# ParamSweepLattice constructor
# ============================================================

"""
    ParamSweepLattice(gl::GPULattice, variations; mode=:aligned)

Build a parameter sweep from a base `GPULattice` by varying selected
float parameter slots.

`variations` is a vector of `(elem_idx, param_slot, values)` tuples where
`values` is a vector/array of parameter values.

- `mode=:aligned` associates values with the same index and requires equal
  lengths. This supports Monte Carlo trials and correlated scans.
- `mode=:cartesian` forms the Cartesian product of the variation vectors.

The base `18 × M` parameter table is shared. Only an `N × K` matrix of varied
values, an `18 × M` integer lookup, and an `M`-entry element mask are allocated,
where `K` is the number of varied parameters and `N` is the number of
configurations.

## Float parameter slots for common elements

| Element  | Slot | Meaning              |
|----------|------|----------------------|
| Quad     |  1   | `L`                  |
| Quad     |  2   | `k1`                 |
| Sext     |  2   | `k2`                 |
| SBend    |  2   | `angle` (curvature follows automatically) |
| StrongThinGaussianBeam | 2 | `amplitude` (N r0 q q / γ)   |
| StrongThinGaussianBeam | 3, 4 | `rmssizex`, `rmssizey`    |
| StrongThinGaussianBeam | 5, 6 | `xoffset`, `yoffset`      |
| RFCavity |  2   | `volt` (V)           |
| RFCavity |  3   | `freq` (Hz)          |

## Example

```julia
# Scan quad QF over 1000 k1 values.
ps = ParamSweepLattice(gl, [(qf_idx, 2, k1_range)])

# Scan every QF/QD combination.
ps = ParamSweepLattice(
    gl,
    [(qf_idx, 2, qf_values), (qd_idx, 2, qd_values)];
    mode=:cartesian,
)
```
"""
function ParamSweepLattice(gl::GPULattice{T}, variations;
                           mode::Symbol=:aligned) where T
    mode in (:aligned, :cartesian) ||
        throw(ArgumentError("mode must be :aligned or :cartesian"))
    isempty(variations) &&
        throw(ArgumentError("at least one parameter variation is required"))

    n_elements = Int(gl.n_elems)
    n_variations = length(variations)
    n_variations <= typemax(Int32) ||
        throw(ArgumentError("too many parameter variations"))

    value_vectors = Vector{Vector{T}}(undef, n_variations)
    lengths = Vector{Int}(undef, n_variations)
    variation_index_cpu = zeros(Int32, Int(N_GPU_FPARAMS), n_elements)
    varied_elements_cpu = zeros(Int32, n_elements)
    element_types = Array(gl.elem_types)   # host copy for validation

    for (variation, entry) in enumerate(variations)
        length(entry) == 3 ||
            throw(ArgumentError("each variation must be (element, slot, values)"))
        element, slot, values = entry
        element isa Integer ||
            throw(ArgumentError("variation element index must be an integer"))
        slot isa Integer ||
            throw(ArgumentError("variation parameter slot must be an integer"))
        1 <= element <= n_elements ||
            throw(BoundsError(gl.elem_types, element))
        1 <= slot <= N_GPU_FPARAMS ||
            throw(BoundsError(gl.fparams, (slot, element)))
        iszero(variation_index_cpu[slot, element]) ||
            throw(ArgumentError("parameter slot $slot of element $element is varied more than once"))
        # Slot 8 of a bend holds the derived curvature angle/L, which the kernel
        # recomputes from slots 2 and 1. Sweeping it would have no effect on the
        # tracked orbit, so reject it instead of returning unswept results.
        if element_types[element] == GPU_SBEND && slot == 8
            throw(ArgumentError(
                "slot 8 (irho) of bend element $element is derived from the " *
                "angle and length; sweep slot 2 (angle) or slot 1 (L) instead"))
        end

        vals = vec(T.(Array(values)))
        isempty(vals) &&
            throw(ArgumentError("parameter variation values must be nonempty"))
        value_vectors[variation] = vals
        lengths[variation] = length(vals)
        variation_index_cpu[slot, element] = Int32(variation)
        varied_elements_cpu[element] = one(Int32)
    end

    if mode === :aligned
        all(==(first(lengths)), lengths) ||
            throw(DimensionMismatch("all aligned variation vectors must have the same length"))
        n_configs = first(lengths)
        variation_values_cpu = Matrix{T}(undef, n_configs, n_variations)
        for variation in 1:n_variations
            variation_values_cpu[:, variation] .= value_vectors[variation]
        end
    else
        n_configs = prod(lengths; init=1)
        n_configs > 0 ||
            throw(ArgumentError("Cartesian parameter grid is empty"))
        variation_values_cpu = Matrix{T}(undef, n_configs, n_variations)
        for (config, index) in enumerate(CartesianIndices(Tuple(lengths)))
            for variation in 1:n_variations
                variation_values_cpu[config, variation] =
                    value_vectors[variation][index[variation]]
            end
        end
    end
    n_configs <= typemax(Int32) ||
        throw(ArgumentError("number of parameter configurations exceeds Int32 capacity"))

    backend = KernelAbstractions.get_backend(gl.fparams)
    variation_index = KernelAbstractions.allocate(
        backend, Int32, size(variation_index_cpu))
    varied_elements = KernelAbstractions.allocate(
        backend, Int32, size(varied_elements_cpu))
    variation_values = KernelAbstractions.allocate(
        backend, T, size(variation_values_cpu))
    copyto!(variation_index, variation_index_cpu)
    copyto!(varied_elements, varied_elements_cpu)
    copyto!(variation_values, variation_values_cpu)

    return ParamSweepLattice(
        gl.elem_types,
        gl.fparams,
        gl.iparams,
        variation_index,
        varied_elements,
        variation_values,
        gl.n_elems,
        Int32(n_configs),
        Int32(n_variations),
        gl.beti,
    )
end

# ============================================================
# gpu_adapt  —  builds CPUGPULattice; extensions override for GPU devices
# ============================================================

"""
    gpu_adapt(lat::Lattice, beam::Beam = Beam(1e9);
              dtype = Float32) -> GPULattice (CPU arrays)

Build a `GPULattice` on the CPU.  Use `batch_linepass!` to track on CPU
(multi-threaded), or let the Metal/CUDA extensions provide a device-side
version.

To get a device-ready lattice:
```julia
# Metal (Float32)
using TrackPad, Metal
gl_metal = gpu_adapt(lat, beam, MetalBackend())

# CUDA (Float64)
using TrackPad, CUDA
gl_cuda  = gpu_adapt(lat, beam, CUDABackend(); dtype=Float64)
```
"""
function gpu_adapt(lat::Lattice, beam::Beam = Beam(1e9);
                   dtype::Type{T} = Float32) where T
    return GPULattice(lat, beam; dtype = dtype)
end

# Overload with explicit backend (extensions may specialise this)
function gpu_adapt(lat::Lattice, beam::Beam, backend;
                   dtype::Type{T} = Float32) where T
    return GPULattice(lat, beam; dtype = dtype)
end


# ============================================================
# batch_linepass!  (Use case 1)
# ============================================================

_batch_workgroup(backend) =
    backend isa KernelAbstractions.CPU ? 32 : 256

"""
    track!(coords::AbstractMatrix, gl::GPULattice; nturns = 1) -> coords

Track `N` particles through a packed [`GPULattice`](@ref) for `nturns` turns.

`coords` is an `N x 6` matrix **on the same device** as `gl`. It is modified
**in-place** and returned.

- On Metal: `coords` should be `MtlArray{Float32, 2}`.
- On CUDA:  `coords` should be `CuArray{Float64, 2}` or `CuArray{Float32, 2}`.
- On CPU:   `coords` can be any `Matrix{T}`.

Lost particles are written back as `NaN` (all 6 coordinates), as they are by
[`track!`](@ref) on a `Lattice`: the coordinate limits are checked after every
element. More than one turn requires a periodic
`GPULattice`. `batch_linepass!(coords, gl, nturns)` is the positional
spelling.

# Enzyme

Forward and reverse mode on CPU arrays, with respect to the coordinates and the lattice:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
bunch = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
f(k) = sum(abs2, track!(copy(bunch), GPULattice(fodo(k), Beam(3e9); dtype=Float64); nturns=10)[:, 1])
gradient(set_runtime_activity(Forward), f, [1.2, -1.2])[1]      # ∂(Σx²)/∂k
```

Reverse mode compiles for about a minute. On a GPU use [`batch_jacobian!`](@ref).
"""
function track!(coords::AbstractMatrix{T}, gl::GPULattice{T};
                nturns::Integer=1) where T
    nturns >= 0 || throw(ArgumentError("nturns must be nonnegative"))
    nturns <= 1 || gl.periodic || throw(ArgumentError(
        "track!: tracking $(nturns) turns requires a periodic GPULattice",
    ))
    _check_bunch(coords, "track!")
    n_particles = Int32(size(coords, 1))
    backend = get_backend(coords)
    kernel = _gpu_linepass_kernel!(backend, _batch_workgroup(backend))
    for _ in 1:nturns
        kernel(coords, gl.elem_types, gl.fparams, gl.iparams,
               gl.n_elems, gl.beti;
               ndrange = n_particles)
        KernelAbstractions.synchronize(backend)
    end
    return coords
end

"""
    batch_linepass!(coords, gl::GPULattice, nturns = 1) -> coords

Positional spelling of [`track!(coords, gl; nturns)`](@ref track!).

# Enzyme

Forward and reverse mode on CPU arrays:

```julia
using Enzyme
gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0)]), Beam(3e9); dtype=Float64)
f(r) = batch_linepass!(copy(r), gl)[1, 1]
gradient(set_runtime_activity(Forward), f, [1e-3 0.0 0.0 0.0 0.0 0.0])[1]      # ∂x/∂(x, px, y, py, z, δE)
```

For the derivatives of all coordinates of many particles use [`batch_jacobian!`](@ref).
"""
batch_linepass!(coords::AbstractMatrix{T}, gl::GPULattice{T},
                nturns::Integer = 1) where T = track!(coords, gl; nturns=nturns)

# ============================================================
# Spin
# ============================================================

@inline _load(a, j, ::Val{N}) where N = SVector(ntuple(k -> (@inbounds a[j, k]), Val(N)))
@inline function _store!(a, j, v::SVector{N}) where N
    Base.Cartesian.@nexprs 6 k -> (k <= N && (@inbounds a[j, k] = v[k]))
    return nothing
end

# One turn of one particle with the rotation of its spin, both NaN for a lost particle.
@inline function _gpu_spin_turn(r::SVector{6,T}, q, etypes, fparams, iparams, n_elems::Int32,
                                sc::SpinContext{T}) where T
    x, px, y, py, z, d, q = _gpu_track_all(r[1], r[2], r[3], r[4], r[5], r[6], etypes,
                                            fparams, iparams, n_elems, sc.beti, q, sc)
    return SVector(x, px, y, py, z, d), _renormalize(q)
end

@kernel function _gpu_spin_kernel!(coords, spins, @Const(etypes), @Const(fparams),
                                   @Const(iparams), n_elems::Int32, sc)
    j = @index(Global, Linear)
    q = _identity_rotation(sc.beti)
    r, q = _gpu_spin_turn(_load(coords, j, Val(6)), q, etypes, fparams, iparams, n_elems, sc)
    _store!(coords, j, r)
    _store!(spins, j, _rotate_vector(q, _load(spins, j, Val(3))))
end

function _spin_context(gl::GPULattice{T}) where T
    isfinite(gl.anomaly) || throw(ArgumentError(
        "the anomalous magnetic moment of the particle is not known; build the GPULattice " *
        "with Beam(...; anomaly=(g-2)/2)"))
    return SpinContext(gl.beti, gl.betagamma, gl.anomaly, nothing)
end

"""
    track_spin!(coords, spins, gl::GPULattice; nturns = 1) -> (coords, spins)

Track an `N x 6` matrix of coordinates and an `N x 3` matrix of spins through a packed
[`GPULattice`](@ref), in place. Both live on the device of `gl`; build it with
[`gpu_adapt`](@ref) from a `Beam` whose `anomaly` is known.

The orbit is that of [`track!`](@ref)`(coords, gl)` up to rounding, and the spin follows the same
model as on the CPU for every element that the packed lattice supports, beam-beam lenses included.
Radiation, and with it spin flips, is not available on the GPU.

# Enzyme

Forward and reverse mode on CPU arrays, not on a GPU:

```julia
using Enzyme
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
bunch = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
spins = [0.0 0.0 1.0; 0.0 1.0 0.0]
packed(k) = GPULattice(ring(k), Beam(3e9); dtype=Float64)
f(k) = sum(track_spin!(copy(bunch), copy(spins), packed(k); nturns=10)[2][:, 2])
gradient(set_runtime_activity(Forward), f, [1.2, 1e-4])[1]      # ∂(ΣS_y)/∂k
```

Reverse mode compiles for minutes.
"""
function track_spin!(coords::AbstractMatrix{T}, spins::AbstractMatrix{T}, gl::GPULattice{T};
                     nturns::Integer=1) where T
    nturns >= 0 || throw(ArgumentError("nturns must be nonnegative"))
    nturns <= 1 || gl.periodic || throw(ArgumentError(
        "track_spin!: tracking $(nturns) turns requires a periodic GPULattice"))
    n = size(coords, 1)
    _check_bunch(coords, "track_spin!")
    size(spins) == (n, 3) ||
        throw(ArgumentError("spins must be a $n x 3 matrix, got $(size(spins))"))
    backend = get_backend(coords)
    kernel = _gpu_spin_kernel!(backend, _batch_workgroup(backend))
    sc = _spin_context(gl)
    for _ in 1:nturns
        kernel(coords, spins, gl.elem_types, gl.fparams, gl.iparams, gl.n_elems, sc; ndrange=n)
        KernelAbstractions.synchronize(backend)
    end
    return coords, spins
end

# First pass of the invariant spin field: `sums` accumulates n0 carried back to the start,
# with the weights of the whole average (1:3) and of its first half (4:6).
@kernel function _gpu_field_kernel!(coords, rotations, sums, @Const(etypes), @Const(fparams),
                                    @Const(iparams), n_elems::Int32, sc, n0, weight, weight_half)
    j = @index(Global, Linear)
    q = _load(rotations, j, Val(4))
    back = _rotate_vector(_quaternion_inverse(q), n0)
    a = _load(sums, j, Val(6))
    _store!(sums, j, SVector(a[1] + weight * back[1], a[2] + weight * back[2], a[3] + weight * back[3],
                             a[4] + weight_half * back[1], a[5] + weight_half * back[2],
                             a[6] + weight_half * back[3]))
    r, q = _gpu_spin_turn(_load(coords, j, Val(6)), q, etypes, fparams, iparams, n_elems, sc)
    _store!(coords, j, r)
    _store!(rotations, j, q)
end

# Second pass, with the field at the start known: `sums` accumulates ⟨n⟩ (1:3) and the phase
# advance per turn (4); (5) keeps the angle of the turn before.
@kernel function _gpu_tune_kernel!(coords, rotations, sums, @Const(field), @Const(etypes),
                                   @Const(fparams), @Const(iparams), n_elems::Int32, sc, e,
                                   expected, weight, first_turn::Bool)
    j = @index(Global, Linear)
    T = eltype(coords)
    q = _load(rotations, j, Val(4))
    n = _load(field, j, Val(3))
    start = normalize(e - dot(e, n) * n)
    nk, angle = _precession_angle(q, n, start, e)
    a = _load(sums, j, Val(6))
    turned = angle - a[5] - expected
    turned -= T(2pi) * round(turned / T(2pi))
    advance = first_turn ? a[4] : a[4] + weight * (expected + turned)
    _store!(sums, j, SVector(a[1] + weight * nk[1], a[2] + weight * nk[2], a[3] + weight * nk[3],
                             advance, angle, a[6]))
    r, q = _gpu_spin_turn(_load(coords, j, Val(6)), q, etypes, fparams, iparams, n_elems, sc)
    _store!(coords, j, r)
    _store!(rotations, j, q)
end

"""
    invariant_spin_field(gl::GPULattice, coords, on_orbit::SpinResult; nturns=2048)
        -> (; n, tune, plim, error, nturns)

The invariant spin field at the rows of `coords`, an `N x 6` matrix on the device of `gl`, by
stroboscopic averaging over `nturns` turns on the device. `on_orbit` is the result of
[`closed_orbit_spin`](@ref) for the same lattice and beam. The results are host arrays with the
meaning they have for a [`Lattice`](@ref); `coords` is not changed.

The number of turns is fixed. `error` is the difference between the field from all turns and that
from the first half of them; repeat with more turns where it is too large.

```julia
on_orbit = closed_orbit_spin(ring, beam)
gl = gpu_adapt(ring, beam, CUDABackend(); dtype = Float64)
f = invariant_spin_field(gl, CuArray(coords), on_orbit; nturns = 4096)
```

# Enzyme

Forward and reverse mode on CPU arrays, not on a GPU:

```julia
using Enzyme
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
bunch = [1e-4 0.0 1e-4 0.0 0.0 0.0]
function f(k)
    lat, beam = ring(k), Beam(3e9)
    packed = GPULattice(lat, beam; dtype=Float64)
    return invariant_spin_field(packed, bunch, closed_orbit_spin(lat, beam); nturns=1024).n[1, 3]
end
gradient(set_runtime_activity(Forward), f, [1.2, 1e-4])[1]      # [∂nₛ/∂k1, ∂nₛ/∂kick]
```

Reverse mode compiles for about five minutes; the method for a [`Lattice`](@ref) is faster to
compile.
"""
function invariant_spin_field(gl::GPULattice{T}, coords::AbstractMatrix{T}, on_orbit::SpinResult;
                              nturns::Integer=2048) where T
    gl.periodic || throw(ArgumentError("invariant_spin_field requires a periodic GPULattice"))
    nturns >= 32 || throw(ArgumentError("nturns must be at least 32"))
    _check_bunch(coords, "invariant_spin_field")
    n = size(coords, 1)
    backend = get_backend(coords)
    group = _batch_workgroup(backend)
    sc = _spin_context(gl)
    n0 = SVector{3,T}(on_orbit.n0[1, :])
    half = nturns ÷ 2
    weights = T.(_average_weights(Float64, Int(nturns)))
    weights_half = [T.(_average_weights(Float64, Int(half))); zeros(T, nturns - half)]
    rotations = KernelAbstractions.allocate(backend, T, n, 4)
    sums = KernelAbstractions.allocate(backend, T, n, 6)
    at = similar(coords)

    function restart!()
        copyto!(at, coords)
        fill!(rotations, zero(T))
        fill!(view(rotations, :, 1), one(T))
        fill!(sums, zero(T))
    end
    restart!()
    average! = _gpu_field_kernel!(backend, group)
    for k in 1:nturns
        average!(at, rotations, sums, gl.elem_types, gl.fparams, gl.iparams, gl.n_elems, sc, n0,
                 weights[k], weights_half[k]; ndrange=n)
        KernelAbstractions.synchronize(backend)
    end
    raw = Array(sums)
    field = Matrix{T}(undef, n, 3)
    change = Vector{T}(undef, n)
    for i in 1:n
        whole = normalize(SVector{3,T}(raw[i, 1], raw[i, 2], raw[i, 3]))
        field[i, :] = whole
        change[i] = norm(whole - normalize(SVector{3,T}(raw[i, 4], raw[i, 5], raw[i, 6])))
    end

    on_device = KernelAbstractions.allocate(backend, T, n, 3)
    copyto!(on_device, field)
    restart!()
    advance! = _gpu_tune_kernel!(backend, group)
    expected = -T(2pi) * T(on_orbit.tune)
    for k in 1:nturns
        advance!(at, rotations, sums, on_device, gl.elem_types, gl.fparams, gl.iparams,
                 gl.n_elems, sc, _across(n0), expected, weights[k], k == 1; ndrange=n)
        KernelAbstractions.synchronize(backend)
    end
    raw = Array(sums)
    tune = [mod(-raw[i, 4] / (one(T) - weights[1]) / T(2pi), one(T)) for i in 1:n]
    plim = [norm(SVector{3,T}(raw[i, 1], raw[i, 2], raw[i, 3])) for i in 1:n]
    return (; n=field, tune=tune, plim=plim, error=change, nturns=Int(nturns))
end

# ============================================================
# param_sweep_linepass!  (Use case 3)
# ============================================================

"""
    param_sweep_linepass!(out::AbstractMatrix, in_r::AbstractMatrix,
                           ps::ParamSweepLattice) -> out

Track particles through N different lattice configurations simultaneously.

- `in_r`  — `N_configs × 6` initial coordinates (same device as `ps`)
- `out`   — `N_configs × 6` output (modified in-place); `NaN` where the particle is lost
- `ps`    — `ParamSweepLattice` with N configurations

If all configurations start from the same particle, replicate:
```julia
in_r = repeat(r0', n_configs, 1)   # or use MtlArray(repeat(...))
```

# Enzyme

Forward and reverse mode on CPU arrays, with respect to the coordinates and the varied
values. Reverse mode compiles for about five minutes:

```julia
using Enzyme
gl = GPULattice(Lattice(AbstractElement[Quadrupole(0.25, 1.2), Drift(1.0)]), Beam(3e9); dtype=Float64)
in_r = repeat([1e-3 0.0 0.0 0.0 0.0 0.0], 3)
f(k) = sum(abs2, param_sweep_linepass!(similar(in_r), in_r, ParamSweepLattice(gl, [(1, 2, k)]))[:, 1])
gradient(set_runtime_activity(Forward), f, [1.1, 1.2, 1.3])[1]      # ∂(Σx²)/∂k
```
"""
function param_sweep_linepass!(out::AbstractMatrix{T},
                                 in_r::AbstractMatrix{T},
                                 ps::ParamSweepLattice{T}) where T
    n_configs = Int(ps.n_configs)
    size(in_r) == (n_configs, 6) ||
        throw(DimensionMismatch("in_r must have size N_configs×6"))
    size(out) == (n_configs, 6) ||
        throw(DimensionMismatch("out must have size N_configs×6"))
    backend   = get_backend(out)
    kernel    = _gpu_param_sweep_kernel!(backend, 256)
    kernel(out, in_r, ps.elem_types, ps.fparams, ps.iparams,
           ps.variation_index, ps.varied_elements, ps.variation_values,
           ps.n_elems, ps.beti;
           ndrange = n_configs)
    KernelAbstractions.synchronize(backend)
    return out
end

# ============================================================
# CPU multi-particle fallback  (no GPU needed)
# ============================================================

"""
    cpu_batch_linepass!(coords, lat, beam = Beam(1e9), nturns = 1;
                        time = 0, dt_turn = 0, turn = 0) -> coords

Positional spelling of [`track!(coords, lat, beam; nturns, threaded=true)`](@ref track!):
multi-threaded CPU tracking of a particle matrix, no GPU required.

# Enzyme

Forward and reverse mode. Copy the bunch inside the function, because it is overwritten:

```julia
using Enzyme
fodo(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0),
                                  Quadrupole(0.25, k[2]), Drift(1.0)]; periodic=true)
bunch = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
f(k) = sum(abs2, cpu_batch_linepass!(copy(bunch), fodo(k), Beam(3e9), 10)[:, 1])
gradient(set_runtime_activity(Reverse), f, [1.2, -1.2])[1]      # ∂(Σx²)/∂k
```
"""
cpu_batch_linepass!(coords::Matrix, lat::Lattice, beam::Beam = Beam(1.0e9),
                    nturns::Integer = 1; time::Real = 0, dt_turn::Real = 0,
                    turn::Integer = 0, radiation_seed::Integer = 0) =
    track!(coords, lat, beam; nturns=nturns, threaded=true,
           time=time, dt_turn=dt_turn, turn=turn, radiation_seed=radiation_seed)

# Threaded core of `track!` (src/lattice.jl), next to the chunking helpers it
# uses. Time-varying elements are resolved once per turn, outside the threaded
# loop: resolving them per particle both froze turn-dependent parameters and
# materialized each element once per particle.
function _threaded_track!(coords::Matrix{T}, lat::Lattice, beam::Beam, β_inv::T,
                          lost::AbstractVector, nturns::Integer,
                          time::T, dt_turn::T, turn::Int,
                          radiation_seed::Integer,
                          slots::Union{Nothing,Vector{Int}}=nothing,
                          observed=nothing) where T
    n = size(coords, 1)
    nan6 = SVector{6,T}(T(NaN), T(NaN), T(NaN), T(NaN), T(NaN), T(NaN))
    t = time
    # One chunk of particles per thread, each walking the element list.
    # `elements` is abstractly typed, so applying an element inside the
    # particle loop would cost a dynamic dispatch (and a heap-boxed SVector)
    # for every particle-element pair. Going through `_batch_track_element!`,
    # which specializes on the concrete element type, amortizes one dispatch
    # over a whole chunk and keeps the inner loop allocation-free. Chunking
    # (rather than `@threads for i in 1:n`) also leaves a single thread
    # barrier per turn.
    chunks = _particle_chunks(n, Threads.nthreads())
    # Observation: each chunk counts and sums its own particles, added up after
    # the turn, so the threads share nothing while they track.
    partial = slots === nothing ? nothing :
              zeros(eltype(observed), 3, size(observed, 2), length(chunks))
    for k in 1:nturns
        # Not a counter updated by `trn += 1`: the threaded loop reads it, so Julia
        # would keep it in an untyped `Core.Box`, which Enzyme rejects on Julia 1.13.
        trn = turn + Int(k) - 1
        ctx = TimeContext(t; turn=trn)
        elements = _resolved_elements(lat, ctx)
        Threads.@threads for ci in eachindex(chunks)
            sums = partial === nothing ? nothing : view(partial, :, :, ci)
            _track_chunk!(_Chunk(coords, lost, chunks[ci], beam, β_inv, nan6,
                                 radiation_seed, trn, slots, sums), elements)
        end
        if partial !== nothing
            @views observed[:, :, k] .= dropdims(sum(partial; dims=3); dims=3)
        end
        t += dt_turn
    end
    return nothing
end

# One thread's chunk of the bunch on one turn: what every element applies to it.
# Held in one mutable object so that an element's dynamically dispatched call
# (`elements` is abstractly typed) passes a single reference, not a dozen values
# to box: the boxing allocated on every element of every chunk, which the
# threads then paid for in collections.
mutable struct _Chunk{T,L,B<:Beam,S,O}
    coords::Matrix{T}
    lost::L
    range::UnitRange{Int}
    beam::B
    β_inv::T
    nan6::SVector{6,T}
    radiation_seed::UInt64
    turn::Int
    element::Int
    slots::S
    sums::O
end

_Chunk(coords::Matrix{T}, lost, range, beam, β_inv::T, nan6, seed::Integer, turn::Int,
       slots, sums) where T =
    _Chunk(coords, lost, range, beam, β_inv, nan6,
           seed isa Signed ? reinterpret(UInt64, Int64(seed)) : UInt64(seed), turn, 0, slots, sums)

# A chunk through a turn's elements: one dynamic dispatch per element (the
# element's index travels in the chunk, not boxed in the call), after which
# applying it, its apertures and the observation after it are static.
function _track_chunk!(chunk::_Chunk, elements)
    for (element_index, elem_now) in enumerate(elements)
        chunk.element = element_index
        _chunk_element!(elem_now, chunk)
    end
    return nothing
end

function _chunk_element!(elem::E, chunk::_Chunk) where {E<:AbstractElement}
    rap, eap = _elem_apertures(elem)
    _batch_track_element!(chunk.coords, chunk.lost, chunk.range, elem, chunk.beam, chunk.β_inv,
                          rap, eap, chunk.nan6, chunk.radiation_seed, chunk.turn, chunk.element)
    chunk.sums === nothing ||
        _observe!(chunk.sums, chunk.slots[chunk.element], chunk.coords, chunk.lost, chunk.range)
    return nothing
end

# Split 1:n into at most `k` contiguous ranges of near-equal length.
function _particle_chunks(n::Int, k::Int)
    k = max(1, min(k, n))
    base, rem = divrem(n, k)
    chunks = Vector{UnitRange{Int}}(undef, k)
    lo = 1
    @inbounds for c in 1:k
        len = base + (c <= rem ? 1 : 0)
        chunks[c] = lo:(lo + len - 1)
        lo += len
    end
    return chunks
end

# Specializes on the concrete element type `E`; see the call site above.
# A lost particle is marked once, stored as NaN, and skipped thereafter, which
# reproduces the previous "break out of the element loop and write NaN"
# behaviour without re-testing it at every element.
function _batch_track_element!(coords::Matrix{T}, lost::AbstractVector,
                               rng::UnitRange{Int}, elem::E, beam::Beam, β_inv::T,
                               rap, eap, nan6::SVector{6,T},
                               radiation_seed::Integer, turn::Int,
                               element_index::Int) where {T,E<:AbstractElement}
    @inbounds for i in rng
        !iszero(lost[i]) && continue
        r = SVector{6,T}(coords[i,1], coords[i,2], coords[i,3],
                         coords[i,4], coords[i,5], coords[i,6])
        r = _pass_tracking(elem, r, beam, radiation_seed, turn, element_index, i)
        if check_lost(r) || aperture_lost(r, rap, eap)
            lost[i] = true
            r = nan6
        end
        coords[i,1] = r[1]; coords[i,2] = r[2]
        coords[i,3] = r[3]; coords[i,4] = r[4]
        coords[i,5] = r[5]; coords[i,6] = r[6]
    end
    return nothing
end
