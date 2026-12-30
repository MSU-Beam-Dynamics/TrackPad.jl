# =============================================================================
# TPSA backend: PolySeries CTPS coordinates through the generic kernels
#
# TrackPad's element kernels and `pass!` methods are generic in the coordinate
# type (loss branches are guarded by `_check_pz2`/`_check_tiny`, `check_lost`
# and `aperture_lost` are no-ops for non-`Real` coordinates), so
# `SVector{6,CTPS{T}}` coordinates flow through the core `pass!`, `linepass`
# and `track` unchanged. This file only provides
#
#   * `pass!` methods for elements whose Float64 kernel uses an operation CTPS
#     does not have (Faddeeva function, ordered comparisons), replaced by a
#     series form or rejected with an explicit error;
#   * the `method=:tpsa` implementations of the optics primitives (closed
#     orbit, Jacobians, chromaticity, amplitude detuning), which are the
#     default `method` of `periodic_twiss` and `getchrom`;
#   * the TPSA utilities `polyseries_variables`, `polyseries_one_turn_map` and
#     `tpsa_map`.
# =============================================================================


# ============================================================================
# Elements needing a CTPS-specific map
# ============================================================================

# ── StrongThinGaussianBeam / StrongGaussianBeam ──
# The Bassetti-Erskine field needs the Faddeeva function of a complex series and
# ordered comparisons, neither of which CTPS provides. The field of a round beam
# is `2 (1 - e^{-u})/r^2 = g(u)/σ^2` times (x, y), with `u = r^2/(2σ^2)` and
# `g(u) = (1 - e^{-u})/u`, an entire function: its Taylor series about the
# reference value of `u` is exact to the order of the coordinates at any
# separation of the beams, and there is no division by `r^2` on the axis.
# Elliptical beams are rejected.

"""
    _round_field_taylor(u0, order) -> coefficients c[1:order+1]

`c[n+1] = g⁽ⁿ⁾(u0)/n!` for `g(u) = (1 - e^{-u})/u = ∫₀¹ e^{-ut} dt`, `u0 >= 0`.

With `I_n = ∫₀¹ tⁿ e^{-u0 t} dt`, `c[n+1] = (-1)ⁿ I_n/n!`, and
`n I_{n-1} = u0 I_n + e^{-u0}`. That recursion is used in the direction in which
it does not cancel: downward from `I_order` for small `u0`, where `I_order` is a
sum of positive terms, and upward from `I_0` otherwise. (The Maclaurin series of
`g`, evaluated at `u0`, cancels: it lost all digits beyond a separation of 5σ.)
"""
function _round_field_taylor(u0::T, order::Int) where T
    c = Vector{T}(undef, order + 1)
    decay = exp(-u0)
    if u0 <= order + 1
        term = one(T) / (order + 1)
        total = term
        k = 1
        while term > eps(T) * total
            term *= u0 / (order + 1 + k)
            total += term
            k += 1
        end
        c[order + 1] = decay * total
        for n in order:-1:1
            c[n] = (u0 * c[n + 1] + decay) / n
        end
    else
        c[1] = -expm1(-u0) / u0
        for n in 1:order
            c[n + 1] = (n * c[n] - decay) / u0
        end
    end
    factor = one(T)
    for n in 1:order
        factor /= -n
        c[n + 1] *= factor
    end
    return c
end

function _round_beam_field_tpsa(x::CTPS{T}, y::CTPS{T}, sigma2::T) where T
    u = (x * x + y * y) / (2 * sigma2)
    u0 = cst(u)
    c = _round_field_taylor(u0, u.desc.order)
    # Horner in the part of `u` without a constant term.
    du = u - u0
    g = CTPS(c[end])
    for n in (length(c) - 1):-1:1
        g = g * du + c[n]
    end
    g = g / sigma2
    return g * x, g * y
end

@inline function _tpsa_beam_field(x, y, sigmax::T, sigmay::T, what::AbstractString) where T
    sx2 = sigmax * sigmax
    sy2 = sigmay * sigmay
    abs(sx2 - sy2) <= T(1e-10) * (sx2 + sy2) || throw(ArgumentError(
        "$what TPSA map: only round strong beams (rmssizex == rmssizey) have a " *
        "series form of the beam-beam kick; the elliptical Bassetti-Erskine field " *
        "needs the Faddeeva function of a complex series, which PolySeries does not provide."))
    return _round_beam_field_tpsa(x, y, (sx2 + sy2) / 2)
end

function pass!(elem::StrongThinGaussianBeam{T,N}, r::SVector{6,CTPS{T}}, beti::T) where {T,N}
    dx = r[1] - elem.xoffset
    dy = r[3] - elem.yoffset
    Ex, Ey = _tpsa_beam_field(dx, dy, elem.rmssizex, elem.rmssizey, "StrongThinGaussianBeam")
    return SVector{6,CTPS{T}}(r[1], r[2] + elem.amplitude * Ex, r[3], r[4] + elem.amplitude * Ey, r[5], r[6])
end

function pass!(elem::StrongGaussianBeam{T,N,V}, r::SVector{6,CTPS{T}}, beti::T) where {T,N,V}
    elem.nzslice <= 0 && return r
    x = r[1]; px = r[2]; y = r[3]; py = r[4]
    @inbounds for i in 1:elem.nzslice
        npar = i <= length(elem.zslice_npar) ? elem.zslice_npar[i] : T(elem.num_particle) / T(elem.nzslice)
        zc = i <= length(elem.zslice_center) ? elem.zslice_center[i] : zero(T)
        xoff = i <= length(elem.xoffsets) ? elem.xoffsets[i] : zero(T)
        yoff = i <= length(elem.yoffsets) ? elem.yoffsets[i] : zero(T)
        sstar = (r[5] - zc) / 2
        xc = x + px * sstar
        yc = y + py * sstar
        Ex, Ey = _tpsa_beam_field(xc - xoff, yc - yoff, elem.beamsize[1], elem.beamsize[2], "StrongGaussianBeam")
        px = px + (elem.kick_scale * npar) * Ex
        py = py + (elem.kick_scale * npar) * Ey
        x = xc - px * sstar
        y = yc - py * sstar
    end
    return SVector{6,CTPS{T}}(x, px, y, py, r[5], r[6])
end

# ── LongitudinalRLCWake / LongitudinalWake ──
# Collective elements: the wake potential is the convolution of the wake Green
# function with the histogram of r[5] over all macroparticles. A single TPSA
# particle carries no bunch distribution, so TPSA wake tracking is rejected
# (the base pass! methods throw ArgumentError).

# ── Elements served by TrackPad's generic kernels ──
# Every other element (Drift, Quadrupole, Sextupole, Octupole, ThinMultipole,
# SBend, RFCavity, Solenoid, Corrector, the *SC variants, CrabCavity,
# AccelCavity, LongitudinalRFMap, LorentzBoost/InvLorentzBoost, Marker, Patch,
# Translation, YRotation, ...) has no CTPS-specific method: the
# core `pass!` implementations are written for any coordinate type and their
# loss branches are guarded (`_check_pz2`, `_check_tiny`), so CTPS coordinates
# flow through them unchanged. The same holds for `linepass`/`track`
# (`check_lost` and `aperture_lost` are `false` for non-`Real` coordinates, so a
# TPSA map is always computed as if the apertures were absent).

# ── LBend ──
# The linear bend body branches on the sign of the momentum-dependent focusing
# strengths, which has no series analogue.

function pass!(::LBend{T,N}, ::SVector{6,CTPS{T}}, ::T) where {T,N}
    throw(ArgumentError(
        "LBend has no TPSA map: its body selects the trigonometric or hyperbolic " *
        "branch from the sign of the momentum-dependent focusing. Use SBend or " *
        "ExactSBend for Taylor maps."))
end

# ============================================================================
# Optics through Taylor maps  (method = :tpsa)
# ============================================================================
# These implement the `Val{:tpsa}` methods of the optics building blocks in
# src/optics.jl. Jacobians are exact (order-1 series), the closed orbit is a
# Newton iteration on exact Jacobians, and the chromaticity is read off an
# order-2 map about the closed orbit with no finite-difference step at all.

const _E6 = ntuple(j -> [k == j ? 1 : 0 for k in 1:6], 6)

# Constant term and exact Jacobian of `f` (a map on SVector{6,CTPS}) about `ref`.
function _tpsa_linear(f, ref::SVector{6,T}) where T
    set_descriptor!(6, 1)
    r = SVector{6,CTPS{T}}(ntuple(i -> CTPS(ref[i], i, 6, 1), 6))
    out = f(r)
    M = Matrix{T}(undef, 6, 6)
    c = Vector{T}(undef, 6)
    @inbounds for i in 1:6
        c[i] = cst(out[i])
        for j in 1:6
            M[i, j] = element(out[i], _E6[j])
        end
    end
    return c, M
end

function _one_turn_jacobian(lat::Lattice, beam::Beam{T}, ref::SVector{6,T},
                                     h::T, ::Val{:tpsa}) where T
    return _tpsa_linear(r -> linepass(lat, r, beam), ref)[2]
end

function _optics_jacobians(lat::Lattice, beam::Beam{T}, ref::SVector{6,T},
                                    h::T, ::Val{:tpsa}) where T
    n = length(lat)
    β_inv = beti(beam)
    s = zeros(T, n + 1)
    jacobians = Vector{Matrix{T}}(undef, n)
    r = ref
    ctx = TimeContext(zero(T))
    for (i, elem_raw) in enumerate(lat.elements)
        elem = _resolve_for_time(elem_raw, ctx)
        s[i + 1] = s[i] + T(get_length(elem))
        c, J = _tpsa_linear(q -> pass!(elem, q, β_inv), r)
        jacobians[i] = J
        r = SVector{6,T}(c...)
    end
    return s, jacobians, SVector{6,T}(r)::SVector{6,T}      # typed for Enzyme
end

# Newton iteration on the exact order-1 map. Returns the closed orbit (with the
# z of `reference`) and the one-turn Jacobian about it, which the last
# iteration has already computed. A derivative takes one more step from the converged
# orbit: the step carries the change of the orbit with the parameters.
function _closed_orbit_jacobian(lat::Lattice, beam::Beam{T}, δE::T,
                                reference::SVector{6,T}, h::T, ::Val{:tpsa}) where T
    r = SVector{6,T}(reference[1], reference[2], reference[3], reference[4], reference[5], δE)
    tol = T(1e-14)
    done = !_within_autodiff()
    for _ in 1:30
        c, M = _tpsa_linear(q -> linepass(lat, q, beam), r)
        res = SVector{4,T}(c[1] - r[1], c[2] - r[2], c[3] - r[3], c[4] - r[4])
        if maximum(abs, res) < tol
            done && return M, r
            done = true
        end
        A = SMatrix{4,4,T}(@view M[1:4, 1:4]) - I
        dx = A \ res
        r = SVector{6,T}(r[1] - dx[1], r[2] - dx[2], r[3] - dx[3], r[4] - dx[4], reference[5], δE)
    end
    throw(ArgumentError("TPSA closed-orbit search did not converge; the lattice may have no stable off-momentum closed orbit"))
end

function _closed_orbit_4d(lat::Lattice, beam::Beam{T}, δE::T, x0::SVector{4,T},
                          mth::Val{:tpsa}) where T
    _, r = _closed_orbit_jacobian(lat, beam, δE, SVector{6,T}(x0[1], x0[2], x0[3], x0[4], zero(T), δE), zero(T), mth)
    return SVector{4,T}(r[1], r[2], r[3], r[4])
end

# dQ/dp for a tune Q = acos((M11+M22)/2)/2π given ∂M/∂p of the 2×2 block.
@inline function _dtune(M::AbstractMatrix{T}, dM::AbstractMatrix{T}) where T
    qx, qy = _tune_from_map(M)
    return (-(dM[1, 1] + dM[2, 2]) / (4T(π) * sin(2T(π) * qx)),
            -(dM[3, 3] + dM[4, 4]) / (4T(π) * sin(2T(π) * qy)))
end

function _getchrom_tpsa(lat::Lattice, beam::Beam{T}, ::Val{:tpsa};
                                 dp::T=zero(T),
                                 reference::SVector{6,T}=zero(SVector{6,T}),
                                 wrt::Symbol=:deltap) where T
    _require_periodic(lat, "getchrom")
    β0 = beam.beta
    δE = wrt === :deltae ? dp : T(deltae_from_deltap(dp, β0))
    ref = SVector{6,T}(reference[1], reference[2], reference[3], reference[4], reference[5], δE)

    # Order-2 map about the closed orbit: M_ij = ∂f_i/∂x_j and ∂M_ij/∂x_k from
    # the mixed second-order coefficients (a diagonal x_j² coefficient is ½∂²f).
    # `reference` is usually already the closed orbit (periodic_twiss passes
    # it, and a ring without orbit errors has x_co = 0), in which case the
    # constant term of this map confirms it and no Newton solve is needed, except
    # for a derivative, which needs the change of the orbit.
    m = tpsa_map(lat, beam; order=2, closed_orbit=collect(ref))
    if _within_autodiff() || maximum(abs(cst(m[i]) - ref[i]) for i in 1:4) >= T(1e-14)
        _, ref = _closed_orbit_jacobian(lat, beam, δE, ref, zero(T), Val(:tpsa))
        m = tpsa_map(lat, beam; order=2, closed_orbit=collect(ref))
    end
    M = Matrix{T}(undef, 6, 6)
    for j in 1:6, i in 1:6
        M[i, j] = element(m[i], _E6[j])
    end
    dM = [Matrix{T}(undef, 6, 6) for _ in 1:6]
    for k in 1:6, i in 1:6, j in 1:6
        dM[k][i, j] = j == k ? 2 * element(m[i], 2 .* _E6[j]) : element(m[i], _E6[j] .+ _E6[k])
    end

    # Total derivative along the off-momentum closed orbit x_co(δE) = D δE:
    # dQ/dδE = ∂Q/∂δE + Σ_k D_k ∂Q/∂x_k, with D the periodic δE-dispersion.
    D = (I - SMatrix{4,4,T}(@view M[1:4, 1:4])) \ SVector{4,T}(@view M[1:4, 6])
    ξx, ξy = _dtune(M, dM[6])
    for k in 1:4
        gx, gy = _dtune(M, dM[k])
        ξx += D[k] * gx
        ξy += D[k] * gy
    end
    # Convert the δE derivative to the requested variable (dδE/dδP = local β).
    scale = T(_dispersion_scale(δE, β0, wrt))
    return ξx * scale, ξy * scale
end

function _amplitude_detuning(lat::Lattice, beam::Beam{T}, ref::SVector{6,T},
                                      βx::T, αx::T, βy::T, αy::T, qx::T, qy::T,
                                      actions, nturns::Int, ::Val{:tpsa}) where T
    # Iterate the order-3 Taylor map about the closed orbit instead of tracking.
    # The truncated map is not exactly symplectic, which is harmless for the
    # ~1e3 turns and small actions used here, and it is what makes the result
    # a property of the Taylor map rather than of the integrator.
    m = tpsa_map(lat, beam; order=3, closed_orbit=collect(ref))
    function turns!(buf, r0)
        d = collect(r0 .- ref)                       # map variables are offsets from the closed orbit
        @inbounds for n in 1:size(buf, 1)
            d = [m[i](d...) - ref[i] for i in 1:6]   # the map returns coordinates, not offsets
            buf[n, 1] = d[1] + ref[1]; buf[n, 2] = d[2] + ref[2]
            buf[n, 3] = d[3] + ref[3]; buf[n, 4] = d[4] + ref[4]
        end
    end
    return _detuning_from_turns(turns!, ref, βx, αx, βy, αy, qx, qy, actions, nturns)
end

# ============================================================================
# TPSA-specific utilities (no Float64 counterpart)
# ============================================================================

function polyseries_variables(::Type{T}; order::Int=1) where T
    nv = 6
    set_descriptor!(nv, order)
    return SVector{nv,CTPS{T}}(ntuple(i -> CTPS(zero(T), i), nv))
end

function polyseries_variables(x0::SVector{6,T}; order::Int=1) where T
    nv = 6
    set_descriptor!(nv, order)
    return SVector{nv,CTPS{T}}(ntuple(i -> CTPS(x0[i], i), nv))

end

function polyseries_one_turn_map(lat::Lattice, beam::Beam{T};
                        r0::SVector{6,T}=SVector{6,T}(zeros(T,6)), order::Int=1) where T
    r = polyseries_variables(r0; order=order)
    return linepass(_without_radiation(lat), r, beam)
end

"""
    tpsa_map(lat::Lattice, beam::Beam;
                     order::Int=1, closed_orbit=nothing)

Compute the Taylor transfer map through `lat` about `closed_orbit`.
"""
function tpsa_map(lat::Lattice, beam::Beam;
                           order::Int=1,
                           closed_orbit::Union{Nothing,AbstractVector}=nothing)
    set_descriptor!(6, order)
    co = isnothing(closed_orbit) ? zeros(Float64, 6) : Float64.(closed_orbit)
    length(co) == 6 || throw(ArgumentError("closed_orbit must contain six coordinates"))
    r0 = SVector(
        CTPS(co[1], 1, 6, order),
        CTPS(co[2], 2, 6, order),
        CTPS(co[3], 3, 6, order),
        CTPS(co[4], 4, 6, order),
        CTPS(co[5], 5, 6, order),
        CTPS(co[6], 6, 6, order),
    )
    return linepass(_without_radiation(lat), r0, beam)
end

