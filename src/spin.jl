"""
    spin.jl

Spin transport by the Thomas-BMT equation, the spin direction that repeats itself on the
closed orbit of a ring, and the invariant spin field.

The orbit comes from the kernels of `tracking.jl`, called in the order in which `pass!`
calls them, so tracking with spin moves a particle exactly as tracking without. The spin
has no effect on the orbit (no Stern-Gerlach force).
"""

export track_spin, track_spin!, spin_map, closed_orbit_spin, invariant_spin_field
export SpinResult, radiative_polarization, SpinPolarization

# =============================================================================
# Rotations. A rotation by the vector w = (wx, wy, wz) is held as the unit
# quaternion (cos |w|/2, sin(|w|/2) w/|w|); products act from the left.
#
# The state `q` that the element functions carry is such a quaternion, an
# `SVector{4}`, or the spin itself, an `SVector{3}`. Spin flips need the latter: they are
# no rotation.
# =============================================================================

# True where cos and sin(x)/x are taken from their series in x²; tpsa_polyseries.jl
# decides from the constant term of a series coordinate.
@inline _small_rotation(w2::Real) = 100 * w2 < 1

function _rotation_quaternion(wx, wy, wz)
    w2 = wx * wx + wy * wy + wz * wz
    if _small_rotation(w2)
        u = w2 / 4
        c = 1 - u / 2 * (1 - u / 12 * (1 - u / 30 * (1 - u / 56)))
        s = (1 - u / 6 * (1 - u / 20 * (1 - u / 42 * (1 - u / 72)))) / 2
    else
        w = _finite_angle(sqrt(w2))        # NaN for a particle that no longer moves forward
        c = cos(w / 2)
        s = sin(w / 2) / w
    end
    return SVector(c, s * wx, s * wy, s * wz)
end

@inline function _quaternion_product(a::SVector{4}, b::SVector{4})
    return SVector(a[1] * b[1] - a[2] * b[2] - a[3] * b[3] - a[4] * b[4],
                   a[1] * b[2] + a[2] * b[1] + a[3] * b[4] - a[4] * b[3],
                   a[1] * b[3] - a[2] * b[4] + a[3] * b[1] + a[4] * b[2],
                   a[1] * b[4] + a[2] * b[3] - a[3] * b[2] + a[4] * b[1])
end

@inline _quaternion_inverse(q::SVector{4}) = SVector(q[1], -q[2], -q[3], -q[4])

@inline function _rotate_vector(q::SVector{4}, v::SVector{3})
    # v + 2 q0 (q × v) + 2 q × (q × v)
    tx = 2 * (q[3] * v[3] - q[4] * v[2])
    ty = 2 * (q[4] * v[1] - q[2] * v[3])
    tz = 2 * (q[2] * v[2] - q[3] * v[1])
    return SVector(v[1] + q[1] * tx + q[3] * tz - q[4] * ty,
                   v[2] + q[1] * ty + q[4] * tx - q[2] * tz,
                   v[3] + q[1] * tz + q[2] * ty - q[3] * tx)
end

function _rotation_matrix(q::SVector{4,S}) where S
    a, b, c, d = q
    return SMatrix{3,3,S,9}(
        a * a + b * b - c * c - d * d, 2 * (b * c + a * d), 2 * (b * d - a * c),
        2 * (b * c - a * d), a * a - b * b + c * c - d * d, 2 * (c * d + a * b),
        2 * (b * d + a * c), 2 * (c * d - a * b), a * a - b * b - c * c + d * d)
end

# Called and not inlined for series coordinates, like the kernels behind `_exact_kernel`.
@inline _rotate(q::SVector{4,<:Real}, w) =
    _quaternion_product(_rotation_quaternion(w[1], w[2], w[3]), q)
@noinline _rotate(q::SVector{4}, w) =
    _quaternion_product(_rotation_quaternion(w[1], w[2], w[3]), q)

@inline _rotate(S::SVector{3,<:Real}, w) =
    _rotate_vector(_rotation_quaternion(w[1], w[2], w[3]), S)

@inline _rotate_y(q::SVector{4,<:Real}, angle) = _turn_y(q, angle)
@noinline _rotate_y(q::SVector{4}, angle) = _turn_y(q, angle)

@inline function _turn_y(q::SVector{4}, angle)
    c, s = cos(angle / 2), sin(angle / 2)
    return SVector(c * q[1] - s * q[3], c * q[2] + s * q[4],
                   c * q[3] + s * q[1], c * q[4] - s * q[2])
end

@inline function _rotate_y(S::SVector{3,<:Real}, angle)
    c, s = cos(angle), sin(angle)
    return SVector(c * S[1] + s * S[3], S[2], c * S[3] - s * S[1])
end

@inline function _rotate_s(S::SVector{3,<:Real}, angle)
    c, s = cos(angle), sin(angle)
    return SVector(c * S[1] - s * S[2], c * S[2] + s * S[1], S[3])
end

@inline function _rotate_s(q::SVector{4}, angle)
    c, s = cos(angle / 2), sin(angle / 2)
    return SVector(c * q[1] - s * q[4], c * q[2] - s * q[3],
                   c * q[3] + s * q[2], c * q[4] + s * q[1])
end

# =============================================================================
# Thomas-BMT rotation of a field integral
# =============================================================================

# `T` is the element's parameter type, `rad` a `RadiationContext`, a `_FieldRecorder` or
# `nothing`, `flips` one of the `_SpinFlips` below or `nothing`.
struct SpinContext{T,R,F}
    beti::T
    betagamma::T
    anomaly::T
    rad::R
    flips::F
end
SpinContext(beti, betagamma, anomaly, rad) = SpinContext(beti, betagamma, anomaly, rad, nothing)

@inline _spin_gamma(δE, sc::SpinContext) = sc.betagamma * (sc.beti + δE)

"""
    _bmt_vector(bx, by, bs, px, py, δE, sc) -> (wx, wy, wz)

Rotation vector of the spin for the field integral `(bx, by, bs) = q∫B ds/P0`, met by a
particle of kinetic momentum `(px, py)` and energy `δE`:

    w = -(1/ps) [(1 + aγ) b - a(γ - 1) (b·p̂) p̂].

This is `(1 + aγ) b⊥ + (1 + a) b∥`, with the length of the path per unit of `s` in `1/ps`.
The momentum turns by `-b/ps`, so the spin of a particle on the axis turns `1 + aγ` times
as far as its momentum in a transverse field.
"""
function _bmt_vector(bx, by, bs, px, py, δE, sc::SpinContext{T}) where T
    p2 = one(T) + 2 * δE * sc.beti + δE * δE
    ps = _safe_sqrt_pz(p2 - px * px - py * py)
    γ = _spin_gamma(δE, sc)
    across = one(T) + sc.anomaly * γ
    along = sc.anomaly * (γ - one(T)) * (bx * px + by * py + bs * ps) / p2
    f = -inv(ps)
    return f * (across * bx - along * px), f * (across * by - along * py),
           f * (across * bs - along * ps)
end

# A thin magnetic kick from (px, py) to (px1, py1): the transverse field integral follows
# from the change of the momentum, and the momentum is the mean of the two, which makes the
# kick reversible in time.
@inline _spin_kick(q, px, py, px1, py1, δE, sc::SpinContext) =
    _rotate(q, _bmt_vector(py1 - py, px - px1, zero(sc.beti) * px, (px + px1) / 2,
                           (py + py1) / 2, δE, sc))
@inline _spin_kick(q, r0::SVector{6}, r1::SVector{6}, sc::SpinContext) =
    _spin_kick(q, r0[2], r0[4], r1[2], r1[4], r0[6], sc)

# The kick of a bend, over which the frame turns by `turn`; the drifts carry the share
# `design` of the rotation, see `_spin_step`.
@inline function _spin_bend_kick(q, px, py, px1, py1, δE, turn, design, sc::SpinContext)
    by = px - px1 + turn * _momentum_norm(δE, sc.beti)
    wx, wy, wz = _bmt_vector(py1 - py, by, zero(sc.beti) * px, (px + px1) / 2,
                             (py + py1) / 2, δE, sc)
    return _rotate(q, (wx, wy + turn - design, wz))
end

# A hard edge at which the field integral along s is `bs`. If the orbit map contains the
# force that `bs` exerts on a sloping particle (`exact`), that part of the kick belongs to
# `bs` and not to a transverse field.
@inline function _spin_edge(q, r0::SVector{6}, r1::SVector{6}, bs, exact::Bool,
                            sc::SpinContext)
    px = (r0[2] + r1[2]) / 2
    py = (r0[4] + r1[4]) / 2
    bx = r1[4] - r0[4]
    by = r0[2] - r1[2]
    if exact
        ps = _safe_sqrt_pz(_momentum_norm(r0[6], sc.beti)^2 - px * px - py * py)
        bx += px / ps * bs
        by += py / ps * bs
    end
    return _rotate(q, _bmt_vector(bx, by, bs, px, py, r0[6], sc))
end

"""
    _edge_field(x, y, polynom_a, polynom_b, first, max_order)

`∫Bs ds` across the entrance face of a multipole, in units of `P0/q`: the scalar
potential `Im Σ (bₙ + i aₙ)(x + iy)^(n+1)/(n+1)` of the field inside, whose field lines
have to pass through the face. The exit has the opposite sign.
"""
@inline function _edge_field(x, y, polynom_a::SVector{4}, polynom_b::SVector{4},
                             first::Int, max_order::Int)
    re, im = x, y
    potential = zero(eltype(polynom_b)) * x
    @inbounds for n in 0:max_order
        n < first || (potential += (polynom_b[n + 1] * im + polynom_a[n + 1] * re) / (n + 1))
        re, im = re * x - im * y, re * y + im * x
    end
    return potential
end

# =============================================================================
# Bodies
# =============================================================================

# One step of `symplectic4_pass` or `symplectic4_bend_pass` with the spin. The rotation
# sits in the middle of each kick, where the position is fixed and the momentum is the mean
# of before and after: a symmetric step, which the three stages raise to fourth order.
#
# In a bend, the drifts carry the rotation -aγ·h·ds that the design field gives a particle
# in the bent frame, and the kicks what is left. A flat bend is then exact however large
# aγ·angle is. The kick contains +h·(P/P0) from the frame, hence `by`.
@inline function _spin_step(r::SVector{6}, q::SVector, SL::T, polynom_a, polynom_b,
                            irho::T, max_order::Int, sc::SpinContext{T}) where T
    stages = ((T(DRIFT1), T(KICK1)), (T(DRIFT2), T(KICK2)), (T(DRIFT2), T(KICK1)))
    design = iszero(irho) ? zero(T) * r[6] : -sc.anomaly * irho * _spin_gamma(r[6], sc)
    for (drift, kick) in stages
        r, q = _spin_body_drift(r, q, SL * drift, design, irho, sc)
        r, q = _spin_body_kick(r, q, SL * kick, design, polynom_a, polynom_b, irho,
                               max_order, sc)
    end
    return _spin_body_drift(r, q, SL * T(DRIFT1), design, irho, sc)
end

@inline function _spin_body_drift(r, q, L, design, irho, sc::SpinContext)
    r = _exact_kernel(drift6, r, L, sc.beti)
    return r, iszero(irho) ? q : _rotate_y(q, design * L)
end

@inline function _spin_body_kick(r, q, K::T, design, polynom_a, polynom_b, irho::T,
                                 max_order::Int, sc::SpinContext{T}) where T
    if iszero(irho)
        r1 = strthinkick(r, polynom_a, polynom_b, K, max_order)
        return r1, _spin_kick(q, r, r1, sc)
    end
    r1 = _exact_kernel(bndthinkick, r, polynom_a, polynom_b, K, irho, max_order, sc.beti)
    return r1, _spin_bend_kick(q, r[2], r[4], r1[2], r1[4], r[6], K * irho, design * K, sc)
end

# Inlined, or Enzyme fails at run time on series coordinates.
@inline function _spin_body(r::SVector{6}, q::SVector, L::T, polynom_a, polynom_b, irho::T,
                            max_order::Int, num_steps::Int, rad::Int, sc::SpinContext{T}) where T
    mode = _spin_radiation_mode(rad, sc)
    mode == 0 || num_steps > 0 ||
        throw(ArgumentError("radiating thick magnets require num_int_steps > 0"))
    SL = L / num_steps
    for slice in 1:num_steps
        r0, q0 = r, q
        r, q = _spin_step(r, q, SL, polynom_a, polynom_b, irho, max_order, sc)
        mode == 0 && continue
        check_lost(r) && return r, q
        r, q = _spin_radiate(r, q, r0, q0, polynom_a, polynom_b, irho, max_order, SL, sc, mode, slice)
        check_lost(r) && return r, q
    end
    return r, q
end

# =============================================================================
# Radiation: what happens to the orbit and the spin after a slice
# =============================================================================

# Records the field that a particle meets, for integrals along the orbit; see
# `radiative_polarization`. Samples are (r, q, bx, by, irho, ds).
struct _FieldRecorder{S}
    samples::Vector{S}
end

@inline _spin_radiation_mode(rad::Int, ::SpinContext) = _check_radiation_mode(rad)
@inline _spin_radiation_mode(::Int, ::SpinContext{T,<:_FieldRecorder}) where T = 3

abstract type _SpinFlips end
struct _MeanFlips <: _SpinFlips end
struct _RandomFlips <: _SpinFlips end

# Rate 5√3/8 rₑ ƛ γ⁵κ³/β per metre of path, and the two directions in it: along the
# velocity, and `up` = -(v̂ × dv̂/dt), to which the spins turn with the polarization 8/(5√3).
@inline function _sokolov_ternov(r::SVector{6}, bx, by, bs, classical_radius, compton,
                                 beti::T, betagamma::T) where T
    p = _momentum_norm(r[6], beti)
    ps = _safe_sqrt_pz(p * p - r[2] * r[2] - r[4] * r[4])
    v = SVector(r[2], r[4], ps) / p
    b = SVector(bx, by, bs)
    b = b - dot(b, v) * v
    field = norm(b)
    γ = betagamma * (beti + r[6])
    rate = T(5 * sqrt(3) / 8) * classical_radius * compton * γ^5 * (field / p)^3 *
           (beti + r[6]) / p
    return rate, v, iszero(field) ? b : b / field, p / ps
end

const _ST_POLARIZATION = 8 / (5 * sqrt(3))

@inline _flip(q, r, bx, by, bs, oh, ds, sc::SpinContext{T,R,Nothing}, slice::Int) where {T,R} = q

@inline function _flip(S::SVector{3}, r, bx, by, bs, oh, ds, sc::SpinContext{T}, slice::Int) where T
    ctx = sc.rad
    compton = ctx.cq * T(32 * sqrt(3) / 55)
    rate, v, up, slope = _sokolov_ternov(r, bx, by, bs, ctx.classical_radius, compton,
                                         sc.beti, sc.betagamma)
    return _flip(sc.flips, S, rate * abs(ds * oh) * slope, v, up, ctx, slice)
end

# Baier, Katkov and Strakhovenko: dS/dl = -g [S - 2/9 v̂(v̂·S) - 8/(5√3) up], solved over the
# slice. S is then the polarization of the particles that share this orbit.
@inline function _flip(::_MeanFlips, S::SVector{3}, g::T, v, up, ctx, slice::Int) where T
    along, across = dot(S, v), dot(S, up)
    rest = S - along * v - across * up
    decay = exp(-g)
    limit = T(_ST_POLARIZATION)
    return decay * rest + exp(-T(7 / 9) * g) * along * v + (limit + (across - limit) * decay) * up
end

# The same as flips of single spins, with the probability of their direction.
@inline function _flip(::_RandomFlips, S::SVector{3}, g::T, v, up, ctx, slice::Int) where T
    length2 = dot(S, S)
    iszero(length2) && return S
    chance = g / 2 * (one(T) - T(2 / 9) * dot(S, v)^2 / length2 -
                      T(_ST_POLARIZATION) * dot(S, up) / sqrt(length2))
    return _radiation_uniform(ctx, slice) < -expm1(-chance) ? -S : S
end

@inline function _spin_radiate(r::SVector{6}, q, r0::SVector{6}, q0, polynom_a, polynom_b,
                               irho, max_order::Int, ds, sc::SpinContext, mode::Int, slice::Int)
    mid = (r0 + r) / 2
    bx, by = _normalized_magnetic_field(mid, polynom_a, polynom_b, irho, max_order)
    q = _flip(q, mid, bx, by, zero(bx), one(irho) + irho * mid[1], ds, sc, slice)
    return _radiation_kick(r, bx, by, irho, ds, sc.rad, mode, slice, mid), q
end

# Both ends of the slice, with the weights of Simpson's rule for an even number of slices.
function _spin_radiate(r::SVector{6}, q, r0::SVector{6}, q0, polynom_a, polynom_b, irho,
                       max_order::Int, ds, sc::SpinContext{T,<:_FieldRecorder}, mode::Int,
                       slice::Int) where T
    first_weight = isodd(slice) ? T(1 / 3) : T(2 / 3)
    for (at, state, weight) in ((r0, q0, first_weight), (r, q, one(T) - first_weight))
        bx, by = _normalized_magnetic_field(at, polynom_a, polynom_b, irho, max_order)
        push!(sc.rad.samples, (at, state, SVector(bx, by, zero(bx)), irho, weight * ds))
    end
    return r, q
end

# Exact rotation in a uniform vertical field `irho` over a path that turns the frame by
# `angle` and takes the particle from r0 to r1. Seen from axes that turn with the
# horizontal momentum, the precession -(1/p)[aγ b - a(γ-1)(b·p̂)p̂] is constant.
function _uniform_bend_spin(q, r0::SVector{6}, r1::SVector{6}, irho::T, angle::T,
                            sc::SpinContext{T}) where T
    py = r0[4]
    p2 = _momentum_norm(r0[6], sc.beti)^2
    ph = _safe_sqrt_pz(p2 - py * py)
    slope0 = asin(_safe_clamp(r0[2] / ph, -one(T), one(T)))
    slope1 = asin(_safe_clamp(r1[2] / ph, -one(T), one(T)))
    turned = angle + slope0 - slope1                  # by which the momentum turned
    γ = _spin_gamma(r0[6], sc)
    along = sc.anomaly * (γ - one(T)) * py / p2
    q = _rotate_y(q, -slope0)
    q = _rotate(q, (zero(T) * turned, -turned * (sc.anomaly * γ - along * py),
                    turned * along * ph))
    return _rotate_y(q, slope1)
end

# =============================================================================
# Reference frames
# =============================================================================

# An offset of px or py in `t` stands for a frame turned about y or x: the momentum on the
# axis is (sin θ, cos θ) in the new frame.
@inline function _spin_offset(q, t::SVector{6,T}) where T
    iszero(t[2]) || (q = _rotate_y(q, asin(t[2])))
    iszero(t[4]) || (q = _rotate(q, (-asin(t[4]), zero(T), zero(T))))
    return q
end

@inline function _spin_roll(q, R::SMatrix{6,6,T,36}) where T
    iszero(R) && return q
    c, s = R[1, 1], R[1, 3]
    tolerance = T(8) * sqrt(eps(T))
    o, e = zero(T), one(T)
    turned = SMatrix{6,6,T,36}(c, o, -s, o, o, o,  o, c, o, -s, o, o,  s, o, c, o, o, o,
                               o, s, o, c, o, o,  o, o, o, o, e, o,  o, o, o, o, o, e)
    maximum(abs, R - turned) < tolerance && abs(c * c + s * s - one(T)) < tolerance ||
        throw(ArgumentError(
            "spin tracking needs `r1` and `r2` to be rotations about the beam axis; " *
            "give pitch and yaw as momentum offsets in `t1` and `t2`"))
    return _rotate_s(q, -atan(s, c))
end

@inline function _spin_entrance(elem, r, q)
    r = apply_misalignment(r, elem.t1)
    iszero(elem.r1) || (r = _rotate(elem.r1, r))
    return r, _spin_roll(_spin_offset(q, elem.t1), elem.r1)
end

@inline function _spin_exit(elem, r, q)
    iszero(elem.r2) || (r = _rotate(elem.r2, r))
    r = apply_misalignment(r, elem.t2)
    return r, _spin_offset(_spin_roll(q, elem.r2), elem.t2)
end

# =============================================================================
# Elements: `_spin_pass(elem, r, q, sc) -> (r, q)`
# =============================================================================

_spin_pass(elem::AbstractElement, r::SVector{6}, q::SVector, sc::SpinContext) =
    throw(ArgumentError("spin tracking does not support $(nameof(typeof(elem)))"))

_spin_pass(::Marker, r::SVector{6}, q::SVector, sc::SpinContext) = (r, q)

# Phase slip only: no field that would turn the spin.
_spin_pass(elem::LongitudinalRFMap, r::SVector{6}, q::SVector, sc::SpinContext) =
    (pass!(elem, r, sc.beti), q)

function _spin_pass(elem::Union{Drift,DriftSC}, r::SVector{6}, q::SVector, sc::SpinContext)
    r, q = _spin_entrance(elem, r, q)
    return _spin_exit(elem, drift6(r, elem.L, sc.beti), q)
end

# The coefficients `pass!` integrates: strength field, `polynom_*` and `kick_angle`.
@inline function _with_kick_angle(elem, polynom_a::SVector{4,T}, polynom_b::SVector{4,T}) where T
    elem.L > zero(T) || return polynom_a, polynom_b
    return SVector{4,T}(polynom_a[1] + sin(elem.kick_angle[2]) / elem.L,
                        polynom_a[2], polynom_a[3], polynom_a[4]),
           SVector{4,T}(polynom_b[1] - sin(elem.kick_angle[1]) / elem.L,
                        polynom_b[2], polynom_b[3], polynom_b[4])
end

@inline _body_polynoms(e::Quadrupole{T}) where T = _with_kick_angle(e, e.polynom_a,
    SVector{4,T}(e.polynom_b[1], e.k1, e.polynom_b[3], e.polynom_b[4]))
@inline _body_polynoms(e::Sextupole{T}) where T = _with_kick_angle(e, e.polynom_a,
    SVector{4,T}(e.polynom_b[1], e.polynom_b[2], e.k2 / 2, e.polynom_b[4]))
@inline _body_polynoms(e::Octupole{T}) where T = _with_kick_angle(e, e.polynom_a,
    SVector{4,T}(e.polynom_b[1], e.polynom_b[2], e.polynom_b[3], e.k3 / 6))
@inline _body_polynoms(e::QuadrupoleSC) = _with_kick_angle(e, e.polynom_a, _sc_polynom_b(e))
@inline _body_polynoms(e::Union{SextupoleSC,OctupoleSC}) = (e.polynom_a, _sc_polynom_b(e))
@inline _body_polynoms(e::Union{SBend,ExactSBend,SBendSC}) =
    _with_kick_angle(e, e.polynom_a, e.polynom_b)

@inline function _spin_multipole_fringe(r, q, polynom_a, polynom_b, max_order::Int, edge::T,
                                        sc::SpinContext{T}) where T
    r1 = multipole_fringe(r, polynom_a, polynom_b, max_order, edge, 1, sc.beti)
    bs = edge * _edge_field((r[1] + r1[1]) / 2, (r[3] + r1[3]) / 2, polynom_a, polynom_b,
                            1, max_order)
    return r1, _spin_edge(q, r, r1, bs, true, sc)
end

function _spin_pass(elem::Union{Quadrupole{T},Sextupole{T},Octupole{T}}, r::SVector{6},
                    q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    pa, pb = _body_polynoms(elem)
    if !iszero(elem.fringe_entrance)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, one(T), sc)
    end
    r, q = _spin_body(r, q, elem.L, pa, pb, zero(T), elem.max_order, elem.num_int_steps,
                      elem.rad, sc)
    if !iszero(elem.fringe_exit)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, -one(T), sc)
    end
    return _spin_exit(elem, r, q)
end

function _spin_pass(elem::Union{QuadrupoleSC{T},SextupoleSC{T},OctupoleSC{T}},
                    r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    pa, pb = _body_polynoms(elem)
    r, q = _spin_body(r, q, elem.L, pa, pb, zero(T), clamp(elem.max_order, 0, 3),
                      elem.num_int_steps, elem.rad, sc)
    return _spin_exit(elem, r, q)
end

# Face of a bend with the linear edge maps. The vertical field ends there, so its field
# lines give ∫Bs ds = ±h·y even when the face is not tilted and the orbit map is the
# identity. Model 3 contains the force of that field on a sloping particle; 1 and 2 do not.
@inline function _spin_bend_edge(r, q, edge::F, irho::T, angle::T, fint::T, gap::T,
                                 model::Int, sign::T, polynom_a, polynom_b,
                                 sc::SpinContext{T}) where {F,T}
    model == 0 && return r, q
    r1 = edge(r, irho, angle, fint, gap, model, sc.beti)
    bs = sign * ((irho + polynom_b[1]) * r[3] + polynom_a[1] * r[1])
    return r1, _spin_edge(q, r, r1, bs, model == 3, sc)
end

function _spin_pass(elem::SBend{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    irho = elem.angle / elem.L
    pa, pb = _body_polynoms(elem)
    r, q = _spin_bend_edge(r, q, edge_fringe_entrance, irho, elem.e1, elem.fint1, elem.gap,
                           elem.fringe_bend_entrance, one(T), pa, pb, sc)
    if !iszero(elem.fringe_quad_entrance)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, one(T), sc)
    end
    r, q = _spin_body(r, q, elem.L, pa, pb, irho, elem.max_order, elem.num_int_steps,
                      elem.rad, sc)
    if !iszero(elem.fringe_quad_exit)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, -one(T), sc)
    end
    r, q = _spin_bend_edge(r, q, edge_fringe_exit, irho, elem.e2, elem.fint2, elem.gap,
                           elem.fringe_bend_exit, -one(T), pa, pb, sc)
    return _spin_exit(elem, r, q)
end

function _spin_pass(elem::SBendSC{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    iszero(elem.L) && return _lost_coords(r, T), q
    irho = elem.angle / elem.L
    pa, pb = _body_polynoms(elem)
    r, q = _spin_bend_edge(r, q, edge_fringe_entrance, irho, elem.e1, elem.fint1, elem.gap,
                           elem.fringe_bend_entrance, one(T), pa, pb, sc)
    r, q = _spin_body(r, q, elem.L, pa, pb, irho, clamp(elem.max_order, 0, 3),
                      elem.num_int_steps, elem.rad, sc)
    r, q = _spin_bend_edge(r, q, edge_fringe_exit, irho, elem.e2, elem.fint2, elem.gap,
                           elem.fringe_bend_exit, -one(T), pa, pb, sc)
    return _spin_exit(elem, r, q)
end

# ── ExactSBend ──
@inline function _spin_exact_body(r, q, irho::T, L::T, sc::SpinContext{T}) where T
    r1 = _exact_kernel(exact_bend_body, r, irho, L, sc.beti)
    abs(irho) < 1e-6 && return r1, q                  # the orbit map is a drift there
    return r1, _uniform_bend_spin(q, r, r1, irho, irho * L, sc)
end

@inline function _spin_exact_kick(r, q, polynom_a, polynom_b, K, irho, max_order::Int, sc)
    r1 = _exact_kernel(bndmultipolekick, r, polynom_a, polynom_b, K, irho, max_order)
    return r1, _spin_kick(q, r, r1, sc)
end

function _spin_exact_step(r, q, ds::T, irho::T, polynom_a, polynom_b, max_order::Int,
                          sc::SpinContext{T}) where T
    for (drift, kick) in ((T(DRIFT1), T(KICK1)), (T(DRIFT2), T(KICK2)), (T(DRIFT2), T(KICK1)))
        r, q = _spin_exact_body(r, q, irho, ds * drift, sc)
        r, q = _spin_exact_kick(r, q, polynom_a, polynom_b, ds * kick, irho, max_order, sc)
    end
    return _spin_exact_body(r, q, irho, ds * T(DRIFT1), sc)
end

@inline function _spin_wedge(r, q, irho::T, angle::T, sc::SpinContext{T}) where T
    r1 = _exact_kernel(bend_edge, r, irho, angle, sc.beti)
    abs(irho) < 1e-6 && return r1, q
    return r1, _uniform_bend_spin(q, r, r1, irho, angle, sc)
end

@inline function _spin_bend_fringe(r, q, irho::T, gk::T, sc::SpinContext{T}) where T
    r1 = _exact_kernel(bend_fringe, r, irho, gk, sc.beti)
    return r1, _spin_edge(q, r, r1, irho * (r[3] + r1[3]) / 2, true, sc)
end

function _spin_pass(elem::ExactSBend{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    irho = elem.angle / elem.L
    pa, pb = _body_polynoms(elem)

    r, q = _exact_kernel(yrot, r, elem.e1, sc.beti), _rotate_y(q, elem.e1)
    if elem.fringe_bend_entrance != 0
        r, q = _spin_bend_fringe(r, q, irho, elem.gk, sc)
    end
    if !iszero(elem.fringe_quad_entrance)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, one(T), sc)
    end
    r, q = _spin_wedge(r, q, irho, -elem.e1, sc)

    mode = _spin_radiation_mode(elem.rad, sc)
    nsteps = mode == 0 ? elem.num_int_steps : max(1, elem.num_int_steps)
    if nsteps == 0
        r, q = _spin_exact_body(r, q, irho, elem.L, sc)
    end
    SL = elem.L / max(1, nsteps)
    for slice in 1:nsteps
        r0, q0 = r, q
        if elem.num_int_steps == 0
            r, q = _spin_exact_body(r, q, irho, SL, sc)
        else
            r, q = _spin_exact_step(r, q, SL, irho, pa, pb, elem.max_order, sc)
        end
        mode == 0 && continue
        check_lost(r) && return r, q
        r, q = _spin_radiate(r, q, r0, q0, pa, pb, irho, elem.max_order, SL, sc, mode, slice)
        check_lost(r) && return r, q
    end

    r, q = _spin_wedge(r, q, irho, -elem.e2, sc)
    if !iszero(elem.fringe_quad_exit)
        r, q = _spin_multipole_fringe(r, q, pa, pb, elem.max_order, -one(T), sc)
    end
    if elem.fringe_bend_exit != 0
        r, q = _spin_bend_fringe(r, q, -irho, elem.gk, sc)
    end
    r, q = _exact_kernel(yrot, r, elem.e2, sc.beti), _rotate_y(q, elem.e2)
    return _spin_exit(elem, r, q)
end

# ── LBend ──
# Its body is one matrix, so the orbit inside is available at any point. The spin takes
# fourth-order Magnus steps through the field met there, two Gauss points in each.
const _LBEND_SPIN_STEPS = 4

function _lbend_precession(r, h::T, elem::LBend{T}, sc::SpinContext{T}) where T
    oh = one(T) + h * r[1]
    bx = oh * elem.K * r[3]
    by = oh * (h * (one(T) + elem.by_error) + elem.K * r[1])
    wx, wy, wz = _bmt_vector(bx, by, zero(T) * r[1], r[2], r[4], r[6], sc)
    return SVector(wx, wy + h, wz)
end

function _spin_pass(elem::LBend{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    iszero(elem.L) && return _lost_coords(r, T), q
    irho = elem.angle / elem.L
    none = zero(SVector{4,T})
    r, q = _spin_bend_edge(r, q, edge_fringe_entrance, irho, elem.e1, elem.fint1,
                           elem.full_gap, 1, one(T), none, none, sc)
    r0, q0 = r, q
    ds = elem.L / _LBEND_SPIN_STEPS
    node = sqrt(T(3)) / 6
    for i in 1:_LBEND_SPIN_STEPS
        w1, w2 = map((T(0.5) - node, T(0.5) + node)) do u
            s = (i - 1 + u) * ds
            _lbend_precession(_lbend_body(r0, s, elem.K, irho * s, elem.by_error, sc.beti),
                              irho, elem, sc)
        end
        q = _rotate(q, ds / 2 * (w1 + w2) + node / 2 * ds^2 * cross(w2, w1))
    end
    r = _lbend_body(r0, elem.L, elem.K, elem.angle, elem.by_error, sc.beti)
    mode = _spin_radiation_mode(elem.rad, sc)
    if mode != 0 && !check_lost(r)
        pb = SVector{4,T}(irho * elem.by_error, elem.K, zero(T), zero(T))
        r, q = _spin_radiate(r, q, r0, q0, none, pb, irho, 1, elem.L, sc, mode, 1)
    end
    r, q = _spin_bend_edge(r, q, edge_fringe_exit, irho, elem.e2, elem.fint2,
                           elem.full_gap, 1, -one(T), none, none, sc)
    return _spin_exit(elem, r, q)
end

# ── Thin and closed-form magnets ──
function _spin_pass(elem::ThinMultipole{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    _check_radiation_mode(elem.rad) == 0 || throw(ArgumentError(
        "ThinMultipole has no physical body length for radiation; use a thick multipole"))
    r, q = _spin_entrance(elem, r, q)
    iszero(elem.L) || (r = drift6(r, elem.L / 2, sc.beti))
    r1 = strthinkick(r, elem.polynom_a, elem.polynom_b, one(T), elem.max_order)
    q = _spin_kick(q, r, r1, sc)
    iszero(elem.L) || (r1 = drift6(r1, elem.L / 2, sc.beti))
    return _spin_exit(elem, r1, q)
end

function _spin_pass(elem::Corrector{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    none = zero(SVector{6,T})
    body = Corrector{T,Nothing}(nothing, elem.L, elem.xkick, elem.ykick, none, none,
                                zero(elem.r1), zero(elem.r2))
    r1 = pass!(body, r, sc.beti)
    return _spin_exit(elem, r1, _spin_kick(q, r, r1, sc))
end

# The canonical momentum of a particle in a solenoid is (Px - ks·y/2, Py + ks·x/2) in terms
# of the kinetic one. The kick by which they differ comes from the radial field at the ends.
# Inside, the precession is constant in axes that turn with the momentum.
function _spin_pass(elem::Solenoid{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    none = zero(SVector{6,T})
    body = Solenoid{T,Nothing}(nothing, elem.L, elem.ks, none, none, zero(elem.r1), zero(elem.r2))
    r1 = pass!(body, r, sc.beti)
    iszero(elem.ks) || (q = _spin_solenoid(q, r, r1, elem.ks, elem.L, sc))
    return _spin_exit(elem, r1, q)
end

@inline function _spin_solenoid(q, r::SVector{6}, r1::SVector{6}, ks::T, L::T,
                                sc::SpinContext{T}) where T
    kx, ky = r[2] + ks / 2 * r[3], r[4] - ks / 2 * r[1]
    kx1, ky1 = r1[2] + ks / 2 * r1[3], r1[4] - ks / 2 * r1[1]
    q = _spin_kick(q, r[2], r[4], kx, ky, r[6], sc)
    p2 = _momentum_norm(r[6], sc.beti)^2
    ps = _safe_sqrt_pz(p2 - kx^2 - ky^2)
    turned = _finite_angle(ks * L / ps)
    γ = _spin_gamma(r[6], sc)
    along = sc.anomaly * (γ - one(T)) * ps / p2
    q = _rotate(q, (turned * along * kx, turned * along * ky,
                    -turned * (sc.anomaly * γ - along * ps)))
    q = _rotate_s(q, -turned)
    return _spin_kick(q, kx1, ky1, r1[2], r1[4], r[6], sc)
end

# ── RF ──
"""
    _spin_gap(q, px, py, dpx, dpy, δE, gain, (across, along), sc)

Spin rotation of a thin RF kick `(dpx, dpy)`; `px`, `py` and `δE` are the means before and after
it. The accelerating field along `s`, which adds the energy `gain = ΔE/(P0 c)`, turns the spin of
a particle of transverse momentum `p⊥` by

    ∫ (a + 1/(γ+1)) p⊥/p dγ = p⊥/(mc) [a Δη + Δtanh(η/2)],    γ = cosh η,

towards the axis, as it does the momentum; the integral allows for a large gain. The transverse
fields add `across` times the deflection `Δp⊥/p`, and a rotation about `s` by
`-along (Δp⊥ × p⊥)_s/(mc)²` if the deflection is not in the plane of the slope.
"""
@inline function _spin_gap(q, px, py, dpx, dpy, δE, gain, (across, along), sc::SpinContext{T}) where T
    γ0 = _spin_gamma(δE - gain / 2, sc)
    γ1 = _spin_gamma(δE + gain / 2, sc)
    p0 = _safe_sqrt_pz(γ0 * γ0 - one(T))              # P/(mc)
    p1 = _safe_sqrt_pz(γ1 * γ1 - one(T))
    # The differences are taken without subtracting two large numbers.
    u0, u1 = p0 / (γ0 + one(T)), p1 / (γ1 + one(T))   # tanh(η/2)
    du = 2 * sc.betagamma * gain / ((γ0 + one(T)) * (γ1 + one(T)) * (u0 + u1))
    w = du / (one(T) - u0 * u1)                       # tanh(Δη/2)
    f = sc.betagamma * (sc.anomaly * _positive_log((one(T) + w) / (one(T) - w)) + du)
    g = across * 2 * sc.betagamma / (p0 + p1)
    return _rotate(q, (f * py - g * dpy, g * dpx - f * px,
                       -along * (sc.betagamma * dpx * sc.betagamma * py - sc.betagamma * dpy * sc.betagamma * px)))
end

# The logarithm of a negative number is an error; a particle that the cavity stops is lost instead.
@inline _positive_log(x::Real) = x > zero(x) ? log(x) : oftype(x, NaN)
@inline _positive_log(x) = log(x)

# Energy of the reference particle that `AccelCavity` takes out of δE.
@inline _reference_gain(elem::AbstractCavity, sc::SpinContext{T}) where T = zero(T)
@inline _reference_gain(elem::AccelCavity, sc::SpinContext) =
    elem.charge * elem.volt / _reference_p0c(elem.energy, sc.beti) * sin(elem.phis)

# The drifts of the element change no momentum, so its ends tell what the kick did.
@inline function _spin_cavity(body::B, elem, r, q, transverse::F, sc::SpinContext) where {B,F}
    r1 = body(elem, r, sc.beti)
    gain = r1[6] - r[6] + _reference_gain(elem, sc)
    δE = (r[6] + r1[6]) / 2
    return r1, _spin_gap(q, (r[2] + r1[2]) / 2, (r[4] + r1[4]) / 2, r1[2] - r[2], r1[4] - r[4],
                         δE, gain, transverse(_spin_gamma(δE, sc)), sc)
end

# In a wave that travels with the particle, cBφ = β Er: the two forces cancel to 1/γ², the
# anomalous part of the precession cancels altogether, and the Thomas term leaves -(γ - 1)
# times the deflection. That holds for the whole field of a cavity at any energy. Between edges
# with kicks of their own the wave has the speed β0 of the reference particle, and the spin turns by
#     -[1/(γ+1) + (1 - β/β0)(aγ + γ/(γ+1))] / [1/(ββ0) - 1]
# times the deflection. Both parts are multiplied by γ² here. Returned with the rotation about `s`;
# see `_spin_gap`.
@inline function _spin_wave(γ, edges::Bool, sc::SpinContext{T}) where T
    thomas = one(T) / (γ + one(T))
    edges || return one(T) - γ, sc.anomaly + γ * thomas
    γ0, β0 = sc.beti * sc.betagamma, one(T) / sc.beti
    β = _safe_sqrt_pz(γ * γ - one(T)) / γ
    ratio = (γ / γ0)^2
    turn = γ * (γ * thomas + (one(T) - ratio) / (β0 * (β0 + β)) * (sc.anomaly + thomas))
    bend = (one(T) + ratio - one(T) / (γ0 * γ0)) / (β * β0 * (one(T) + β * β0))
    twist = sc.anomaly * (sc.beti - β * γ * thomas) + sc.beti * thomas
    return -turn / bend, γ * twist / (β * bend)
end

function _spin_pass(elem::Union{RFCavity,AccelCavity}, r::SVector{6}, q::SVector,
                    sc::SpinContext{T}) where T
    iszero(elem.fringe_entrance) || ((r, q) = _spin_cavity_edge(elem, r, q, one(T), sc))
    edges = _rf_edges(elem)
    r, q = _spin_cavity(_cavity_body, elem, r, q, γ -> _spin_wave(γ, edges, sc), sc)
    iszero(elem.fringe_exit) || ((r, q) = _spin_cavity_edge(elem, r, q, -one(T), sc))
    return r, q
end

# At the edge of the field Er is large and Bφ stays finite.
@inline function _spin_cavity_edge(elem, r::SVector{6}, q, sign::T, sc::SpinContext{T}) where T
    r1 = _cavity_edge(elem, r, sign, sc.beti)
    return r1, _spin_electric_kick(q, r[2], r[4], r1[2] - r[2], r1[4] - r[4], r1[6], sc)
end

# Deflection by a transverse electric field alone, as by a strong beam at rest: the spin turns by
# β² [aγ + γ/(γ+1)] times the deflection.
@inline _spin_electric_kick(q, px, py, dpx, dpy, δE, sc::SpinContext{T}) where T =
    _spin_strong_beam(q, px, py, dpx, dpy, δE, zero(T), sc)

# The kick alone, for the packed kernels.
@inline function _spin_cavity_kick(q, px, py, δE, dpx, dpy, gain, edges::Bool,
                                   sc::SpinContext{T}) where T
    middle = δE + gain / 2
    return _spin_gap(q, px + dpx / 2, py + dpy / 2, dpx, dpy, middle, gain,
                     _spin_wave(_spin_gamma(middle, sc), edges, sc), sc)
end

# Deflection by the magnetic field on the axis of a TM110 mode.
_spin_pass(elem::CrabCavity, r::SVector{6}, q::SVector, sc::SpinContext) =
    _spin_cavity(pass!, elem, r, q, γ -> (1 + sc.anomaly * γ, sc.anomaly / (1 + γ)), sc)

# ── Wiggler ──
function _spin_wiggler_rotation(elem::Wiggler{T}, r, q, Zw::T, ds::T, Aw::T, Po::T,
                                sc::SpinContext{T}) where T
    ax, _ = _wig_kernel(_wig_ax_axpy, elem, r, Zw, Aw, Po)
    ay, _ = _wig_kernel(_wig_ay_aypx, elem, r, Zw, Aw, Po)
    bx, by, bs = _wig_kernel(_wig_B, elem, r, Zw)
    # The field is the curl of the potential in the map; `Bmax` has the opposite sign.
    f = -ds * T(C_LIGHT) * abs(elem.charge) / (elem.mass * Po)
    return _rotate(q, _bmt_vector(f * bx, f * by, f * bs, r[2] - ax, r[4] - ay, r[6], sc))
end

# Canonical and kinetic momentum differ where the field does not start at a node of the
# potential; the difference is a kick, as in the solenoid.
function _spin_wiggler_end(elem::Wiggler{T}, r, q, Zw::T, Aw::T, Po::T, entering::Bool,
                           sc::SpinContext{T}) where T
    ax, _ = _wig_kernel(_wig_ax_axpy, elem, r, Zw, Aw, Po)
    ay, _ = _wig_kernel(_wig_ay_aypx, elem, r, Zw, Aw, Po)
    k = SVector(r[1], r[2] - ax, r[3], r[4] - ay, r[5], r[6])
    return entering ? _spin_kick(q, r, k, sc) : _spin_kick(q, k, r, sc)
end

function _spin_wiggler_step(elem::Wiggler{T}, r, q, Zw::T, dl::T, Aw::T, Po::T,
                            sc::SpinContext{T}) where T
    dl1 = dl * T(1.3512071919596573)
    dl0 = dl * T(-1.7024143839193146)
    for d in (dl1, dl0, dl1)
        q = _spin_wiggler_rotation(elem, r, q, Zw, d / 2, Aw, Po, sc)
        r, Zw = _wig_kernel(_wig_map_2nd, elem, r, d, Zw, Aw, Po, sc.beti)
        q = _spin_wiggler_rotation(elem, r, q, Zw, d / 2, Aw, Po, sc)
    end
    return r, q, Zw
end

function _spin_wiggler_radiate(elem::Wiggler{T}, r, q, Zw::T, dl::T, Aw::T, Po::T,
                               sc::SpinContext{T}, mode::Int, slice::Int) where T
    ax, _ = _wig_ax_axpy(elem, r, Zw, Aw, Po)
    ay, _ = _wig_ay_aypx(elem, r, Zw, Aw, Po)
    kinetic = SVector(r[1], r[2] - ax, r[3], r[4] - ay, r[5], r[6])
    b = SVector(_wig_B(elem, r, Zw)) * (-T(C_LIGHT) * abs(elem.charge) / (elem.mass * Po))
    if sc.rad isa _FieldRecorder
        push!(sc.rad.samples, (kinetic, q, b, zero(T), dl))
        return r, q
    end
    q = _flip(q, kinetic, b[1], b[2], b[3], one(T), dl, sc, slice)
    return _wig_radiate(elem, r, Zw, dl, Aw, Po, sc.rad, mode, slice), q
end

function _spin_pass(elem::Wiggler{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r, q = _spin_entrance(elem, r, q)
    mode = _spin_radiation_mode(elem.rad, sc)
    Nstep = _wig_period_steps(elem)
    if sc.rad isa RadiationContext
        sc.rad.mass == elem.mass && sc.rad.charge == elem.charge || throw(ArgumentError(
            "radiating Wiggler energy, mass, and charge must match the tracked Beam"))
    end
    if Nstep > 0
        Po = sc.rad isa RadiationContext ? sc.rad.p0c / sc.rad.mass :
             sqrt((elem.energy / elem.mass)^2 - one(T))
        Aw = T(C_LIGHT) * elem.lw * elem.Bmax * abs(elem.charge) / (T(2pi) * elem.mass)
        dl = elem.lw / T(elem.Nsteps)
        Zw = zero(T)
        q = _spin_wiggler_end(elem, r, q, Zw, Aw, Po, true, sc)
        for slice in 1:Nstep
            if mode == 0
                r, q, Zw = _spin_wiggler_step(elem, r, q, Zw, dl, Aw, Po, sc)
                continue
            end
            r, q, Zw = _spin_wiggler_step(elem, r, q, Zw, dl / 2, Aw, Po, sc)
            r, q = _spin_wiggler_radiate(elem, r, q, Zw, dl, Aw, Po, sc, mode, slice)
            check_lost(r) && return r, q
            r, q, Zw = _spin_wiggler_step(elem, r, q, Zw, dl / 2, Aw, Po, sc)
        end
        q = _spin_wiggler_end(elem, r, q, Zw, Aw, Po, false, sc)
    end
    return _spin_exit(elem, r, q)
end

# ── Strong beam ──
"""
    _spin_strong_beam(q, px, py, dpx, dpy, δE, strong_beta, sc)

Spin rotation by a beam that comes from the front with the speed `strong_beta` and deflects the
particle by `(dpx, dpy)`. Its fields are `E` across and `cB = -β_s ŝ × E`; both bend the particle,
by `qE(1 + ββ_s)`. On the axis the spin turns by

    β [(1 + aγ) β_s + (aγ + γ/(γ+1)) β] / (1 + ββ_s)    →    aγ + 1 - 1/(2(γ+1))    (β, β_s → 1)

times the deflection.
"""
function _spin_strong_beam(q, px, py, dpx, dpy, δE, strong_beta, sc::SpinContext{T}) where T
    γ = _spin_gamma(δE, sc)
    energy = sc.beti + δE                             # E/(P0 c)
    p = _momentum_norm(δE, sc.beti)
    β = p / energy
    ux, uy = (px + dpx / 2) / energy, (py + dpy / 2) / energy
    us = _safe_sqrt_pz(β * β - ux * ux - uy * uy)     # velocity / c
    share = one(T) / (one(T) + β * strong_beta)
    ex, ey = dpx * share, dpy * share                 # ∫qE dt/P0 and c∫qB dt/P0
    bx, by = strong_beta * ey, -strong_beta * ex
    m = one(T) + sc.anomaly * γ
    v = sc.anomaly * γ * γ / (γ + one(T)) * (ux * bx + uy * by)
    e = sc.anomaly * γ + γ / (γ + one(T))
    f = -one(T) / energy
    return _rotate(q, (f * (m * bx - v * ux + e * us * ey),
                       f * (m * by - v * uy - e * us * ex),
                       f * (-v * us - e * (ux * ey - uy * ex))))
end

function _spin_pass(elem::StrongThinGaussianBeam{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    r1 = pass!(elem, r, sc.beti)
    return r1, _spin_strong_beam(q, r[2], r[4], r1[2] - r[2], r1[4] - r[4], r[6], one(T), sc)
end

_strong_slice_field(::SVector{6,<:Real}) = gaussian_beam_field

function _spin_pass(elem::StrongGaussianBeam{T}, r::SVector{6}, q::SVector, sc::SpinContext{T}) where T
    kicked = (q, px, py, dpx, dpy) -> _spin_strong_beam(q, px, py, dpx, dpy, r[6], elem.beta, sc)
    return _synchro_beam(elem, r, _strong_slice_field(r), kicked, q)
end

# ── Changes of the reference frame ──
# `_y_rotation(angle)` turns the momentum by +angle about y, `_x_rotation(angle)` by -angle
# about x, and `tilt` turns the axes from x towards y.
_spin_pass(patch::Patch, r::SVector{6}, q::SVector, sc::SpinContext) =
    (pass!(patch, r, sc.beti), _spin_patch(q, patch))

@inline function _spin_patch(q, patch::Patch{T}) where T
    iszero(patch.x_pitch) || (q = _rotate(q, (-patch.x_pitch, zero(T), zero(T))))
    iszero(patch.y_pitch) || (q = _rotate_y(q, -patch.y_pitch))
    iszero(patch.tilt) || (q = _rotate_s(q, -patch.tilt))
    return q
end

_spin_pass(elem::Translation, r::SVector{6}, q::SVector, sc::SpinContext) =
    (pass!(elem, r, sc.beti), q)

_spin_pass(elem::YRotation, r::SVector{6}, q::SVector, sc::SpinContext) =
    (pass!(elem, r, sc.beti), _rotate_y(q, -elem.angle))

# =============================================================================
# Lattices
# =============================================================================

function _check_spin_beam(beam::Beam)
    isfinite(beam.anomaly) || throw(ArgumentError(
        "the anomalous magnetic moment of a particle of mass $(beam.mass) eV is not known; " *
        "give it as Beam(...; anomaly=(g-2)/2)"))
    return nothing
end

@inline function _spin_context(::Type{T}, elem, beam::Beam, seed::Integer, turn::Int,
                               element::Int, particle::Int, flips=nothing) where T
    bi, bg, a = T(beti(beam)), T(beam.beta * beam.gamma), T(beam.anomaly)
    _radiation_mode(elem) == 0 && return SpinContext(bi, bg, a, nothing)
    return SpinContext(bi, bg, a, _radiation_context(T, beam, seed, turn, element, particle), flips)
end

@inline _identity_rotation(x) = (e = one(x); o = zero(x); SVector(e, o, o, o))

# One pass of one particle, for any coordinate type. `each(i, r, q)` sees every element.
function _spin_line(each::F, lat::Lattice, r::SVector{6}, q::SVector{4}, beam::Beam;
                    time::Real=0.0, turn::Integer=0, check_apertures::Bool=true,
                    radiation_seed::Integer=0) where F
    ctx = TimeContext(Float64(time); turn=turn)
    for (i, elem) in enumerate(lat.elements)
        now = _resolve_for_time(elem, ctx)
        sc = _spin_context(typeof(get_length(now)), now, beam, radiation_seed, Int(turn), i, 1)
        r, q = _spin_pass(now, r, q, sc)
        check_lost(r) && return _lost_coords(r, eltype(r)), q
        if check_apertures
            rap, eap = _elem_apertures(now)
            aperture_lost(r, rap, eap) && return _lost_coords(r, eltype(rap)), q
        end
        each(i, r, q)
    end
    return r, q
end

"""
    spin_map(lat, r, beam; time=0, turn=0, ...) -> (r_out, R)

Orbit and spin transport of one pass through `lat` for the particle that starts at the
coordinates `r`: its coordinates at the end and the 3 x 3 rotation `R` with
`S_out = R * S_in`. Works for a line and for one turn of a ring, along any orbit.

The spin components are those along `x`, `y` and `s` of the local reference frame, so a
particle on the axis of a bend of angle `θ` turns by `-aγθ` about `y`.

# Enzyme

Forward and reverse mode:

```julia
using Enzyme, StaticArrays
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3)])
f(k) = spin_map(line(k), SVector(0.0, 0.0, 1e-3, 0.0, 0.0, 0.0), Beam(3e9))[2][3, 2]
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂R₃₂/∂k1]
```

For Taylor-series coordinates `r` forward mode only.
"""
function spin_map(lat::Lattice, r::SVector{6}, beam::Beam; kwargs...)
    _check_spin_beam(beam)
    r, q = _spin_line((_...) -> nothing, lat, r, _identity_rotation(r[1]), beam; kwargs...)
    return r, _rotation_matrix(q)
end

# Specializes on the element type, as `_track_element!` does. `q[i]` accumulates.
function _spin_element!(r::Vector{SVector{6,T}}, q::Vector{SVector{N,T}}, lost,
                        range::UnitRange{Int}, elem::E, beam::Beam, seed::Integer,
                        turn::Int, element::Int, flips::F) where {T,N,E<:AbstractElement,F}
    rap, eap = _elem_apertures(elem)
    check_aperture = _apertures_active(rap, eap)
    P = typeof(get_length(elem))
    @inbounds for i in range
        iszero(lost[i]) || continue
        sc = _spin_context(P, elem, beam, seed, turn, element, i, flips)
        r1, q1 = _spin_pass(elem, r[i], q[i], sc)
        r[i] = r1
        q[i] = q1
        (check_lost(r1) || check_aperture && outside_aperture(r1, rap, eap)) && (lost[i] = true)
    end
    return nothing
end

# One pass of the particles in `range`.
function _spin_turn!(r, q, lost, range::UnitRange{Int}, elements, beam::Beam, seed::Integer,
                     turn::Int, flips=nothing)
    for (i, elem) in enumerate(elements)
        _spin_element!(r, q, lost, range, elem, beam, seed, turn, i, flips)
    end
    return nothing
end

function _spin_chunks(n::Int, threaded::Bool)
    parts = threaded ? min(n, Threads.nthreads()) : 1
    return [((k - 1) * n) ÷ max(parts, 1) + 1:(k * n) ÷ max(parts, 1) for k in 1:parts]
end

"""
    track_spin!(coords, spins, lat, beam; nturns=1, lost=nothing, threaded=false, ...)
        -> (coords, spins)

Track the `N x 6` matrix `coords` and the `N x 3` matrix `spins` through `lat` for `nturns`
passes, in place. `coords` changes exactly as in [`track!`](@ref), whose keywords `lost`,
`threaded`, `time`, `dt_turn`, `turn` and `radiation_seed` have the same meaning here; a
lost particle gets `NaN` coordinates and spin.

`spins` holds the components along `x`, `y` and `s`, of any length. Radiation (`rad=1`,
`rad=2`) acts on the spin through the orbit it changes, which includes depolarization by
quantum excitation. `sokolov_ternov` adds the spin flips in the magnets that radiate:

- `:none` (default): spins are turned, never flipped or rescaled;
- `:average`: `spins` is the polarization that goes with each particle, a vector no longer than
  one, which relaxes at the rate of Baier, Katkov and Strakhovenko. Start from zeros to see
  the build-up; it is free of noise;
- `:random`: every spin flips at random with the probability of its direction. `radiation_seed`
  selects the realization.

The build-up takes minutes to hours in a storage ring, 1e7 turns and more;
[`radiative_polarization`](@ref) gives the equilibrium and its time directly.

Collective elements and Lorentz boosts are not supported.

# Enzyme

Forward and reverse mode, also with `threaded=true`, radiation and spin flips:

```julia
using Enzyme
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
bunch = [1e-3 0.0 0.0 0.0 0.0 0.0; 0.0 1e-4 2e-3 0.0 0.0 0.0]
spins = [0.0 0.0 1.0; 0.0 1.0 0.0]
f(k) = sum(track_spin!(copy(bunch), copy(spins), ring(k), Beam(3e9); nturns=10)[2][:, 2])
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-4])[1]      # ∂(ΣS_y)/∂k
```

With `sokolov_ternov=:random` it is the derivative for the flips that happen; how their number
changes is not in it. Use `:average` for that.
"""
function track_spin!(coords::Matrix{T}, spins::Matrix{T}, lat::Lattice, beam::Beam;
                     nturns::Integer=1, lost::Union{Nothing,AbstractVector}=nothing,
                     threaded::Bool=false, time::Real=0.0, dt_turn::Real=0.0,
                     turn::Integer=0, radiation_seed::Integer=0,
                     sokolov_ternov::Symbol=:none) where T
    _check_spin_beam(beam)
    flips = _spin_flips(sokolov_ternov, lat, beam)
    _check_nturns(lat, nturns, "track_spin!")
    n = size(coords, 1)
    size(coords, 2) == 6 ||
        throw(ArgumentError("coords must be an N x 6 matrix, got $(size(coords))"))
    size(spins) == (n, 3) ||
        throw(ArgumentError("spins must be a $n x 3 matrix, got $(size(spins))"))
    lost === nothing || length(lost) == n ||
        throw(ArgumentError("lost must have one entry per particle (got $(length(lost)) for $n)"))
    flags = lost === nothing ? fill(false, n) : Vector{Bool}(.!iszero.(lost))
    r = [SVector{6,T}(ntuple(j -> coords[i, j], 6)) for i in 1:n]
    # Without flips the state is the rotation, which is applied once at the end.
    start = [SVector{3,T}(spins[i, 1], spins[i, 2], spins[i, 3]) for i in 1:n]
    q = flips === nothing ? fill(_identity_rotation(zero(T)), n) : copy(start)
    chunks = _spin_chunks(n, threaded)
    for k in 0:nturns-1
        elements = _resolved_elements(lat, TimeContext(Float64(time + k * dt_turn);
                                                       turn=Int(turn) + k))
        _each_chunk(chunks, threaded) do range
            _spin_turn!(r, q, flags, range, elements, beam, radiation_seed, Int(turn) + k, flips)
            for i in range
                q[i] = _renormalize(q[i])
            end
        end
    end
    for i in 1:n
        s = flags[i] ? fill(T(NaN), SVector{3}) :
            flips === nothing ? _rotate_vector(q[i], start[i]) : q[i]
        coords[i, :] .= r[i]
        spins[i, :] .= s
    end
    _write_lost!(coords, flags)
    lost === nothing || copyto!(lost, flags)
    return coords, spins
end

function _spin_flips(kind::Symbol, lat::Lattice, beam::Beam)
    kind === :none && return nothing
    kind in (:average, :random) || throw(ArgumentError(
        "sokolov_ternov must be :none, :average or :random, got :$kind"))
    _check_flip_beam(beam)
    any(_radiates, lat.elements) || throw(ArgumentError(
        "sokolov_ternov=:$kind needs magnets that radiate; give them rad=1 or rad=2"))
    return kind === :average ? _MeanFlips() : _RandomFlips()
end

_check_flip_beam(beam::Beam) = abs(beam.anomaly) < 0.1 || throw(ArgumentError(
    "the rates of the Sokolov-Ternov effect hold for g close to 2, as for electrons and " *
    "muons; this particle has (g-2)/2 = $(beam.anomaly)"))

function _each_chunk(f::F, chunks, threaded::Bool) where F
    if threaded
        Threads.@threads :static for range in chunks
            f(range)
        end
    else
        foreach(f, chunks)
    end
    return nothing
end

"""
    track_spin(lat, r::SVector{6}, S::SVector{3}, beam; nturns=1, ...) -> (r, S)
    track_spin(lat, coords::Matrix, spins::Matrix, beam; nturns=1, ...) -> (coords, spins)

Track coordinates and spins through `lat`, a line or a ring, and return both. See
[`track_spin!`](@ref), which tracks a bunch in place, for the keywords, and
[`spin_map`](@ref) for the rotation itself.

# Enzyme

Forward and reverse mode, with respect to the coordinates, the spins, the lattice and the beam:

```julia
using Enzyme, StaticArrays
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
r, S = SVector(0.0, 0.0, 1e-3, 0.0, 0.0, 0.0), SVector(0.0, 0.0, 1.0)
f(k) = track_spin(ring(k), r, S, Beam(3e9); nturns=10)[2][2]
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-4])[1]      # [∂S_y/∂k1, ∂S_y/∂kick]
```
"""
function track_spin(lat::Lattice, r::SVector{6,A}, S::SVector{3,B}, beam::Beam; kwargs...) where {A,B}
    T = float(promote_type(A, B))
    coords, spins = track_spin!(Matrix{T}(reshape(collect(r), 1, 6)),
                                Matrix{T}(reshape(collect(S), 1, 3)), lat, beam; kwargs...)
    return SVector{6,T}(coords), SVector{3,T}(spins)
end

function track_spin(lat::Lattice, coords::AbstractMatrix{A}, spins::AbstractMatrix{B}, beam::Beam;
                    kwargs...) where {A,B}
    T = float(promote_type(A, B))
    return track_spin!(Matrix{T}(coords), Matrix{T}(spins), lat, beam; kwargs...)
end

# =============================================================================
# Closed orbit
# =============================================================================

"""
    SpinResult

Spin motion on the closed orbit of a ring, returned by [`closed_orbit_spin`](@ref).

- `s`: positions of the element boundaries, from 0 to the circumference
- `n0`: `(N+1) x 3` matrix, the spin direction that repeats itself after one turn, at every
  boundary; the first row has a positive vertical component
- `tune`: spin tune in `[0, 1)`
- `orbit`: `(N+1) x 6` matrix, the closed orbit
"""
struct SpinResult{T}
    s::Vector{T}
    n0::Matrix{T}
    tune::T
    orbit::Matrix{T}
end

# Axis with a positive y component, and tune, of a one-turn rotation. A particle in a
# positive bend turns by -aγθ about y, hence the sign of the tune.
function _spin_axis_tune(q::SVector{4,T}) where T
    axis = SVector(q[2], q[3], q[4])
    sine = norm(axis)
    sine > T(1e-10) || throw(ArgumentError(
        "the spin returns to itself after one turn for every direction (integer spin " *
        "tune): there is no unique closed-orbit direction"))
    n = axis / sine
    tune = -atan(sine, q[1]) / T(pi)
    main = abs(n[2]) > T(1e-9) ? n[2] : (abs(n[1]) > abs(n[3]) ? n[1] : n[3])
    main < 0 && ((n, tune) = (-n, -tune))
    return n, mod(tune, one(T))
end

"""
    closed_orbit_spin(lat, beam; dp=0, orbit=nothing) -> SpinResult

Direction `n0(s)` of the spin that repeats itself turn after turn on the closed orbit of a
ring, and the spin tune. The orbit is the four-dimensional one at the momentum offset `dp`
unless `orbit` gives six coordinates at the start of the lattice, such as those of
[`find_closed_orbit_6d`](@ref). Radiation is ignored.

The tune counts the turns of the other spins about `n0` in one passage of the ring, modulo
one, and is `aγ mod 1` in a flat ring of positive bends. `(n0, tune)` and
`(-n0, 1 - tune)` describe the same motion; `n0` is given pointing up at the start.

```julia
spin = closed_orbit_spin(ring, beam)
spin.tune, spin.n0[1, :]
```

# Enzyme

Forward and reverse mode. The derivative includes the change of the closed orbit:

```julia
using Enzyme
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(k) = closed_orbit_spin(ring(k), Beam(3e9)).n0[1, 3]
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-4])[1]      # [∂n₀ₛ/∂k1, ∂n₀ₛ/∂kick]
```
"""
function closed_orbit_spin(lat::Lattice, beam::Beam{T}; dp::Real=zero(T),
                           orbit::Union{Nothing,AbstractVector}=nothing) where T
    _check_spin_beam(beam)
    _require_periodic(lat, "closed_orbit_spin")
    lat = _without_radiation(lat)
    r0 = _spin_closed_orbit(lat, beam, dp, orbit)
    nelem = length(lat)
    path = Matrix{T}(undef, nelem + 1, 6)
    rotations = Vector{SVector{4,T}}(undef, nelem + 1)
    path[1, :] = r0
    rotations[1] = _identity_rotation(zero(T))
    r1, q = _spin_line(lat, r0, rotations[1], beam) do i, r, q
        path[i + 1, :] = r
        rotations[i + 1] = q
    end
    any(isnan, r1) && error("closed_orbit_spin: the particle on the closed orbit is lost")
    n0, tune = _spin_axis_tune(q)
    directions = Matrix{T}(undef, nelem + 1, 3)
    for i in 1:nelem+1
        directions[i, :] = _rotate_vector(rotations[i], n0)
    end
    return SpinResult{T}(T.(spos(lat)), directions, tune, path)
end

function _spin_closed_orbit(lat::Lattice, beam::Beam{T}, dp::Real, orbit) where T
    if orbit === nothing
        x = find_closed_orbit_4d(lat, beam; dp=T(dp))
        return SVector{6,T}(x[1], x[2], x[3], x[4], zero(T), T(deltae_from_deltap(T(dp), beam.beta)))
    end
    iszero(dp) || throw(ArgumentError("give either `dp` or `orbit`, not both"))
    length(orbit) == 6 || throw(ArgumentError("`orbit` must have six coordinates"))
    return SVector{6,T}(orbit)
end

# =============================================================================
# Invariant spin field
# =============================================================================

# Weights exp(-1/(t(1-t))) of the average over n turns. With equal weights the average of a
# quasi-periodic sequence converges as 1/n; with these, faster than any power of 1/n (Das,
# Saiki, Sander and Yorke, Nonlinearity 30 (2017) 4111).
function _average_weights(::Type{T}, n::Int) where T
    w = [exp(-one(T) / (t * (one(T) - t))) for t in ((k - T(0.5)) / n for k in 1:n)]
    return w ./ sum(w)
end

"""
    invariant_spin_field(lat, r::SVector{6}, beam; ...) -> (; n, tune, plim, error, nturns)
    invariant_spin_field(lat, coords::Matrix, beam; threaded=false, ...)

Invariant spin field `n(z)` of a ring at the phase-space point `r`, with `z` the six
coordinates at the start of the lattice: the unit vector field that the ring maps into
itself, `n(M(z)) = R(z) n(z)` for the one-turn map `M` and spin rotation `R`. On the closed
orbit it is `n0`. A bunch polarized along `n(z)` keeps its polarization.

It is found by stroboscopic averaging (Heinemann and Hoffstaetter, Phys. Rev. E 54 (1996)
4240): the particle is tracked, and the direction `n0` met on each turn is carried back to
the start by the inverse of the spin rotation and averaged, with weights under which the
average converges faster than any power of the number of turns. The number of turns doubles
until neither `n` nor the tune changes by more than `tol`.

# Returns
- `n`: the field at `r`, with a positive component along `n0`
- `tune`: spin tune for the amplitude of `r`, in `[0, 1)`, with the sign convention of
  [`closed_orbit_spin`](@ref). Any tune plus multiples of the orbital tunes is as valid; the
  one returned tends to the closed-orbit tune at zero amplitude.
- `plim`: `|⟨n⟩|` over the particle's torus, the highest polarization that a bunch filling
  this torus can keep
- `error`: change of `n` or the tune, whichever is larger, in the last doubling
- `nturns`: turns tracked

For an `N x 6` matrix, `n` is `N x 3`, and `tune`, `plim` and `error` are vectors; a particle
that is lost gives `NaN`.

# Keywords
- `dp`, `orbit`: closed orbit, as in [`closed_orbit_spin`](@ref). Give `orbit` when an RF
  cavity acts on the closed orbit.
- `tol=1e-9`, `min_turns=128`, `max_turns=16384`: convergence. Close to a spin resonance the
  average needs more turns; a warning is given when `max_turns` is not enough.

Radiation is ignored. The particle must stay on a torus: a chaotic orbit has no such
average, and `error` does not fall.

# Enzyme

Forward and reverse mode. The derivative converges more slowly with the number of turns than the
field itself, and `error` does not show it; raise `min_turns` if it must be accurate:

```julia
using Enzyme, StaticArrays
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
r = SVector(1e-4, 0.0, 1e-4, 0.0, 0.0, 0.0)
f(k) = invariant_spin_field(ring(k), r, Beam(3e9); min_turns=512).n[3]
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-4])[1]      # [∂nₛ/∂k1, ∂nₛ/∂kick]
```
"""
function invariant_spin_field(lat::Lattice, coords::AbstractMatrix{T}, beam::Beam; dp::Real=zero(T),
                              orbit::Union{Nothing,AbstractVector}=nothing, tol::Real=1e-9,
                              min_turns::Integer=128, max_turns::Integer=16384,
                              threaded::Bool=false) where T
    size(coords, 2) == 6 ||
        throw(ArgumentError("coords must be an N x 6 matrix, got $(size(coords))"))
    16 <= min_turns <= max_turns ||
        throw(ArgumentError("16 <= min_turns <= max_turns is required"))
    on_orbit = closed_orbit_spin(lat, beam; dp=dp, orbit=orbit)
    lat = _without_radiation(lat)
    n0 = SVector{3,T}(on_orbit.n0[1, 1], on_orbit.n0[1, 2], on_orbit.n0[1, 3])
    npart = size(coords, 1)
    r = [SVector{6,T}(ntuple(j -> coords[i, j], 6)) for i in 1:npart]
    q = fill(_identity_rotation(zero(T)), npart)
    lost = fill(false, npart)
    chunks = _spin_chunks(npart, threaded)
    history = Matrix{SVector{4,T}}(undef, npart, 0)   # rotation from the start to turn k

    field = fill(n0, npart)
    tune = fill(T(on_orbit.tune), npart)
    plim = ones(T, npart)
    change = fill(T(Inf), npart)
    done = 0
    turns = Int(min_turns)
    while true
        grown = Matrix{SVector{4,T}}(undef, npart, turns)
        grown[:, 1:done] = history
        history = grown
        _each_chunk(chunks, threaded) do range
            for k in done+1:turns
                elements = _resolved_elements(lat, TimeContext(0.0; turn=k - 1))
                history[range, k] = view(q, range)
                _spin_turn!(r, q, lost, range, elements, beam, 0, k - 1)
            end
        end
        done == 0 && (weights_half = _average_weights(T, turns ÷ 2))
        weights = _average_weights(T, turns)
        _each_chunk(chunks, threaded) do range
            for i in range
                lost[i] && continue
                row = view(history, i, :)
                done == 0 && ((field[i], tune[i], _) =
                    _average_spin(row, weights_half, n0, T(on_orbit.tune)))
                n, ν, p = _average_spin(row, weights, n0, T(on_orbit.tune))
                change[i] = max(norm(n - field[i]), abs(rem(ν - tune[i], one(T), RoundNearest)))
                field[i], tune[i], plim[i] = n, ν, p
            end
        end
        done = turns
        all(i -> lost[i] || change[i] <= tol, 1:npart) && break
        2 * turns > max_turns && break
        turns *= 2
    end
    late = [i for i in 1:npart if !lost[i] && !(change[i] <= tol)]
    isempty(late) || @warn "invariant_spin_field: not converged to tol=$tol after $done " *
        "turns for $(length(late)) of $npart points; largest change $(maximum(change[late])). " *
        "The points may be close to a spin resonance or on chaotic orbits; try a larger max_turns."
    result = Matrix{T}(undef, npart, 3)
    for i in 1:npart
        lost[i] && (tune[i] = plim[i] = change[i] = T(NaN))
        result[i, :] = lost[i] ? fill(T(NaN), 3) : field[i]
    end
    return (; n=result, tune=tune, plim=plim, error=change, nturns=done)
end

function invariant_spin_field(lat::Lattice, r::SVector{6,S}, beam::Beam{T}; kwargs...) where {S,T}
    U = promote_type(S, T)
    f = invariant_spin_field(lat, Matrix{U}(reshape(collect(r), 1, 6)), beam; kwargs...)
    return (; n=SVector{3,U}(f.n), tune=f.tune[1], plim=f.plim[1], error=f.error[1], nturns=f.nturns)
end

# A unit vector across n0.
@inline function _across(n0::SVector{3,T}) where T
    e = abs(n0[3]) < T(0.9) ? SVector{3,T}(0, 0, 1) : SVector{3,T}(1, 0, 0)
    return normalize(e - dot(e, n0) * n0)
end

# The field after the rotation `q` from the start, and the angle about it of the spin that
# started along `start`. The angle is measured from axes that depend on the point in phase
# space only: `e` without its component along the field there.
@inline function _precession_angle(q, n, start, e)
    nk = _rotate_vector(q, n)
    u = normalize(e - dot(e, nk) * nk)
    s = _rotate_vector(q, start)
    return nk, atan(dot(s, cross(nk, u)), dot(s, u))
end

# Removes the rounding error of the length of a rotation; a spin keeps its length anyway.
@inline _renormalize(q::SVector{4,T}) where T = q * ((3 - dot(q, q)) / 2)
@inline _renormalize(S::SVector{3}) = S

# Field at the start, tune and |⟨n⟩| from the rotations `q[k]` of k-1 turns.
function _average_spin(q, weights::Vector{T}, n0::SVector{3,T}, tune0::T) where T
    turns = length(weights)
    total = zero(SVector{3,T})
    for k in 1:turns
        total += weights[k] * _rotate_vector(_quaternion_inverse(q[k]), n0)
    end
    n = total / norm(total)

    e = _across(n0)
    start = normalize(e - dot(e, n) * n)
    average = zero(SVector{3,T})
    angle0 = zero(T)
    advance = zero(T)
    expected = -T(2pi) * tune0
    for k in 1:turns
        nk, angle = _precession_angle(q[k], n, start, e)
        average += weights[k] * nk
        k > 1 && (advance += weights[k] * (expected + rem(angle - angle0 - expected, T(2pi), RoundNearest)))
        angle0 = angle
    end
    advance /= one(T) - weights[1]
    return n, mod(-advance / T(2pi), one(T)), norm(average)
end

# =============================================================================
# Radiative polarization
# =============================================================================

"""
    SpinPolarization

Radiative polarization of a stored beam, returned by [`radiative_polarization`](@ref).

- `polarization`: equilibrium polarization along `n0` (Derbenev and Kondratenko); positive
  means parallel to `n0`
- `time`: time constant of the approach to it, in seconds
- `polarization_st`, `time_st`: the same without depolarization
- `time_depolarization`: time constant of the depolarization alone, in seconds
- `s`, `n0`: as in [`SpinResult`](@ref)
- `dn_ddelta`: `(N+1) x 3` matrix, the derivative `γ ∂n/∂γ` of the invariant spin field with
  respect to the relative energy, on the closed orbit at every element boundary
- `tune`: spin tune
"""
struct SpinPolarization{T}
    polarization::T
    time::T
    polarization_st::T
    time_st::T
    time_depolarization::T
    s::Vector{T}
    n0::Matrix{T}
    dn_ddelta::Matrix{T}
    tune::T
end

# Enough integration steps, and an even number for Simpson's rule, to follow a spin that
# turns by `aγ·angle` in the element.
_polarization_steps(n::Int, turn) = (m = max(n, 4, ceil(Int, abs(turn) / 0.15)); m + isodd(m))

_for_polarization(elem::AbstractElement, aγ) = elem
_for_polarization(elem::_SLICED_MULTIPOLE, aγ) = _replace_element_fields(elem, (
    num_int_steps=_polarization_steps(elem.num_int_steps, 0.0), rad=0))
_for_polarization(elem::_SLICED_BEND, aγ) = _replace_element_fields(elem, (
    num_int_steps=_polarization_steps(elem.num_int_steps, aγ * elem.angle), rad=0))
# An `ExactSBend` without steps has no multipoles, and must not get them with the steps. The
# factor is there because Enzyme in reverse mode fails on a branch between two elements.
function _for_polarization(elem::ExactSBend{T}, aγ) where T
    on = T(elem.num_int_steps != 0)
    return _replace_element_fields(elem, (
        num_int_steps=_polarization_steps(elem.num_int_steps, aγ * elem.angle), rad=0,
        polynom_a=on * elem.polynom_a, polynom_b=on * elem.polynom_b,
        kick_angle=on * elem.kick_angle))
end
_for_polarization(elem::Wiggler, aγ) = Wiggler(elem.L; name=elem.name, lw=elem.lw, Bmax=elem.Bmax,
    Nsteps=max(elem.Nsteps, _wiggler_steps(elem.By, elem.Bx, 40)), By=elem.By, Bx=elem.Bx,
    energy=elem.energy, mass=elem.mass, charge=elem.charge, t1=elem.t1, t2=elem.t2, r1=elem.r1, r2=elem.r2)
# The orbit in an `LBend` is one matrix; `SBend` with its field can be sampled inside.
function _for_polarization(elem::LBend, aγ)
    h = elem.angle / elem.L
    return SBend(elem.L, elem.angle, elem.e1, elem.e2; name=elem.name,
                 polynom_b=[h * elem.by_error, elem.K, 0, 0], fint1=elem.fint1, fint2=elem.fint2,
                 gap=elem.full_gap, t1=elem.t1, t2=elem.t2, r1=elem.r1, r2=elem.r2,
                 num_int_steps=_polarization_steps(4, aγ * elem.angle))
end

# Only compared with a limit; the Enzyme extension marks it as having no derivative.
_smallest_singular_value(A::AbstractMatrix) = minimum(svdvals(A))

# One turn from `r` with samples of the field in the magnets and, with zero length, at every
# element boundary.
function _record_turn(elements, r::SVector{6,T}, beam::Beam) where T
    q = _identity_rotation(zero(T))
    none = zero(SVector{3,T})
    samples = [(r, q, none, zero(T), zero(T))]
    boundary = [1]
    for elem in elements
        P = typeof(get_length(elem))
        sc = SpinContext(P(beti(beam)), P(beam.beta * beam.gamma), P(beam.anomaly),
                         _FieldRecorder(samples), nothing)
        r, q = _spin_pass(elem, r, q, sc)
        check_lost(r) && error("radiative_polarization: a particle next to the closed orbit is lost")
        push!(samples, (r, q, none, zero(T), zero(T)))
        push!(boundary, length(samples))
    end
    return samples, boundary
end

"""
    radiative_polarization(lat, beam; dp=0, orbit=nothing, h=1e-6) -> SpinPolarization

Equilibrium polarization of an electron, positron or muon beam in a ring, and the time in
which it builds up, from the formula of Derbenev and Kondratenko,

    P = 8/(5√3) · ∮ κ³ û·(n0 - ∂n/∂δ) ds / ∮ κ³ [1 - 2/9 (n0·v̂)² + 11/18 |∂n/∂δ|²] ds,

with the curvature `κ` of the orbit, the direction `û` to which the Sokolov-Ternov effect
turns the spins, and the derivative `∂n/∂δ` of the invariant spin field with respect to the
relative energy, all on the closed orbit. `∂n/∂δ` comes from the linear part of the orbit and
spin motion, so the resonances it shows are those of first order, `ν = k ± Q`.

`dp` and `orbit` select the closed orbit as in [`closed_orbit_spin`](@ref). With an RF cavity and
its six-dimensional `orbit`, synchrotron motion is included; without, the energy of a particle
is constant between photons. The magnets radiate whatever their `rad` flags are, and are
integrated in steps small enough for the spin. `h` is the step of the finite differences.

```julia
p = radiative_polarization(ring, beam)
p.polarization, p.time / 60        # equilibrium, and minutes to reach it
```

# Enzyme

Forward and reverse mode:

```julia
using Enzyme
ring(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(0.5), SBend(1.0, 0.3),
                                  Corrector(0.0, 0.0, k[2]), Drift(0.5),
                                  Quadrupole(0.25, -1.2), Drift(1.0)]; periodic=true)
f(k) = radiative_polarization(ring(k), Beam(3e9)).polarization
gradient(set_runtime_activity(Reverse), f, [1.2, 1e-3])[1]      # [∂P/∂k1, ∂P/∂kick]
```

It compiles for up to two minutes. `∂n/∂δ` is a finite difference, which limits the derivative
to about six digits.
"""
function radiative_polarization(lat::Lattice, beam::Beam{T}; dp::Real=zero(T),
                                orbit::Union{Nothing,AbstractVector}=nothing,
                                h::Real=1e-6) where T
    _check_spin_beam(beam)
    _check_flip_beam(beam)
    _require_periodic(lat, "radiative_polarization")
    h > 0 || throw(ArgumentError("h must be positive"))
    aγ = beam.anomaly * beam.gamma
    elements = AbstractElement[]                             # see `_elements_at`
    for e in _resolved_elements(lat, TimeContext(0.0))
        push!(elements, _for_polarization(e, aγ))
    end
    fine = Lattice(elements; periodic=true)
    if orbit !== nothing         # that of the finer steps, next to the given one
        orbit = find_closed_orbit_6d(fine, beam; x0=SVector{6,T}(orbit))
    end
    on_orbit = closed_orbit_spin(fine, beam; dp=dp, orbit=orbit)
    r0 = SVector{6,T}(on_orbit.orbit[1, :])
    n0 = SVector{3,T}(on_orbit.n0[1, :])

    centre, boundary = _record_turn(fine.elements, r0, beam)
    ahead = [first(_record_turn(fine.elements, r0 + T(h) * _unit6(T, j), beam)) for j in 1:6]
    behind = [first(_record_turn(fine.elements, r0 - T(h) * _unit6(T, j), beam)) for j in 1:6]
    # derivatives of the orbit and of the transported n0 with respect to the start
    jacobian(k) = reduce(hcat, ntuple(j -> (ahead[j][k][1] - behind[j][k][1]) / 2T(h), Val(6)))
    turned(k) = reduce(hcat, ntuple(j -> (_rotate_vector(ahead[j][k][2], n0) -
                                          _rotate_vector(behind[j][k][2], n0)) / 2T(h), Val(6)))

    # n(z) = n0 + N z with N M = R N + D, in the two directions across n0
    last_sample = length(centre)
    e1 = normalize(cross(n0, abs(n0[3]) < 0.9 ? SVector{3,T}(0, 0, 1) : SVector{3,T}(1, 0, 0)))
    across = hcat(e1, cross(n0, e1))
    R = across' * _rotation_matrix(centre[last_sample][2]) * across
    M = jacobian(last_sample)
    system = kron(M', Matrix{T}(I, 2, 2)) - kron(Matrix{T}(I, 6, 6), Matrix(R))
    _smallest_singular_value(system) > 1e-9 || throw(ArgumentError(
        "radiative_polarization: the spin tune $(on_orbit.tune) lies on a resonance ν = k ± Q " *
        "of first order, where the invariant spin field has no linear part"))
    N = across * reshape(system \ vec(Matrix(across' * turned(last_sample))), 2, 6)

    function field_slope(k)
        r, q = centre[k]
        p = _momentum_norm(r[6], beti(beam))
        shrink = (beti(beam) + r[6]) / p^2            # of px and py per unit of δE
        photon = SVector{6,T}(0, r[2] * shrink, 0, r[4] * shrink, 0, 1) * (beti(beam) + r[6])
        start = jacobian(k) \ photon
        return _rotate_vector(q, SVector{3,T}(N * start)) + turned(k) * start
    end

    build_up = source = lost_st = lost_diffusion = zero(T)
    radius = classical_radius(beam)
    compton = T(QUANTUM_CONSTANT_EV_M) / beam.mass * T(32 * sqrt(3) / 55)
    for (k, (r, q, b, irho, weight)) in enumerate(centre)
        (iszero(weight) || iszero(b)) && continue
        rate, v, up, slope = _sokolov_ternov(r, b[1], b[2], b[3], radius, compton, beti(beam),
                                             beam.beta * beam.gamma)
        w = rate * weight * (one(T) + irho * r[1]) * slope
        n = _rotate_vector(q, n0)
        d = field_slope(k)
        build_up += w * dot(up, n)
        source -= w * dot(up, d)
        lost_st += w * (one(T) - T(2 / 9) * dot(n, v)^2)
        lost_diffusion += w * T(11 / 18) * dot(d, d)
    end
    lost_st > 0 || throw(ArgumentError("radiative_polarization: the closed orbit meets no magnetic field"))
    circumference = total_length(fine)
    seconds(per_turn) = circumference / (beam.beta * T(C_LIGHT)) / per_turn
    slopes = Matrix{T}(undef, length(boundary), 3)
    for (i, k) in enumerate(boundary)
        slopes[i, :] = field_slope(k)
    end
    limit = T(_ST_POLARIZATION)
    return SpinPolarization{T}(limit * (build_up + source) / (lost_st + lost_diffusion),
                               seconds(lost_st + lost_diffusion), limit * build_up / lost_st,
                               seconds(lost_st), seconds(lost_diffusion), on_orbit.s,
                               on_orbit.n0, slopes, on_orbit.tune)
end
