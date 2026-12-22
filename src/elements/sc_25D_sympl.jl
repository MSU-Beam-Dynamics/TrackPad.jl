# =============================================================================
# 2.5-D symplectic space charge (J. Qiang, LBNL-2001674)
#
# Potential and field of a bi-Gaussian with transverse covariance S (tilt
# included), from one quadrature. The textbook integral is
#
#   phi(r) = ∫_0^∞ [exp(-r'(S + p I)^-1 r / 2) - 1] / sqrt(det(S + p I)) dp,
#
# normalized so that -grad(phi) is `gaussian_beam_field`. With s1^2 <= s2^2 the
# eigenvalues of S, p = s1^2 (1/u^2 - 1) maps it to u in (0, 1], where the
# integrand is still nearly singular at u ~ i s1/s2 for a flat beam. A second
# substitution, u = sinh(k v)/sinh(k) with sinh(k) = sqrt(s2^2/s1^2 - 1), moves
# that point away, so a fixed rule in v does for every aspect ratio: Gauss-Legendre
# in t with v = t^2, which crowds the nodes towards u = 0 where the integrand lives
# for a particle far outside the beam. The node sums are
#
#   phi = Σ w_i (e_i - 1),   E = Σ w_i e_i A_i r,   e_i = exp(-r' A_i r / 2),
#
# with w_i and the symmetric matrices A_i depending on S only: they are computed
# once per kick, not per particle. E is the exact gradient of the same sum, so
# the kick is symplectic to roundoff whatever the quadrature error, and the
# expression is plain arithmetic plus `exp`, so tracking, Taylor maps, Enzyme
# and the GPU kernel share it.
# =============================================================================

function _gauss_legendre_unit(n::Int)
    nodes = zeros(n)
    weights = zeros(n)
    for i in 1:n
        t = cos(pi * (i - 0.25) / (n + 0.5))
        dp = 0.0
        for _ in 1:100
            p0, p1 = 1.0, t
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * t * p1 - (k - 1) * p0) / k
            end
            dp = n * (t * p1 - p0) / (t * t - 1)
            step = p1 / dp
            t -= step
            abs(step) <= 4eps() && break
        end
        p0, p1 = 1.0, t
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * t * p1 - (k - 1) * p0) / k
        end
        dp = n * (t * p1 - p0) / (t * t - 1)
        nodes[i] = (1 - t) / 2                     # map [-1, 1] -> [0, 1]
        weights[i] = 1 / ((1 - t * t) * dp * dp)   # 2/((1-t^2) P'^2), halved
    end
    return ntuple(i -> nodes[i], n), ntuple(i -> weights[i], n)
end

const _SC_NODES = 40
# Nodes and weights in v, from those in t = sqrt(v).
const _SC_V, _SC_W = let (t, w) = _gauss_legendre_unit(_SC_NODES)
    map(abs2, t), map((ti, wi) -> 2 * ti * wi, t, w)
end
const _EULER_GAMMA = 0.5772156649015329

# The covariance-dependent factors of the quadrature: weight w and matrix
# A = [xx xy; xy yy] of every node.
struct _SC25DTable{T}
    w::NTuple{_SC_NODES,T}
    xx::NTuple{_SC_NODES,T}
    xy::NTuple{_SC_NODES,T}
    yy::NTuple{_SC_NODES,T}
end

Base.show(io::IO, ::_SC25DTable{T}) where T = print(io, "_SC25DTable{", T, "}(…)")

@inline _sc_node(t::_SC25DTable, i) = @inbounds (t.w[i], t.xx[i], t.xy[i], t.yy[i])

# Larger and smaller eigenvalue of the covariance.
@inline function _covariance_eigenvalues(sxx, sxy, syy)
    half_difference = (sxx - syy) / 2
    discriminant = half_difference * half_difference + sxy * sxy
    # The branch keeps the derivative of sqrt finite for an exactly round beam.
    radius = discriminant > 0 ? sqrt(discriminant) : zero(discriminant)
    s22 = (sxx + syy) / 2 + radius
    s12 = (sxx * syy - sxy * sxy) / s22     # det/s22: no cancellation when flat
    return s22, s12
end

function _SC25DTable{T}(sxx, sxy, syy) where T
    # Double precision throughout: the entries are rounded to T at the end.
    Sxx, Sxy, Syy = promote(float(sxx), sxy, syy, 1.0)
    s22, s12 = _covariance_eigenvalues(Sxx, Sxy, Syy)
    gap = s22 - s12
    sk = sqrt(max(gap / s12, zero(gap)))
    # Below this the map is u = v to roundoff; the test also avoids 0/0.
    round = sk < 1e-8
    k = asinh(sk)
    jacobian = round ? one(k) : k / sk
    nodes = ntuple(Val(_SC_NODES)) do i
        v = _SC_V[i]
        u = round ? oftype(k, v) : sinh(k * v) / sk
        u2 = u * u
        d = s12 + gap * u2
        # A = u^2 [P1/s1^2 + P2/(s1^2 + (s2^2 - s1^2) u^2)], P the projectors on
        # the principal axes, written through S itself: no angle to compute, and
        # nothing singular when the beam is round.
        c0 = u2 * (s12 + s22 * u2) / (s12 * d)
        c1 = -u2 * u2 / (s12 * d)
        (2 * jacobian * _SC_W[i] / u, c0 + c1 * Sxx, c1 * Sxy, c0 + c1 * Syy)
    end
    return _SC25DTable{T}(map(n -> T(n[1]), nodes), map(n -> T(n[2]), nodes),
                          map(n -> T(n[3]), nodes), map(n -> T(n[4]), nodes))
end

@inline _sc_expm1(x::Real) = expm1(x)
@inline _sc_expm1(x) = exp(x) - 1          # series have no expm1

# (Ex, Ey, phi) at (x, y) from the centroid. `table` is anything with `_sc_node`.
@inline function _sc_field_potential(x, y, table)
    xx = x * x
    xy = 2 * x * y
    yy = y * y
    phi = zero(xx)
    gxx = zero(xx)
    gxy = zero(xx)
    gyy = zero(xx)
    @simd for i in 1:_SC_NODES
        w, axx, axy, ayy = _sc_node(table, i)
        em1 = _sc_expm1(-(axx * xx + axy * xy + ayy * yy) / 2)
        we = w * em1
        phi += we
        we += w
        gxx += we * axx
        gxy += we * axy
        gyy += we * ayy
    end
    return gxx * x + gxy * y, gxy * x + gyy * y, phi
end

"""
    gaussian_beam_potential(x, y, sigmax, sigmay) -> phi

Potential of [`gaussian_beam_field`](@ref): `(Ex, Ey) = -∇phi`, with
`phi(0, 0) = 0` (so `phi <= 0`). Far from the beam
`phi ≈ -2 ln r + 2 ln σ̄ + ln 2 - γ_Euler`, `σ̄ = (sigmax + sigmay)/2`. Computed
from Qiang's one-dimensional integral (LBNL-2001674) by quadrature, to better
than 1e-8 relative within 10σ for aspect ratios up to 100; round beams need no
special case.

Each call sets up the quadrature for its beam sizes. To kick many particles, use
[`SpaceCharge25D`](@ref) or [`FrozenSpaceCharge25D`](@ref), which do so once.
"""
gaussian_beam_potential(x::Real, y::Real, sigmax::Real, sigmay::Real) =
    gaussian_beam_potential(promote(float(x), y, sigmax, sigmay)...)

gaussian_beam_potential(x::T, y::T, sigmax::T, sigmay::T) where {T<:Real} =
    _sc_field_potential(x, y, _SC25DTable{T}(Float64(sigmax)^2, 0.0, Float64(sigmay)^2))[3]

# =============================================================================
# Elements
# =============================================================================

"""
    SpaceCharge25D(ds, num_particle; pipe_radius, name=:SC25D, zcut=Inf,
                   smoothing=0, sigma_ref=(0, 0))

Thin, self-consistent 2.5-D symplectic space-charge kick of a Gaussian bunch
(J. Qiang, "A two-and-a-half dimensional symplectic space-charge solver",
LBNL-2001674). The kick integrates the self-field over `ds` metres of
machine; the element itself has zero length.

At every pass the centroid, the transverse covariance `Σ` (tilt included) and
`σz` of the bunch are measured, and every alive macroparticle receives the kick
of the Hamiltonian

    H = K ρ(ẑ) [φ(x̂, ŷ) + g]
    Δpx = K ρ Ex,   Δpy = K ρ Ey,   Δδ = -K ρ'(ẑ) [φ + g]

where hats are coordinates relative to the bunch centroid, `φ` is the potential
of the bi-Gaussian with covariance `Σ` (`(Ex, Ey) = -∇φ`, `φ(0, 0) = 0`), `ρ` the
normalized Gaussian density in `z` with the bunch `σz`, and

    K = N_in r0 ds / (β0³ γ0³),     g = γ_Euler - ln 2 + 2 ln(b / σ̄),

with `r0` the classical radius of the beam species, `b = pipe_radius` and `σ̄`
the mean of the two principal rms sizes. `g` references the potential to zero on
the pipe wall; it is the on-axis geometry factor of the longitudinal space-charge
field. One power of `1/β0` converts the time-like `z` into the line density per
metre. The transverse kick always defocuses.

The moments come from the *source* particles: alive, with `|z| <= zcut` and
inside the pipe, `x² + y² <= b²`. A particle that has left the pipe would
otherwise distort the beam size, and so everyone's kick, without limit. `N_in =
num_particle * n_in / n_total` is the number of real particles the `n_in` source
macroparticles represent. Particles outside either cut still receive the kick;
to remove them, give the lattice apertures.

`smoothing = w` in `[0, 1]` replaces the measured rms sizes in `x` and `y` by
`(1 - w) σ + w σ_ref` with `sigma_ref = (σx_ref, σy_ref)`, keeping the measured
correlation coefficient.

The `ds` of all the kicks in a ring should add up to its circumference; nothing
checks this. See the conventions page for the assumptions of the model.

Space charge is collective: use `track!`/`linepass!` with an `N x 6` matrix, on
the CPU (serial, or `threaded=true`) or with a [`GPULattice`](@ref).
Single-particle tracking and optics reject it: see [`freeze_space_charge`](@ref).
"""
struct SpaceCharge25D{T, N} <: AbstractElement
    name::N
    ds::T
    num_particle::T
    pipe_radius::T
    zcut::T
    smoothing::T
    sigma_ref::SVector{2, T}
end

function SpaceCharge25D(ds, num_particle;
                        pipe_radius,
                        name::Union{Symbol, String} = :SC25D,
                        zcut = Inf, smoothing = 0, sigma_ref = (0, 0))
    # An infinite cut carries no precision: the Float64 default must not turn a
    # Float32 element into a Float64 one.
    T = float(_promote_element_type(ds, num_particle, pipe_radius,
                                    isfinite(zcut) ? zcut : nothing, smoothing, sigma_ref))
    d = T(ds); n = T(num_particle); b = T(pipe_radius); zc = T(zcut); w = T(smoothing)
    length(sigma_ref) == 2 || throw(ArgumentError("sigma_ref must hold (σx_ref, σy_ref)"))
    sref = SVector{2, T}(T(sigma_ref[1]), T(sigma_ref[2]))
    isfinite(d) && d >= zero(T) || throw(ArgumentError("ds must be finite and nonnegative"))
    isfinite(n) && n >= zero(T) || throw(ArgumentError("num_particle must be finite and nonnegative"))
    isfinite(b) && b > zero(T) || throw(ArgumentError("pipe_radius must be finite and positive"))
    zc > zero(T) || throw(ArgumentError("zcut must be positive"))
    zero(T) <= w <= one(T) || throw(ArgumentError("smoothing must lie in [0, 1]"))
    iszero(w) || (all(isfinite, sref) && all(>(zero(T)), sref)) ||
        throw(ArgumentError("smoothing > 0 needs positive, finite sigma_ref"))
    SpaceCharge25D{T, Symbol}(Symbol(name), d, n, b, zc, w, sref)
end

function Adapt.adapt_structure(to, x::SpaceCharge25D)
    SpaceCharge25D(adapt(to, x.ds), adapt(to, x.num_particle);
                   pipe_radius = adapt(to, x.pipe_radius), name = x.name,
                   zcut = adapt(to, x.zcut), smoothing = adapt(to, x.smoothing),
                   sigma_ref = Tuple(x.sigma_ref))
end

"""
    FrozenSpaceCharge25D(K, sigx, sigy, sigz; sigxy=0, xc=0, yc=0, zc=0, g=0,
                         name=:SC25D_FROZEN)

The kick of [`SpaceCharge25D`](@ref) with the bunch moments held fixed: a
single-particle element, so it has a transfer map. It applies the kick of

    H = K ρ(z - zc) [φ(x - xc, y - yc) + g]

for a bunch with rms sizes `sigx`, `sigy`, `sigz` and transverse covariance
`sigxy = <x y>` (zero for an upright beam), strength `K` (`N_in r0 ds / (β0³γ0³)`)
and wall constant `g`; see `SpaceCharge25D` for the definitions. The map is
symplectic to roundoff: field and potential are the gradient and value of one
quadrature sum. `transfer_map`, `findm66_refpts`, `twiss`, `tpsa_map`, Enzyme and
`GPULattice` accept it. Build it from a bunch with [`freeze_space_charge`](@ref).

For aspect ratios up to 100 the field agrees with Bassetti-Erskine to 1e-8 relative
within 10σ and to 1e-4 within 40σ, where a beam pipe usually is. The quadrature is set up when the element is
constructed, so construct a new element to change a beam size.
"""
struct FrozenSpaceCharge25D{T, N} <: AbstractElement
    name::N
    K::T
    xc::T
    yc::T
    zc::T
    sigx::T
    sigy::T
    sigxy::T
    sigz::T
    g::T
    table::_SC25DTable{T}
end

function FrozenSpaceCharge25D(K, sigx, sigy, sigz;
                              sigxy = 0, xc = 0, yc = 0, zc = 0, g = 0,
                              name::Union{Symbol, String} = :SC25D_FROZEN)
    T = float(_promote_element_type(K, sigx, sigy, sigz, sigxy, xc, yc, zc, g))
    vals = map(T, (K, xc, yc, zc, sigx, sigy, sigxy, sigz, g))
    all(isfinite, vals) || throw(ArgumentError("FrozenSpaceCharge25D parameters must be finite"))
    all(>(zero(T)), (vals[5], vals[6], vals[8])) ||
        throw(ArgumentError("FrozenSpaceCharge25D needs positive sigx, sigy, sigz"))
    _covariance_is_usable(sigx^2, sigxy, sigy^2) || throw(ArgumentError(
        "FrozenSpaceCharge25D needs |sigxy| < sigx * sigy (got $sigxy for $(sigx * sigy))"))
    FrozenSpaceCharge25D{T, Symbol}(Symbol(name), vals..., _SC25DTable{T}(sigx^2, sigxy, sigy^2))
end

# Positive definite, with an aspect ratio the quadrature can represent.
function _covariance_is_usable(sxx, sxy, syy)
    (isfinite(sxx) && isfinite(sxy) && isfinite(syy) && sxx > 0 && syy > 0) || return false
    s22, s12 = _covariance_eigenvalues(Float64(sxx), Float64(sxy), Float64(syy))
    return s12 > 1e-12 * s22
end

function Adapt.adapt_structure(to, x::FrozenSpaceCharge25D)
    FrozenSpaceCharge25D(adapt(to, x.K), adapt(to, x.sigx), adapt(to, x.sigy), adapt(to, x.sigz);
                         sigxy = adapt(to, x.sigxy),
                         xc = adapt(to, x.xc), yc = adapt(to, x.yc), zc = adapt(to, x.zc),
                         g = adapt(to, x.g), name = x.name)
end

# =============================================================================
# Bunch moments
# =============================================================================

# Whether a particle is a source of the space-charge field. False for NaN.
struct _SC25DSource{T}
    zcut::T
    radius2::T
end
_SC25DSource{T}(elem::SpaceCharge25D) where T =
    _SC25DSource{T}(T(elem.zcut), T(elem.pipe_radius)^2)
@inline (s::_SC25DSource)(x, y, z) = (abs(z) <= s.zcut) & (x * x + y * y <= s.radius2)

# Sums are taken over fixed blocks of particles, added up in order, so that the
# result does not depend on how many threads computed them: threaded tracking
# reproduces serial tracking bit for bit.
const _SC_BLOCK = 4096

function _block_sums(f::F, n::Int, threaded::Bool, zero_sum::S) where {F,S}
    nblocks = cld(n, _SC_BLOCK)
    nblocks <= 1 && return f(1:n)::S
    blocks = Vector{S}(undef, nblocks)
    range(k) = ((k - 1) * _SC_BLOCK + 1):min(k * _SC_BLOCK, n)
    if threaded
        Threads.@threads for k in 1:nblocks
            blocks[k] = f(range(k))
        end
    else
        for k in 1:nblocks
            blocks[k] = f(range(k))
        end
    end
    return foldl(.+, blocks; init=zero_sum)
end

"""
Moments of the source particles of `elem`: `(n, xc, yc, zc, Sxx, Sxy, Syy, Szz)`,
in double precision. `lost` may be `nothing` when lost particles are `NaN`.
"""
function _sc25d_moments(coords::Matrix{T}, lost, elem::SpaceCharge25D;
                        threaded::Bool=false) where T
    n = size(coords, 1)
    source = _SC25DSource{T}(elem)
    alive(i) = lost === nothing || @inbounds iszero(lost[i])
    count, sx, sy, sz = _block_sums(n, threaded, (0.0, 0.0, 0.0, 0.0)) do range
        c = 0.0; a = 0.0; b = 0.0; d = 0.0
        @inbounds for i in range
            x = coords[i, 1]; y = coords[i, 3]; z = coords[i, 5]
            alive(i) && source(x, y, z) || continue
            c += 1.0; a += x; b += y; d += z
        end
        (c, a, b, d)
    end
    iszero(count) && return ntuple(_ -> 0.0, 8)
    xc = sx / count; yc = sy / count; zc = sz / count
    sxx, sxy, syy, szz = _block_sums(n, threaded, (0.0, 0.0, 0.0, 0.0)) do range
        a = 0.0; b = 0.0; c = 0.0; d = 0.0
        @inbounds for i in range
            x = coords[i, 1]; y = coords[i, 3]; z = coords[i, 5]
            alive(i) && source(x, y, z) || continue
            dx = x - xc; dy = y - yc; dz = z - zc
            a += dx * dx; b += dx * dy; c += dy * dy; d += dz * dz
        end
        (a, b, c, d)
    end
    return (count, xc, yc, zc, sxx / count, sxy / count, syy / count, szz / count)
end

# The same on a device array, where lost particles are NaN: two reductions.
function _sc25d_device_moments(coords::AbstractMatrix{T}, elem::SpaceCharge25D) where T
    source = _SC25DSource{T}(elem)
    x, y, z = view(coords, :, 1), view(coords, :, 3), view(coords, :, 5)
    zero4 = ntuple(_ -> zero(T), 4)
    count, sx, sy, sz = mapreduce(_SC25DFirst{T}(source), _tuple_add, x, y, z; init=zero4)
    iszero(count) && return ntuple(_ -> 0.0, 8)
    xc = sx / count; yc = sy / count; zc = sz / count
    second = mapreduce(_SC25DSecond{T}(source, xc, yc, zc), _tuple_add, x, y, z; init=zero4)
    n = Float64(count)
    return (n, Float64(xc), Float64(yc), Float64(zc), map(s -> Float64(s) / n, second)...)
end

@inline _tuple_add(a, b) = map(+, a, b)

struct _SC25DFirst{T}
    source::_SC25DSource{T}
end
@inline (f::_SC25DFirst{T})(x, y, z) where T =
    f.source(x, y, z) ? (one(T), x, y, z) : (zero(T), zero(T), zero(T), zero(T))

struct _SC25DSecond{T}
    source::_SC25DSource{T}
    xc::T
    yc::T
    zc::T
end
@inline function (f::_SC25DSecond{T})(x, y, z) where T
    f.source(x, y, z) || return (zero(T), zero(T), zero(T), zero(T))
    dx = x - f.xc; dy = y - f.yc; dz = z - f.zc
    return (dx * dx, dx * dy, dy * dy, dz * dz)
end

# K for the whole bunch, `num_particle` real particles.
_sc25d_strength(elem::SpaceCharge25D, r0, betagamma) =
    Float64(elem.num_particle) * Float64(r0) * Float64(elem.ds) / Float64(betagamma)^3

# The frozen kick, in precision T, for moments measured on `n_total` rows. A zero
# kick when there is no charge: no length, no particles, or no source.
function _sc25d_freeze(::Type{T}, elem::SpaceCharge25D, strength, moments, n_total) where T
    count, xc, yc, zc, sxx, sxy, syy, szz = moments
    if iszero(strength) || iszero(count)
        o, z = one(T), zero(T)
        return FrozenSpaceCharge25D{T, Symbol}(elem.name, z, z, z, z, o, o, z, o, z,
                                               _SC25DTable{T}(1.0, 0.0, 1.0))
    end
    w = Float64(elem.smoothing)
    sigx, sigy, sigz = sqrt(sxx), sqrt(syy), sqrt(szz)
    if !iszero(w)
        ratio = sxy / (sigx * sigy)
        sigx = (1 - w) * sigx + w * Float64(elem.sigma_ref[1])
        sigy = (1 - w) * sigy + w * Float64(elem.sigma_ref[2])
        # A bunch without extent in one plane has no correlation to keep.
        sxy = isfinite(ratio) ? ratio * sigx * sigy : 0.0
        sxx, syy = sigx * sigx, sigy * sigy
    end
    _covariance_is_usable(sxx, sxy, syy) && isfinite(sigz) && sigz > 0 || throw(ArgumentError(
        "SpaceCharge25D $(elem.name): the $(Int(count)) particles inside |z| <= $(elem.zcut) and " *
        "the pipe have degenerate rms sizes (σx, σy, σz) = ($sigx, $sigy, $sigz), <xy> = $sxy"))
    K = strength * count / n_total
    # sbar = (s1 + s2)/2 of the principal axes: (s1 + s2)^2 = tr + 2 sqrt(det).
    sbar = sqrt(sxx + syy + 2 * sqrt(sxx * syy - sxy * sxy)) / 2
    g = _EULER_GAMMA - log(2.0) + 2 * log(Float64(elem.pipe_radius) / sbar)
    return FrozenSpaceCharge25D{T, Symbol}(elem.name, T(K), T(xc), T(yc), T(zc),
                                           T(sigx), T(sigy), T(sxy), T(sigz), T(g),
                                           _SC25DTable{T}(sxx, sxy, syy))
end
