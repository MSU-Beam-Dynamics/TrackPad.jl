"""
    SpaceCharge25D(ds, num_particle; pipe_radius, name=:SC25D, zcut=Inf,
                   smoothing=0.0, sigma_ref=(0.0, 0.0))

Thin, self-consistent 2.5-D symplectic space-charge kick of a Gaussian bunch
(J. Qiang, "A two-and-a-half dimensional symplectic space-charge solver",
LBNL-2001674). The kick integrates the self-field over `ds` metres of
machine; the element itself has zero length.

At every pass the rms moments of the bunch are taken from the alive
macroparticles with `|z| <= zcut` (with [`beam_covariance`](@ref)), and every
alive macroparticle receives the kick of the Hamiltonian

    H = K ρ(ẑ) [φ(x̂, ŷ) + g]
    Δpx = K ρ Ex,   Δpy = K ρ Ey,   Δδ = -K ρ'(ẑ) [φ + g]

where hats are coordinates relative to the bunch centroid, `(Ex, Ey) =
gaussian_beam_field(x̂, ŷ, σx, σy)` (Bassetti-Erskine), `φ` is its potential
(`E = -∇φ`, `φ(0, 0) = 0`), `ρ` the normalized Gaussian density in `z` with the
bunch `σz`, and

    K = N_in r0 ds / (β0³ γ0³),     g = γ_Euler - ln 2 + 2 ln(b / σ̄),

with `N_in = num_particle * n_in / n_total` the real particles represented by
the `n_in` macroparticles inside the cut, `r0` the classical radius of the
beam species, `b = pipe_radius` and `σ̄ = (σx + σy)/2`. `g` references the
potential to zero on the pipe wall; it is the on-axis geometry factor of the
longitudinal space-charge field. One power of `1/β0` converts the time-like `z`
into the line density per metre. The kick always defocuses.

`smoothing = w` in `[0, 1]` replaces the measured transverse rms sizes by
`(1 - w) σ + w σ_ref` with `sigma_ref = (σx_ref, σy_ref)`.

Space charge is collective: use `track!`/`linepass!` with an `N x 6` matrix
(serial only). Single-particle tracking, optics and `GPULattice` reject it.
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
                        zcut = Inf, smoothing = 0.0, sigma_ref = (0.0, 0.0))
    T = float(_promote_element_type(ds, num_particle, pipe_radius, zcut, smoothing, sigma_ref))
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
    FrozenSpaceCharge25D(K, sigx, sigy, sigz; xc=0, yc=0, zc=0, g=0,
                         name=:SC25D_FROZEN)

The kick of [`SpaceCharge25D`](@ref) with the bunch moments held fixed: a
single-particle element, so it has a transfer map. It applies the kick of

    H = K ρ(z - zc) [φ(x - xc, y - yc) + g]

with bunch sizes `sigx`, `sigy`, `sigz`, strength `K` (`N_in r0 ds / (β0³γ0³)`)
and wall constant `g`; see `SpaceCharge25D` for the definitions. Because the
moments are constant, the map is exactly symplectic up to the quadrature
error of `φ`. `transfer_map`, `findm66_refpts`, `tpsa_map` and Enzyme accept it.
Build it from a bunch with [`freeze_space_charge`](@ref).

The TPSA map evaluates both the field and the potential from Qiang's integral,
because PolySeries has no Faddeeva function of a series. Scalar tracking uses
Bassetti-Erskine. The two agree to the quadrature accuracy (< 1e-8 relative
within 10σ).
"""
struct FrozenSpaceCharge25D{T, N} <: AbstractElement
    name::N
    K::T
    xc::T
    yc::T
    zc::T
    sigx::T
    sigy::T
    sigz::T
    g::T
end

function FrozenSpaceCharge25D(K, sigx, sigy, sigz;
                              xc = 0.0, yc = 0.0, zc = 0.0, g = 0.0,
                              name::Union{Symbol, String} = :SC25D_FROZEN)
    T = float(_promote_element_type(K, sigx, sigy, sigz, xc, yc, zc, g))
    vals = map(T, (K, xc, yc, zc, sigx, sigy, sigz, g))
    all(isfinite, vals) || throw(ArgumentError("FrozenSpaceCharge25D parameters must be finite"))
    all(>(zero(T)), (vals[5], vals[6], vals[7])) ||
        throw(ArgumentError("FrozenSpaceCharge25D needs positive sigx, sigy, sigz"))
    FrozenSpaceCharge25D{T, Symbol}(Symbol(name), vals...)
end

function Adapt.adapt_structure(to, x::FrozenSpaceCharge25D)
    FrozenSpaceCharge25D(adapt(to, x.K), adapt(to, x.sigx), adapt(to, x.sigy), adapt(to, x.sigz);
                         xc = adapt(to, x.xc), yc = adapt(to, x.yc), zc = adapt(to, x.zc),
                         g = adapt(to, x.g), name = x.name)
end
