# Reference for the spin tests: the Lorentz force and the Thomas-BMT equation,
#
#   dp/d(ct) = e + β×b,
#   dS/d(ct) = P0/(mc) S × [(a + 1/γ) b - aγ/(γ+1) (β·b) β - (a + 1/(γ+1)) β×e],
#
# with p in units of P0, b = qB/P0 and e = qE/(P0 c), integrated with fixed RK4 steps through the
# field of each element. Nothing here comes from TrackPad except the parameters of the elements
# and of the beam.

# x, px, y, py, z, δE as in TrackPad, and the rotation of the spin so far (3x3, by columns)
struct SpinState
    r::SVector{6,Float64}
    S::SMatrix{3,3,Float64,9}
end
SpinState(r) = SpinState(SVector{6,Float64}(r), one(SMatrix{3,3,Float64}))

# u = (x, y, ct, px, py, ps, E, S...) with E in units of P0 c; `h` is the curvature of the frame
function _bmt_rate(u::SVector{16,Float64}, s, field::F, h, G, a) where F
    x, y, ct = u[1], u[2], u[3]
    p, energy = SVector(u[4], u[5], u[6]), u[7]
    S = SMatrix{3,3}(u[SVector(8, 9, 10, 11, 12, 13, 14, 15, 16)])
    e, b = field(x, y, s, ct)
    β, γ = p / energy, energy * G
    path = (1 + h * x) / p[3]
    w = -G * ((a + 1 / γ) * b - a * γ / (γ + 1) * dot(β, b) * β - (a + 1 / (γ + 1)) * cross(β, e))
    dp = (1 + h * x) * energy / p[3] * (e + cross(β, b)) + h * SVector(p[3], 0.0, -p[1])
    w = (1 + h * x) * energy / p[3] * w + SVector(0.0, h, 0.0)       # the frame turns as well
    dS = SMatrix{3,3}(0.0, w[3], -w[2], -w[3], 0.0, w[1], w[2], -w[1], 0.0) * S
    return vcat(SVector(path * p[1], path * p[2], path * energy), dp,
                SVector((1 + h * x) * dot(e, p) / p[3]), SVector{9}(dS))
end

function _bmt_load(state, beam, ct=0.0)
    r, beti = state.r, 1 / beam.beta
    p2 = 1 + 2 * beti * r[6] + r[6]^2
    return vcat(SVector(r[1], r[3], ct, r[2], r[4], sqrt(p2 - r[2]^2 - r[4]^2), beti + r[6]),
                SVector{9}(state.S))
end

_bmt_store(u, beam, z) = SpinState(SVector(u[1], u[4], u[2], u[5], z, u[7] - 1 / beam.beta),
                                   SMatrix{3,3}(u[SVector(8, 9, 10, 11, 12, 13, 14, 15, 16)]))

function _bmt_run(u, field::F, from, to, n, h, beam) where F
    G, a = beam.beta * beam.gamma, beam.anomaly
    d = (to - from) / n
    for i in 0:n-1
        s = from + i * d
        k1 = _bmt_rate(u, s, field, h, G, a)
        k2 = _bmt_rate(u + d / 2 * k1, s + d / 2, field, h, G, a)
        k3 = _bmt_rate(u + d / 2 * k2, s + d / 2, field, h, G, a)
        k4 = _bmt_rate(u + d * k3, s + d, field, h, G, a)
        u += d / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return u
end

const NO_FIELD = zero(SVector{3,Float64})

# Through a static magnetic field b(x, y) of length L
function bmt_magnet(state, b::F, L, beam; h=0.0, n=400) where F
    u = _bmt_run(_bmt_load(state, beam), (x, y, s, ct) -> (NO_FIELD, b(x, y)), 0.0, L, n, h, beam)
    return _bmt_store(u, beam, state.r[5] + L / beam.beta - u[3])
end

# Through a field of no length whose integral along `s` is `K`
function bmt_impulse(state, K, beam)
    u = _bmt_load(state, beam)
    pin = SVector{16}(ntuple(i -> i <= 3 ? 0.0 : 1.0, 16))            # no change of place
    G, a, n = beam.beta * beam.gamma, beam.anomaly, 20
    rate(v) = pin .* _bmt_rate(v, 0.0, (x, y, s, ct) -> (NO_FIELD, K), 0.0, G, a)
    for _ in 1:n
        k1 = rate(u); k2 = rate(u + k1 / 2n); k3 = rate(u + k2 / 2n); k4 = rate(u + k3 / n)
        u += (k1 + 2k2 + 2k3 + k4) / 6n
    end
    return _bmt_store(u, beam, state.r[5])
end

function _multipole(pb, pa)
    return function (x, y)
        f = sum((pb[i] + im * pa[i]) * (x + im * y)^(i - 1) for i in eachindex(pb))
        return SVector(imag(f), real(f), 0.0)
    end
end
_strengths(elem, order, k) = ntuple(i -> elem.polynom_b[i] + (i == order ? k : 0.0), 4), Tuple(elem.polynom_a)

bmt(elem::Drift, state, beam; kw...) = bmt_magnet(state, (x, y) -> NO_FIELD, elem.L, beam; n=1)
bmt(elem::Quadrupole, state, beam; n=400) =
    bmt_magnet(state, _multipole(_strengths(elem, 2, elem.k1)...), elem.L, beam; n=n)
bmt(elem::Sextupole, state, beam; n=400) =
    bmt_magnet(state, _multipole(_strengths(elem, 3, elem.k2 / 2)...), elem.L, beam; n=n)
bmt(elem::Octupole, state, beam; n=400) =
    bmt_magnet(state, _multipole(_strengths(elem, 4, elem.k3 / 6)...), elem.L, beam; n=n)
bmt(elem::Corrector, state, beam; n=400) =
    bmt_magnet(state, (x, y) -> SVector(elem.ykick, -elem.xkick, 0.0) / elem.L, elem.L, beam; n=n)
function bmt(elem::Solenoid, state, beam; n=400)
    end_field(state, sign) = bmt_impulse(state, -sign * elem.ks / 2 * SVector(state.r[1], state.r[3], 0.0), beam)
    state = bmt_magnet(end_field(state, 1), (x, y) -> SVector(0.0, 0.0, elem.ks), elem.L, beam; n=n)
    return end_field(state, -1)
end
# sector magnet without fringe
function bmt(elem::TrackPad.ExactSBend, state, beam; n=400)
    h = elem.angle / elem.L
    return bmt_magnet(state, (x, y) -> SVector(0.0, h, 0.0), elem.L, beam; h=h, n=10n)
end

# A wave with the speed of the reference particle that fills the cavity; see
# `structure_reference` in verify_low_energy.jl. The width `w` of its ends goes to zero.
function bmt(elem::RFCavity, state, beam; kw...)
    a, b, c = (_bmt_wave(elem, state, beam, w) for w in (4e-3, 2e-3, 1e-3))
    return SpinState((8c.r - 6b.r + a.r) / 3, (8c.S - 6b.S + a.S) / 3)
end

function _bmt_wave(elem, state, beam, w)
    k = 2pi * elem.freq / TrackPad.C_LIGHT
    kz, L, margin = k / beam.beta, elem.L, 10w
    top, phase = elem.charge * elem.volt / p0c(beam) / L, elem.philag - pi / 2
    function field(x, y, s, ct)
        a, b = tanh(s / w), tanh((s - L) / w)
        h, h1 = top * (a - b) / 2, top * (b^2 - a^2) / 2w
        h2 = top * (b * (1 - b^2) - a * (1 - a^2)) / w^2
        sn, cs = sincos(kz * s - k * ct + phase)
        dds, ddt = h1 * cs - kz * h * sn, k * h * sn
        es = h * cs - (x^2 + y^2) / 4 * (h2 * cs - 2kz * h1 * sn - (kz^2 - k^2) * h * cs)
        return SVector(-x / 2 * dds, -y / 2 * dds, es), SVector(-y / 2 * ddt, x / 2 * ddt, 0.0)
    end
    u = _bmt_load(state, beam, -state.r[5])
    outside(u, s) = u + SVector{16}(ntuple(i -> i <= 2 ? s * u[3+i] / u[6] : i == 3 ? s * u[7] / u[6] : 0.0, 16))
    u = _bmt_run(outside(u, -margin), field, -margin, L + margin, ceil(Int, (L + 2margin) / (w / 40)), 0.0, beam)
    u = outside(u, -margin)
    return _bmt_store(u, beam, L / beam.beta - u[3])
end

# A line or one turn: coordinates and rotation, as from `spin_map`
function bmt_map(line::Lattice, r, beam; n=400)
    state = SpinState(r)
    for elem in line.elements
        state = bmt(elem, state, beam; n=n)
    end
    return state.r, state.S
end
