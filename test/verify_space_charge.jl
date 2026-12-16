using Test
using TrackPad
using StaticArrays
using LinearAlgebra
using Random
using Statistics
using PolySeries

# 2.5-D symplectic space charge (SpaceCharge25D). Every reference here is
# independent of src/: the textbook q-integral for the potential of a
# bi-Gaussian, Laslett's linear space-charge gradient, and the standard
# longitudinal space-charge field with the Gaussian geometry factor.

const γE = 0.5772156649015329

# phi(x, y) = ∫_0^∞ [exp(-x²/(2σx²+q) - y²/(2σy²+q)) - 1] / sqrt((2σx²+q)(2σy²+q)) dq,
# normalized so that -∇phi is `gaussian_beam_field`. Mapped to v ∈ [0, 1) with
# q = c v/(1-v) and summed with a fine Simpson rule.
function potential_reference(x, y, sx, sy; n = 400_001)
    c = 2 * max(sx, sy)^2
    h = 1 / (n - 1)
    s = 0.0
    for i in 1:n
        v = (i - 1) * h
        if i == n
            f = -(x^2 + y^2) / c            # limit of the integrand at v → 1
        else
            q = c * v / (1 - v)
            a = 2sx^2 + q
            b = 2sy^2 + q
            f = expm1(-x^2 / a - y^2 / b) / sqrt(a * b) * c / (1 - v)^2
        end
        w = (i == 1 || i == n) ? 1.0 : (iseven(i) ? 4.0 : 2.0)
        s += w * f
    end
    return s * h / 3
end

const SIZES = ((1e-3, 1e-3), (2e-3, 1e-3), (1e-3, 2e-3), (1e-3, 5e-3), (3e-3, 0.3e-3))
const AMPLITUDES = (0.05, 0.7, 2.0, 4.5, 8.0)

@testset "gaussian_beam_potential" begin
    @testset "matches the q-integral" begin
        for (sx, sy) in SIZES, a in AMPLITUDES
            x, y = 0.8a * sx, -0.6a * sy
            ref = potential_reference(x, y, sx, sy)
            @test isapprox(gaussian_beam_potential(x, y, sx, sy), ref; rtol = 1e-8)
        end
        @test gaussian_beam_potential(0.0, 0.0, 1e-3, 2e-3) == 0.0
    end

    @testset "its gradient is the Bassetti-Erskine field" begin
        for (sx, sy) in SIZES, a in AMPLITUDES
            x, y = 0.8a * sx, 0.6a * sy
            h = 1e-5 * min(sx, sy)
            Ex = -(gaussian_beam_potential(x + h, y, sx, sy) - gaussian_beam_potential(x - h, y, sx, sy)) / 2h
            Ey = -(gaussian_beam_potential(x, y + h, sx, sy) - gaussian_beam_potential(x, y - h, sx, sy)) / 2h
            Fx, Fy = gaussian_beam_field(x, y, sx, sy)
            scale = hypot(Fx, Fy)
            @test abs(Ex - Fx) <= 1e-7 * scale
            @test abs(Ey - Fy) <= 1e-7 * scale
        end
    end

    @testset "far field: line charge with sigma_bar = (sx + sy)/2" begin
        # This fixes the constant g of SpaceCharge25D. Averaging over 8
        # equally spaced angles keeps the monopole and removes the
        # cos(2mθ) multipoles up to m = 7.
        for (sx, sy) in ((1e-3, 1e-3), (2e-3, 1e-3), (1e-3, 2e-3))
            r = 40 * max(sx, sy)
            phibar = sum(gaussian_beam_potential(r * cos(θ), r * sin(θ), sx, sy)
                         for θ in (0:7) .* (π / 8)) / 8
            @test isapprox(phibar + 2log(r), log(2) + 2log((sx + sy) / 2) - γE; atol = 1e-8)
        end
    end

    @testset "accuracy envelope of the quadrature" begin
        # Documented: < 1e-8 relative within 10 sigma_max up to aspect ratio
        # 10; it degrades far outside the beam of very flat beams.
        for (sx, sy) in ((3e-3, 0.3e-3), (0.3e-3, 3e-3)), a in (1.0, 5.0, 10.0)
            x, y = a * sx / sqrt(2), a * sy / sqrt(2)
            ref = potential_reference(x, y, sx, sy; n = 1_000_001)
            @test isapprox(gaussian_beam_potential(x, y, sx, sy), ref; rtol = 1e-8)
        end
    end

    @test gaussian_beam_potential(1f-3, 2f-4, 2f-3, 1f-3) isa Float32
end

@testset "SpaceCharge25D kick" begin
    # Moments frozen: the kick of H = K rho(z) [phi + g] has a symmetric
    # Hessian in (x, y, z), i.e. the map is symplectic.
    m = FrozenSpaceCharge25D(3e-7, 2e-3, 1e-3, 0.3; xc = 1e-4, yc = -2e-4, zc = 0.01, g = 7.5)
    J = [zeros(3, 3) I; -I zeros(3, 3)]
    perm = [1, 3, 5, 2, 4, 6]                     # (x, y, z, px, py, δ) ordering
    for r0 in (SVector(1e-3, 0.0, 5e-4, 0.0, 0.2, 0.0), SVector(-4e-3, 1e-4, 2e-3, 0.0, -0.5, 1e-3))
        M = zeros(6, 6)
        for j in 1:6
            h = j in (1, 3) ? 1e-8 : (j == 5 ? 1e-6 : 1e-8)
            e = SVector{6}(ntuple(k -> k == j ? h : 0.0, 6))
            M[:, j] = (TrackPad._sc25d_kick(r0 + e, m) - TrackPad._sc25d_kick(r0 - e, m)) / 2h
        end
        Mp = M[perm, perm]
        @test norm(Mp' * J * Mp - J) <= 1e-6 * norm(Mp)
    end
end

# Population moments of `rows` of `X`, as the element sees them.
function moments(X, rows)
    S = X[rows, :]
    c = vec(mean(S; dims = 1))
    return c, sqrt(var(S[:, 1]; corrected = false)), sqrt(var(S[:, 3]; corrected = false)),
           sqrt(var(S[:, 5]; corrected = false))
end

function bunch(n; seed = 7, sx = 1.5e-3, sy = 0.6e-3, sz = 0.2)
    rng = MersenneTwister(seed)
    X = randn(rng, n, 6) .* [sx 1e-4 sy 1e-4 sz 1e-3]
    X[:, 1] .+= 2e-4                               # off-centre bunch
    X[:, 5] .+= 0.03
    return X
end

@testset "SpaceCharge25D tracking" begin
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    β, γ, r0 = proton.beta, proton.gamma, classical_radius(proton)
    N, ds, b = 2e11, 2.0, 0.04

    @testset "linear limit is Laslett's gradient; on-axis δ kick is the g-factor field" begin
        X = bunch(20_000)
        c, sx, sy, sz = moments(X, 1:size(X, 1))
        # Two probes appended to the bunch: one just off the centroid, one on
        # the axis of the combined bunch Y (whose moments the element uses).
        n = size(X, 1)
        p1 = [c[1] + 1e-3sx, 0, c[3] - 1e-3sy, 0, c[5] + 0.4sz, 0]
        onaxis(k) = (n * c[k] + p1[k]) / (n + 1)   # centroid of Y when probe 2 sits on it
        Y = vcat(X, p1', [onaxis(1) 0 onaxis(3) 0 c[5] - 0.7sz 0])
        Z = track(Lattice(AbstractElement[SpaceCharge25D(ds, N; pipe_radius = b)]), Y, proton)
        c2, sx2, sy2, sz2 = moments(Y, 1:size(Y, 1))
        n_line(z) = N * exp(-(z - c2[5])^2 / 2sz2^2) / (sqrt(2π) * sz2) / β   # particles per metre
        # Laslett: Δpx = 2 r0 λ ds x̂ / (β²γ³ σx (σx + σy)) for x̂ ≪ σx.
        p = size(X, 1) + 1
        λ = n_line(Y[p, 5])
        @test isapprox(Z[p, 2] - Y[p, 2], 2r0 * λ * ds * (Y[p, 1] - c2[1]) / (β^2 * γ^3 * sx2 * (sx2 + sy2)); rtol = 1e-5)
        @test isapprox(Z[p, 4] - Y[p, 4], 2r0 * λ * ds * (Y[p, 3] - c2[3]) / (β^2 * γ^3 * sy2 * (sx2 + sy2)); rtol = 1e-5)
        # Longitudinal space charge on axis: ΔE = q E_s ds with
        # E_s = -(g / 4πε0 γ²) ∂(q λ)/∂s, g = 2 ln(b/σ̄) - ln 2 + γ_E, s = β z.
        q = size(X, 1) + 2
        g = 2log(b / ((sx2 + sy2) / 2)) - log(2) + γE
        dλds = -n_line(Y[q, 5]) * (Y[q, 5] - c2[5]) / sz2^2 / β
        # Δδ = q E_s ds / (P0 c), P0 c = β γ m c².
        @test isapprox(Z[q, 6] - Y[q, 6], -r0 * g * ds * dλds / (β * γ^3); rtol = 1e-9)
        @test abs(Z[q, 2] - Y[q, 2]) <= 1e-9 * abs(Z[p, 2] - Y[p, 2])   # on axis: no transverse kick
        @test abs(Z[q, 4] - Y[q, 4]) <= 1e-9 * abs(Z[p, 4] - Y[p, 4])
        @test Z[:, [1, 3, 5]] == Y[:, [1, 3, 5]]           # a kick: positions untouched
    end

    @testset "every particle gets K rho (E, -rho'/rho (phi + g))" begin
        X = bunch(5_000)
        zcut = 0.25
        lost = falses(size(X, 1)); lost[1:50] .= true
        X[1:50, :] .= 1.0                     # lost particles must not source
        X[51:60, 5] .= 0.6                    # outside the cut: kicked, not sources
        sc = SpaceCharge25D(ds, N; pipe_radius = b, zcut = zcut)
        Z = track!(copy(X), Lattice(AbstractElement[sc]), proton; lost = copy(lost))
        inside = findall(i -> !lost[i] && abs(X[i, 5]) <= zcut, 1:size(X, 1))
        c, sx, sy, sz = moments(X, inside)
        K = N * length(inside) / size(X, 1) * r0 * ds / (β * γ)^3
        g = γE - log(2) + 2log(b / ((sx + sy) / 2))
        maxerr = 0.0
        for i in 51:size(X, 1)
            xh, yh, zh = X[i, 1] - c[1], X[i, 3] - c[3], X[i, 5] - c[5]
            ρ = exp(-zh^2 / 2sz^2) / (sqrt(2π) * sz)
            Ex, Ey = gaussian_beam_field(xh, yh, sx, sy)
            ϕ = gaussian_beam_potential(xh, yh, sx, sy) + g
            exp6 = SVector(X[i, 2] + K * ρ * Ex, X[i, 4] + K * ρ * Ey, X[i, 6] + K * ρ * zh * ϕ / sz^2)
            got = SVector(Z[i, 2], Z[i, 4], Z[i, 6])
            maxerr = max(maxerr, maximum(abs.(got - exp6) ./ (abs.(exp6 - SVector(X[i, 2], X[i, 4], X[i, 6])) .+ 1e-300)))
        end
        @test maxerr < 1e-9
        @test all(isnan, Z[1:50, :])
        @test all(isfinite, Z[51:end, :])
    end

    @testset "defocusing for either charge sign" begin
        for q in (1.0, -1.0)
            beam = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON, charge = q)
            X = bunch(2_000)
            Z = track(Lattice(AbstractElement[SpaceCharge25D(ds, N; pipe_radius = b)]), X, beam)
            c = vec(mean(X; dims = 1))
            @test all((Z[:, 2] - X[:, 2]) .* (X[:, 1] .- c[1]) .>= 0)
            @test all((Z[:, 4] - X[:, 4]) .* (X[:, 3] .- c[3]) .>= 0)
        end
    end

    @testset "smoothing, round beams, Float32, no-op cases" begin
        X = bunch(3_000)
        lat(e) = Lattice(AbstractElement[e])
        c, sx, sy, sz = moments(X, 1:size(X, 1))
        # smoothing = 1 replaces the measured sizes by sigma_ref.
        A = track(lat(SpaceCharge25D(ds, N; pipe_radius = b, smoothing = 1.0, sigma_ref = (2sx, sy))), X, proton)
        i = 17
        K = N * r0 * ds / (β * γ)^3
        ρ = exp(-(X[i, 5] - c[5])^2 / 2sz^2) / (sqrt(2π) * sz)
        @test isapprox(A[i, 2] - X[i, 2], K * ρ * gaussian_beam_field(X[i, 1] - c[1], X[i, 3] - c[3], 2sx, sy)[1]; rtol = 1e-10)
        # An exactly round bunch (x and y columns identical) is not special.
        R = copy(X); R[:, 3] = R[:, 1]
        @test all(isfinite, track(lat(SpaceCharge25D(ds, N; pipe_radius = b)), R, proton))
        # Float32 coordinates with a Float64 beam.
        F = track(lat(SpaceCharge25D(ds, N; pipe_radius = b)), Float32.(X), proton)
        @test eltype(F) == Float32
        @test isapprox(F, track(lat(SpaceCharge25D(ds, N; pipe_radius = b)), X, proton); rtol = 1e-3)
        # No charge, no length, nobody inside the cut: identity.
        @test track(lat(SpaceCharge25D(ds, 0.0; pipe_radius = b)), X, proton) == X
        @test track(lat(SpaceCharge25D(0.0, N; pipe_radius = b)), X, proton) == X
        Xfar = copy(X); Xfar[:, 5] .= 5.0
        @test track(lat(SpaceCharge25D(ds, N; pipe_radius = b, zcut = 1.0)), Xfar, proton) == Xfar
        # linepass! (JuTrack loss convention) takes the same path.
        Y = copy(X); flags = zeros(Int, size(X, 1))
        linepass!(Y, lat(SpaceCharge25D(ds, N; pipe_radius = b)), proton, flags)
        @test Y == track(lat(SpaceCharge25D(ds, N; pipe_radius = b)), X, proton)
        @test get_length(SpaceCharge25D(ds, N; pipe_radius = b)) == 0
    end

    @testset "rejections" begin
        @test_throws ArgumentError SpaceCharge25D(-1.0, N; pipe_radius = b)
        @test_throws ArgumentError SpaceCharge25D(ds, -N; pipe_radius = b)
        @test_throws ArgumentError SpaceCharge25D(ds, N; pipe_radius = 0.0)
        @test_throws ArgumentError SpaceCharge25D(ds, N; pipe_radius = b, zcut = 0.0)
        @test_throws ArgumentError SpaceCharge25D(ds, N; pipe_radius = b, smoothing = 1.5)
        @test_throws ArgumentError SpaceCharge25D(ds, N; pipe_radius = b, smoothing = 0.5)
        @test_throws UndefKeywordError SpaceCharge25D(ds, N)
        sc = SpaceCharge25D(ds, N; pipe_radius = b)
        line = Lattice(AbstractElement[Drift(1.0), sc])
        X = bunch(100)
        @test_throws ArgumentError track(line, SVector{6}(X[1, :]), proton)
        @test_throws ArgumentError track!(copy(X), line, proton; threaded = true)
        @test_throws ArgumentError GPULattice(line, proton)
        # One particle in the cut has no rms size.
        @test_throws ArgumentError track(Lattice(AbstractElement[sc]), X[1:1, :], proton)
    end
end

# ── Frozen-moment maps ───────────────────────────────────────────────────────

const JSYMP = [0 1 0 0 0 0; -1 0 0 0 0 0; 0 0 0 1 0 0; 0 0 -1 0 0 0; 0 0 0 0 0 1; 0 0 0 0 -1 0]

unit6(j) = [k == j ? 1 : 0 for k in 1:6]
# Jacobian of a Taylor map, and the Hessian of its output 2 (Δpx). The Taylor
# coefficient of x_j^2 is half the second derivative.
taylor_jacobian(out) = [PolySeries.element(out[i], unit6(j)) for i in 1:6, j in 1:6]
taylor_hessian2(out) = [PolySeries.element(out[2], unit6(j) + unit6(k)) * (j == k ? 2 : 1)
                        for j in 1:6, k in 1:6]

@testset "FrozenSpaceCharge25D" begin
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    N, ds, b = 2e11, 2.0, 0.04
    X = bunch(4_000)
    sc = SpaceCharge25D(ds, N; pipe_radius = b, name = :SC1)
    line = Lattice(AbstractElement[Drift(1.0), sc, Quadrupole(0.3, 1.2), Drift(0.5),
                                   SpaceCharge25D(ds, N; pipe_radius = b, name = :SC2), Drift(1.0)])

    @testset "freezing reproduces the collective kick" begin
        X0 = copy(X)
        flat = freeze_space_charge(line, X, proton)
        @test X == X0                                   # input untouched
        @test flat.elements[2] isa FrozenSpaceCharge25D
        @test flat.elements[5] isa FrozenSpaceCharge25D
        @test flat.elements[2].name == :SC1
        # The second element is frozen on the bunch as it arrives there.
        @test flat.elements[5].sigx != flat.elements[2].sigx
        @test track(flat, X, proton) == track(line, X, proton)   # bit for bit

        fr = freeze_space_charge(sc, X, proton)
        c, sx, sy, sz = moments(X, 1:size(X, 1))
        r0 = classical_radius(proton)
        @test fr.K ≈ N * r0 * ds / (proton.beta * proton.gamma)^3
        @test fr.sigx ≈ sx && fr.sigy ≈ sy && fr.sigz ≈ sz
        # In the line, SC1 sits after a 1 m drift: it sees the drifted bunch.
        drifted = track(Lattice(AbstractElement[Drift(1.0)]), X, proton)
        fr_line = freeze_space_charge(sc, drifted, proton)
        @test all(getfield(fr_line, f) == getfield(flat.elements[2], f) for f in fieldnames(FrozenSpaceCharge25D))
        @test fr.xc != fr_line.xc
        @test fr.g ≈ γE - log(2) + 2log(b / ((sx + sy) / 2))
        # Dead rows (flagged or NaN) are not sources.
        Y = vcat(X, fill(NaN, 3, 6), ones(2, 6))
        lost = vcat(falses(size(X, 1) + 3), trues(2))
        frY = freeze_space_charge(sc, Y, proton; lost = lost)
        @test frY.sigx == fr.sigx && frY.K ≈ fr.K * size(X, 1) / size(Y, 1)
        # No charge: a zero kick.
        z = freeze_space_charge(SpaceCharge25D(ds, 0.0; pipe_radius = b), X, proton)
        @test iszero(z.K)
        @test track(Lattice(AbstractElement[z]), X, proton) == X
    end

    fr = freeze_space_charge(sc, X, proton)
    one_elem = Lattice(AbstractElement[fr])
    refs = (SVector(fr.xc + 0.4fr.sigx, 1e-5, fr.yc - 0.7fr.sigy, 0.0, fr.zc + 0.3fr.sigz, 1e-4),
            SVector(fr.xc - 2.5fr.sigx, 0.0, fr.yc + 1.5fr.sigy, 2e-5, fr.zc - 1.1fr.sigz, 0.0))

    @testset "Taylor map: field from the integral equals Bassetti-Erskine" begin
        for (sx, sy) in SIZES, a in (0.3, 2.0, 6.0)
            x, y = 0.8a * sx, -0.6a * sy
            Ex, Ey, phi = TrackPad._gl_beam_field_potential(x, y, sx, sy)
            Fx, Fy = gaussian_beam_field(x, y, sx, sy)
            @test abs(Ex - Fx) <= 1e-8 * hypot(Fx, Fy)
            @test abs(Ey - Fy) <= 1e-8 * hypot(Fx, Fy)
            @test phi ≈ gaussian_beam_potential(x, y, sx, sy) rtol = 1e-12
        end
    end

    @testset "TPSA map = finite differences, symplectic" begin
        for ref in refs
            out = tpsa_map(one_elem, proton; order = 2, closed_orbit = collect(ref))
            J, H2 = taylor_jacobian(out), taylor_hessian2(out)
            @test [PolySeries.cst(out[i]) for i in 1:6] ≈ collect(pass!(fr, ref)) rtol = 1e-12
            Jfd = transfer_map(one_elem, proton; reference = ref)
            @test norm(J - Jfd) <= 1e-6 * norm(J)
            @test norm(J' * JSYMP * J - JSYMP) <= 1e-12 * norm(J)^2
            # Second order: Hessian of Δpx against differences of the kick.
            h = [1e-6, 0, 1e-6, 0, 1e-4, 0]
            Hfd = zeros(6, 6)
            for j in (1, 3, 5), k in (1, 3, 5)
                ej = SVector{6}(ntuple(i -> i == j ? h[j] : 0.0, 6))
                ek = SVector{6}(ntuple(i -> i == k ? h[k] : 0.0, 6))
                f(r) = pass!(fr, r)[2]
                Hfd[j, k] = (f(ref + ej + ek) - f(ref + ej - ek) - f(ref - ej + ek) + f(ref - ej - ek)) / (4h[j] * h[k])
            end
            idx = [1, 3, 5]
            @test norm(H2[idx, idx] - Hfd[idx, idx]) <= 1e-5 * norm(Hfd[idx, idx])
        end
    end

    @testset "maps at every element of a frozen line" begin
        flat = freeze_space_charge(line, X, proton)
        orb = SVector(fr.xc + 1e-4, 0.0, fr.yc, 0.0, fr.zc, 0.0)
        Mend = transfer_map(flat, proton; reference = orb)
        @test norm(Mend' * JSYMP * Mend - JSYMP) <= 1e-6 * norm(Mend)^2
        # The map of each element about the orbit that reaches it, from TPSA;
        # their product is the map of the line.
        r = orb
        product = Matrix{Float64}(I, 6, 6)
        for e in flat.elements
            Mi = taylor_jacobian(tpsa_map(Lattice(AbstractElement[e]), proton; order = 1,
                                          closed_orbit = collect(r)))
            @test norm(Mi' * JSYMP * Mi - JSYMP) <= 1e-12 * norm(Mi)^2
            product = Mi * product
            r = pass!(e, r, 1 / proton.beta)
        end
        @test norm(product - Mend) <= 1e-6 * norm(Mend)
        @test norm(taylor_jacobian(tpsa_map(flat, proton; order = 1, closed_orbit = collect(orb))) - Mend) <=
              1e-6 * norm(Mend)
    end

    @testset "frozen rejections" begin
        @test_throws ArgumentError FrozenSpaceCharge25D(1e-7, 0.0, 1e-3, 0.1)
        @test_throws ArgumentError FrozenSpaceCharge25D(NaN, 1e-3, 1e-3, 0.1)
        @test_throws ArgumentError GPULattice(Lattice(AbstractElement[fr]), proton)
        @test_throws ArgumentError freeze_space_charge(sc, X[:, 1:4], proton)
        @test_throws ArgumentError tpsa_map(line, proton; order = 1)   # collective: freeze first
    end
end
