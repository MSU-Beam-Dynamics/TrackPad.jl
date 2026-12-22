using Test
using TrackPad
using StaticArrays
using LinearAlgebra
using Random
using Statistics
using PolySeries

# 2.5-D symplectic space charge (SpaceCharge25D). The references are independent
# of the quadrature in src/elements/sc_25D_sympl.jl: the textbook q-integral for
# the potential of a bi-Gaussian, the Bassetti-Erskine field (rotated for a tilted
# beam), Laslett's linear gradient and tune shift, the standard longitudinal
# space-charge field, and Xsuite.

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
            @test isapprox(phibar + 2log(r), log(2) + 2log((sx + sy) / 2) - γE; atol = 1e-7)
        end
    end

    @testset "accuracy envelope of the quadrature" begin
        # Documented: 1e-8 relative within 10σ up to aspect ratio 100.
        for (sx, sy) in ((3e-3, 0.3e-3), (0.3e-3, 3e-3), (3e-3, 0.1e-3), (3e-3, 0.03e-3)), a in (1.0, 5.0, 10.0)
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
    m = FrozenSpaceCharge25D(3e-7, 2e-3, 1e-3, 0.3; sigxy = 0.8e-6, xc = 1e-4, yc = -2e-4, zc = 0.01, g = 7.5)
    J = [zeros(3, 3) I; -I zeros(3, 3)]
    perm = [1, 3, 5, 2, 4, 6]                     # (x, y, z, px, py, δ) ordering
    for r0 in (SVector(1e-3, 0.0, 5e-4, 0.0, 0.2, 0.0), SVector(-4e-3, 1e-4, 2e-3, 0.0, -0.5, 1e-3))
        M = zeros(6, 6)
        for j in 1:6
            h = j in (1, 3) ? 1e-8 : (j == 5 ? 1e-6 : 1e-8)
            e = SVector{6}(ntuple(k -> k == j ? h : 0.0, 6))
            M[:, j] = (pass!(m, r0 + e) - pass!(m, r0 - e)) / 2h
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
transverse_covariance(X, rows) = cov(X[rows, [1, 3]]; corrected = false)
mean_size(S) = sum(sqrt, eigvals(Symmetric(S))) / 2

# Bassetti-Erskine in the principal axes of the 2x2 covariance S, rotated back.
function tilted_field(x, y, S)
    values, axes = eigen(Symmetric(S))
    u = axes' * [x, y]
    return axes * collect(gaussian_beam_field(u[1], u[2], sqrt(values[1]), sqrt(values[2])))
end
function tilted_potential(x, y, S)
    values, axes = eigen(Symmetric(S))
    u = axes' * [x, y]
    return gaussian_beam_potential(u[1], u[2], sqrt(values[1]), sqrt(values[2]))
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
        # Laslett: Δp = 2 r0 λ ds Σ^(-1/2) r̂ / (β²γ³ (σ1 + σ2)) for r̂ ≪ σ; for an upright
        # beam Δpx = 2 r0 λ ds x̂ / (β²γ³ σx (σx + σy)). A random bunch is never quite upright.
        p = size(X, 1) + 1
        λ = n_line(Y[p, 5])
        S = transverse_covariance(Y, 1:size(Y, 1))
        Δ = inv(sqrt(Symmetric(S))) * [Y[p, 1] - c2[1], Y[p, 3] - c2[3]] * 2r0 * λ * ds / (β^2 * γ^3 * 2mean_size(S))
        @test isapprox(Z[p, 2] - Y[p, 2], Δ[1]; rtol = 1e-5)
        @test isapprox(Z[p, 4] - Y[p, 4], Δ[2]; rtol = 1e-5)
        @test isapprox(Δ[1], 2r0 * λ * ds * (Y[p, 1] - c2[1]) / (β^2 * γ^3 * sx2 * (sx2 + sy2)); rtol = 0.02)
        # Longitudinal space charge on axis: ΔE = q E_s ds with
        # E_s = -(g / 4πε0 γ²) ∂(q λ)/∂s, g = 2 ln(b/σ̄) - ln 2 + γ_E, s = β z.
        q = size(X, 1) + 2
        g = 2log(b / mean_size(S)) - log(2) + γE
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
        X[1:50, :] .= 1e-3                    # lost particles must not source
        X[51:60, 5] .= 0.6                    # outside the cut: kicked, not sources
        sc = SpaceCharge25D(ds, N; pipe_radius = b, zcut = zcut)
        Z = track!(copy(X), Lattice(AbstractElement[sc]), proton; lost = copy(lost))
        inside = findall(i -> !lost[i] && abs(X[i, 5]) <= zcut, 1:size(X, 1))
        c, sx, sy, sz = moments(X, inside)
        K = N * length(inside) / size(X, 1) * r0 * ds / (β * γ)^3
        S = transverse_covariance(X, inside)
        g = γE - log(2) + 2log(b / mean_size(S))
        maxerr = 0.0
        for i in 51:size(X, 1)
            xh, yh, zh = X[i, 1] - c[1], X[i, 3] - c[3], X[i, 5] - c[5]
            ρ = exp(-zh^2 / 2sz^2) / (sqrt(2π) * sz)
            Ex, Ey = tilted_field(xh, yh, S)
            ϕ = tilted_potential(xh, yh, S) + g
            exp6 = SVector(X[i, 2] + K * ρ * Ex, X[i, 4] + K * ρ * Ey, X[i, 6] + K * ρ * zh * ϕ / sz^2)
            got = SVector(Z[i, 2], Z[i, 4], Z[i, 6])
            maxerr = max(maxerr, maximum(abs.(got - exp6) ./ (abs.(exp6 - SVector(X[i, 2], X[i, 4], X[i, 6])) .+ 1e-300)))
        end
        @test maxerr < 1e-8
        @test all(isnan, Z[1:50, :])
        @test all(isfinite, Z[51:end, :])
    end

    @testset "defocusing for either charge sign" begin
        for q in (1.0, -1.0)
            beam = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON, charge = q)
            X = bunch(2_000)
            Z = track(Lattice(AbstractElement[SpaceCharge25D(ds, N; pipe_radius = b)]), X, beam)
            c = vec(mean(X; dims = 1))
            # outward: Δp · r̂ > 0 for every particle, whatever the tilt of the bunch
            @test all((Z[:, 2] - X[:, 2]) .* (X[:, 1] .- c[1]) .+ (Z[:, 4] - X[:, 4]) .* (X[:, 3] .- c[3]) .> 0)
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
        S = [2 0; 0 1] * transverse_covariance(X, 1:size(X, 1)) * [2 0; 0 1]     # correlation kept
        @test isapprox(A[i, 2] - X[i, 2], K * ρ * tilted_field(X[i, 1] - c[1], X[i, 3] - c[3], S)[1]; rtol = 1e-9)
        # An exactly round, upright bunch is not special: each particle with its
        # images under rotation by 90 degrees.
        R = vcat((begin Q = copy(X); Q[:, 1] = c * X[:, 1] - s * X[:, 3]; Q[:, 3] = s * X[:, 1] + c * X[:, 3]; Q end
                  for (c, s) in ((1, 0), (0, 1), (-1, 0), (0, -1)))...)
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
        # rows of a sweep or a batched derivative are not a bunch
        @test_throws ArgumentError ParamSweepLattice(GPULattice(line, proton; dtype = Float64), [(1, 1, [1.0, 2.0])])
        # One particle in the cut has no rms size.
        @test_throws ArgumentError track(Lattice(AbstractElement[sc]), X[1:1, :], proton)
        # ... nor does a bunch on a line, along an axis or tilted.
        for f in (Q -> (Q[:, 3] .= 0.0), Q -> (Q[:, 3] .= Q[:, 1]))
            Q = copy(X); f(Q)
            @test_throws ArgumentError track(Lattice(AbstractElement[sc]), Q, proton)
        end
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
        @test fr.g ≈ γE - log(2) + 2log(b / mean_size(transverse_covariance(X, 1:size(X, 1))))
        @test fr.sigxy ≈ transverse_covariance(X, 1:size(X, 1))[1, 2]
        # Dead rows (flagged or NaN) are not sources.
        Y = vcat(X, fill(NaN, 3, 6), fill(1e-3, 2, 6))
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

    @testset "field against Bassetti-Erskine: any aspect ratio, any tilt" begin
        # Documented: 1e-8 within 10σ, 1e-4 within 40σ, up to aspect ratio 100. The
        # Taylor map uses the same expression, so this is its accuracy too.
        for ratio in (1.0, 1 + 1e-7, 1.001, 3.0, 10.0, 30.0, 100.0), tilt in (0.0, 0.3, -1.2)
            s1, s2 = 2e-3, 2e-3 / ratio
            c, s = cos(tilt), sin(tilt)
            sxx, syy, sxy = (c * s1)^2 + (s * s2)^2, (s * s1)^2 + (c * s2)^2, c * s * (s1^2 - s2^2)
            e = FrozenSpaceCharge25D(1.0, sqrt(sxx), sqrt(syy), 0.1; sigxy = sxy)
            worst = far = 0.0
            for a in (0.01, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0), th in (0.02, 0.3, 0.8, 1.3, 1.55)
                u, v = a * s1 * cos(th), a * s2 * sin(th)
                Eu, Ev = gaussian_beam_field(u, v, s1, s2)
                Ex, Ey, phi = TrackPad._sc_field_potential(c * u - s * v, s * u + c * v, e.table)
                err = hypot(Ex - (c * Eu - s * Ev), Ey - (s * Eu + c * Ev)) / hypot(Eu, Ev)
                a > 10 ? (far = max(far, err)) : (worst = max(worst, err))
                a > 10 || @test phi ≈ gaussian_beam_potential(u, v, s1, s2) rtol = 1e-8
            end
            @test worst < 1e-8
            @test far < 1e-4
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
        @test_throws ArgumentError FrozenSpaceCharge25D(1e-7, 1e-3, 1e-3, 0.1; sigxy = 1e-6)
        @test_throws ArgumentError FrozenSpaceCharge25D(NaN, 1e-3, 1e-3, 0.1)
        @test_throws ArgumentError freeze_space_charge(sc, X[:, 1:4], proton)
        @test_throws ArgumentError tpsa_map(line, proton; order = 1)   # collective: freeze first
    end
end

# ── What the bunch does to the kick, and every way to track it ───────────────

@testset "tilted bunch, stray particles, element precision" begin
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    N, ds, b = 2e11, 2.0, 0.04
    momenta = [2, 4, 6]
    function kick(coords)
        at_rest = copy(coords)
        at_rest[:, momenta] .= 0
        return track(Lattice(AbstractElement[SpaceCharge25D(ds, N; pipe_radius = b)]), at_rest, proton)[:, momenta]
    end
    X = bunch(5_000; sx = 2e-3, sy = 0.5e-3)

    # Rotating the bunch rotates the transverse kick and leaves Δδ alone. (With σx
    # and σy only, the error at 45 degrees is 45 % of the kick.)
    θ = π / 4
    R = [cos(θ) -sin(θ); sin(θ) cos(θ)]
    Y = copy(X); Y[:, [1, 3]] = X[:, [1, 3]] * R'
    KX, KY = kick(X), kick(Y)
    @test norm(KY[:, 1:2] - KX[:, 1:2] * R') <= 1e-10 * norm(KX[:, 1:2])
    @test norm(KY[:, 3] - KX[:, 3]) <= 1e-10 * norm(KX[:, 3])

    # A particle that has left the pipe is not a source, but still gets the kick.
    sc = SpaceCharge25D(ds, N; pipe_radius = b)
    fr = freeze_space_charge(sc, X, proton)
    stray = vcat(X, [0.5 0 0 0 0 0])
    fs = freeze_space_charge(sc, stray, proton)
    @test all(getfield(fs, f) ≈ getfield(fr, f) for f in (:sigx, :sigy, :sigxy, :sigz, :xc, :yc, :zc, :g))
    @test fs.K ≈ fr.K * size(X, 1) / size(stray, 1)
    @test track(Lattice(AbstractElement[sc]), stray, proton)[end, 2] != 0
    # One inside the pipe is part of the bunch.
    halo = vcat(X, [0.03 0 0 0 0 0])
    @test freeze_space_charge(sc, halo, proton).sigx > 1.01 * fr.sigx

    # The defaults do not promote a Float32 element.
    @test SpaceCharge25D(1.0f0, 1.0f11; pipe_radius = 4.0f-2) isa SpaceCharge25D{Float32}
    @test SpaceCharge25D(1, 10^11; pipe_radius = 1) isa SpaceCharge25D{Float64}
    @test get_length(SpaceCharge25D(1.0f0, 1.0f11; pipe_radius = 4.0f-2)) === 0.0f0
    @test FrozenSpaceCharge25D(1.0f-7, 1.0f-3, 1.0f-3, 0.1f0) isa FrozenSpaceCharge25D{Float32}
end

@testset "Xsuite SpaceChargeBiGaussian" begin
    # test/crosscode/run_space_charge.py, Xsuite 0.122: 400 MeV protons, N = 2e11,
    # ds = 2 m, σ = (1.5 mm, 0.6 mm), σz = 0.2 m (in z = s/β0), centre (0.1, -0.2) mm.
    # The 9e-9 between the codes is their classical proton radius.
    p = Beam(kinetic = 400e6, mass = 938.27208816e6)
    K = 2e11 * classical_radius(p) * 2.0 / (p.beta * p.gamma)^3
    fr = FrozenSpaceCharge25D(K, 1.5e-3, 0.6e-3, 0.2; xc = 1e-4, yc = -2e-4)
    for (x, y, z, px, py) in ((1e-3, 4e-4, 0.0, 0.0005282916784774056, 0.0008008337058301754),
                              (-2.3e-3, 7e-4, 0.1, -0.0006624856295235818, 0.000449972982084502),
                              (5e-3, -2e-3, -0.2, 0.00026067670779918704, -0.00011371200377516022),
                              (1.1e-4, -1.9e-4, 0.05, 7.162593958430797e-6, 1.790607277018776e-5))
        r = pass!(fr, SVector(x, 0.0, y, 0.0, z, 0.0))
        @test r[2] ≈ px rtol = 2e-8
        @test r[4] ≈ py rtol = 2e-8
    end
end

# 12 FODO cells, 43.2 m, `nk` space-charge kicks per half cell.
function fodo_ring(N, nk; ncell = 12)
    half = AbstractElement[]
    ring = AbstractElement[]
    for _ in 1:ncell, k1 in (1.1, -1.1)
        push!(ring, Quadrupole(0.3, k1))
        for _ in 1:nk
            push!(ring, Drift(0.75 / nk))
            N > 0 && push!(ring, SpaceCharge25D(1.8 / nk, N; pipe_radius = 0.05))
            push!(ring, Drift(0.75 / nk))
        end
    end
    return Lattice(ring; periodic = true)
end

function matched_bunch(rng, n, tw, ε, σz)
    S = zeros(6, 6)
    for (i, βt, αt) in ((1, tw.betax[1], tw.alphax[1]), (3, tw.betay[1], tw.alphay[1]))
        S[i, i] = ε * βt; S[i, i+1] = S[i+1, i] = -ε * αt; S[i+1, i+1] = ε * (1 + αt^2) / βt
    end
    S[5, 5] = σz^2; S[6, 6] = 1e-12
    return gaussian_distribution(rng, n, S)
end

@testset "space charge in a ring" begin
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    β, γ, r0 = proton.beta, proton.gamma, classical_radius(proton)
    N, ε, σz = 5e10, 2e-6, 5.0
    tw = twiss(fodo_ring(0.0, 2), proton)
    X = matched_bunch(MersenneTwister(3), 4_000, tw, ε, σz)
    shift(nk) = (t = twiss(freeze_space_charge(fodo_ring(N, nk), X, proton), proton);
                 (t.tunex - tw.tunex, t.tuney - tw.tuney))

    # Laslett's incoherent tune shift of a round beam at the bunch centre,
    # ΔQ = -r0 λ C / (4π β² γ³ ε), λ = N / (√(2π) σz β0) per metre.
    λ = N / (sqrt(2π) * σz) / β
    laslett = -r0 * λ * 43.2 / (4π * β^2 * γ^3 * ε)
    q4 = shift(4)
    @test q4[1] ≈ laslett rtol = 0.02
    @test q4[2] ≈ laslett rtol = 0.02
    # More kicks, same answer: the kicks are a converging integration.
    q8 = shift(8)
    @test abs(q8[1] - q4[1]) < 2e-3 * abs(laslett)
    @test abs(q8[1] - q4[1]) < abs(q4[1] - shift(2)[1])

    # Many turns: every row survives, the 4-D emittance of a matched beam holds,
    # and the bunch does not walk away (the kick on the centroid of a finite
    # sample is not exactly zero).
    ring = fodo_ring(N, 2)
    Y = track(ring, X, proton; nturns = 100, threaded = true)
    @test all(isfinite, Y)
    ε4(Z) = det(beam_covariance(Z)[1:4, 1:4])^(1 / 4)
    @test ε4(Y) ≈ ε4(X) rtol = 0.01
    @test abs(mean(Y[:, 1])) < 0.1 * std(Y[:, 1])
    @test abs(mean(Y[:, 3])) < 0.1 * std(Y[:, 3])
end

@testset "serial, threaded and packed tracking agree" begin
    proton = Beam(kinetic = 400e6, mass = TrackPad.M_PROTON)
    N = 2e11
    sc(; kw...) = SpaceCharge25D(2.0, N; pipe_radius = 0.04, kw...)
    X = bunch(20_000)                         # more than one block of the moment sums
    aperture = Drift(0.1; r_apertures = [-4e-3, 4e-3, -1.5e-3, 1.5e-3, 0.0, 0.0])
    ring = Lattice(AbstractElement[sc(), Drift(1.0), sc(zcut = 0.3), Quadrupole(0.3, 1.2), aperture, Drift(0.5),
                                   sc(smoothing = 0.3, sigma_ref = (2e-3, 1e-3)), sc()]; periodic = true)

    # Bit for bit, with losses changing the bunch from kick to kick, and seen by monitors.
    la, lb = falses(size(X, 1)), falses(size(X, 1))
    oa, ob = zeros(3, 3, 3), zeros(3, 3, 3)
    A = track!(copy(X), ring, proton; nturns = 3, lost = la, observe = [1, 5, 8], observed = oa)
    B = track!(copy(X), ring, proton; nturns = 3, lost = lb, observe = [1, 5, 8], observed = ob, threaded = true)
    @test 0 < count(la) < size(X, 1)
    @test la == lb
    @test isequal(A, B)
    @test oa ≈ ob rtol = 1e-12

    # Time-varying space charge, both ways.
    ramp = Lattice(AbstractElement[Drift(1.0), timed(sc(); num_particle = ctx -> 1e11 * (1 + ctx.turn))]; periodic = true)
    @test track(ramp, X, proton; nturns = 2, threaded = true) == track(ramp, X, proton; nturns = 2)
    @test track(ramp, X, proton; turn = 1) == track(Lattice(AbstractElement[Drift(1.0), sc()]), X, proton)
    # Wakes are still serial only.
    wake = Lattice(AbstractElement[sc(), LongitudinalRLCWake(freq = 1.0e9, Rshunt = 1.0, Q0 = 1.0)])
    @test_throws ArgumentError track(wake, X, proton; threaded = true)

    # The packed (GPU) path on the CPU backend. No apertures there.
    open_ring = Lattice(AbstractElement[e for e in ring.elements if e !== aperture]; periodic = true)
    gl = GPULattice(open_ring, proton; dtype = Float64)
    expected = track(open_ring, X, proton; nturns = 3)
    @test track!(copy(X), gl; nturns = 3) ≈ expected rtol = 1e-13
    @test track!(copy(X), gl; nturns = 3) ≈ expected rtol = 1e-13    # nothing left over from the first call
    dead = copy(X); dead[7, :] .= NaN
    @test isequal(isnan.(track!(copy(dead), gl)), isnan.(dead))
    single = track!(Float32.(X), GPULattice(open_ring, proton); nturns = 3)
    @test all(maximum(abs.(single - expected); dims = 1) .<= 2e-5 .* maximum(abs.(expected); dims = 1))

    # A frozen kick is an ordinary packed element, and can be swept.
    flat = freeze_space_charge(Lattice(open_ring.elements), X, proton)
    fl = GPULattice(flat, proton; dtype = Float64)
    @test track!(copy(X), fl) ≈ track(flat, X, proton) rtol = 1e-13
    fr = flat.elements[1]
    r0 = SVector(1e-3, 0.0, 5e-4, 0.0, 0.1, 0.0)
    strengths = fr.K .* [0.0, 0.5, 1.0, 2.0]
    out = zeros(4, 6)
    param_sweep_linepass!(out, repeat(collect(r0)', 4), ParamSweepLattice(fl, [(1, 2, strengths)]))
    for (i, K) in enumerate(strengths)
        e = FrozenSpaceCharge25D(K, fr.sigx, fr.sigy, fr.sigz; sigxy = fr.sigxy, xc = fr.xc, yc = fr.yc, zc = fr.zc, g = fr.g)
        @test out[i, :] ≈ collect(linepass(Lattice(AbstractElement[e; flat.elements[2:end]]), r0, proton)) rtol = 1e-12
    end
    @test_throws ArgumentError ParamSweepLattice(fl, [(1, 8, [1.0])])
end
