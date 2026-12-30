using Test
using TrackPad
using StaticArrays
using Enzyme

# Derivatives of the optics of a ring with respect to the parameters of its lattice, taken
# with Enzyme through `twiss`, against fourth-order finite differences.

const EO_BEAM = Beam(3e9)

# `p[2]` is a dipole kick of the first quadrupole, which also has a sextupole component. The
# kick is off. Its derivative needs the change of the closed orbit, although the orbit search
# starts at the solution. Few types of elements keep the compile time short.
eo_ring(p) = Lattice(AbstractElement[
        Quadrupole(0.25, p[1]; num_int_steps=2, max_order=2,
                   polynom_b=SVector(0.0, p[1], 10.0, 0.0), kick_angle=SVector(p[2], 0.0)),
        Drift(1.0), Quadrupole(0.25, -1.2; num_int_steps=2), Drift(1.0)]; periodic=true)

function eo_linear!(out, tw)
    out[1] = tw.betax[2]; out[2] = tw.alphay[1]; out[3] = tw.mux[3]
    out[4] = tw.tunex;    out[5] = tw.tuney;     out[6] = tw.dx[1]
    out[7] = tw.chromx;   out[8] = tw.chromy
    return nothing
end

function eo_tpsa!(out, p)
    tw = twiss(eo_ring(p), EO_BEAM; second_order=true, detuning=true, detuning_turns=64)
    eo_linear!(out, tw)
    out[9] = tw.chrom2x; out[10] = tw.detuning[1, 1]; out[11] = tw.detuning[2, 1]
    return nothing
end

eo_fd!(out, p) = eo_linear!(out, twiss(eo_ring(p), EO_BEAM; method=:fd))

function eo_derivative(f!::F, p, i, n) where F
    out = zeros(n); dout = zeros(n); dp = zeros(length(p)); dp[i] = 1
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f!), Enzyme.Const,
                    Enzyme.Duplicated(out, dout), Enzyme.Duplicated(copy(p), dp))
    return dout
end

function eo_difference(f!::F, p, i, h, n) where F
    value(s) = (q = copy(p); q[i] += s * h; out = zeros(n); f!(out, q); out)
    return (8 .* (value(1) .- value(-1)) .- (value(2) .- value(-2))) ./ (12h)
end

@testset "Enzyme through the periodic twiss" begin
    p = [1.2, 0.0]
    for (i, h) in ((1, 1e-3), (2, 1e-6))
        ad = eo_derivative(eo_tpsa!, p, i, 11)
        fd = eo_difference(eo_tpsa!, p, i, h, 11)
        @test ad[1:8] ≈ fd[1:8] rtol=1e-6
        @test all(isapprox.(ad[1:8], fd[1:8]; rtol=1e-4))
        # these are differences of tunes over small steps, and noisier
        @test ad[9] ≈ fd[9] rtol=1e-2
        @test ad[10:11] ≈ fd[10:11] rtol=2e-3
        i == 2 && @test abs(ad[4]) > 80          # the change of the orbit in the sextupole
    end
end

@testset "Enzyme through twiss with method=:fd" begin
    p = [1.2, 0.0]
    for (i, h) in ((1, 1e-3), (2, 1e-6))
        ad = eo_derivative(eo_fd!, p, i, 8)
        @test ad[1:6] ≈ eo_difference(eo_fd!, p, i, h, 8)[1:6] rtol=1e-5
    end
end

@testset "What twiss cannot do inside a derivative is an error" begin
    @test !TrackPad._within_autodiff()
    refused!(out, p) = (out[1] = twiss(eo_ring(p), EO_BEAM; radiation_integrals=true, method=:fd).tunex; nothing)
    @test_throws ArgumentError eo_derivative(refused!, [1.2, 0.0], 1, 1)
end
