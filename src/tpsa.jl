# =============================================================================
# TPSA (Truncated Power Series Algebra) API
#
# The implementation lives in src/tpsa_polyseries.jl (PolySeries CTPS
# coordinates through the generic kernels).
# =============================================================================

"""
    tpsa_map(lat::Lattice, beam::Beam;
             order::Int = 1,
             closed_orbit::Union{Nothing, AbstractVector} = nothing)

Compute the Taylor transfer map of `lat` up to polynomial `order` about
`closed_orbit` (zero orbit when `nothing`). Like every optics function it
ignores the magnets' `rad` flags and maps the radiation-free machine.

```julia
M = tpsa_map(lat, beam; order = 2)
```

Returns `SVector{6, CTPS{Float64}}` where `M[i]` is the polynomial giving
final phase-space coordinate `i` as a function of the six initial offsets.

# Enzyme

Forward and reverse mode, with respect to the lattice, the beam and `closed_orbit`:

```julia
using Enzyme, PolySeries
line(k) = Lattice(AbstractElement[Quadrupole(0.25, k[1]), Drift(1.0)])
f(k) = element(tpsa_map(line(k), Beam(3e9); order=2)[1], [0, 1, 0, 0, 0, 1])
gradient(set_runtime_activity(Reverse), f, [1.2])[1]      # [∂T126/∂k1]
```
"""
function tpsa_map end
