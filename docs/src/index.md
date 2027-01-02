```@meta
CurrentModule = TrackPad
```

# TrackPad.jl

**TrackPad.jl** is a Julia library for symplectic particle tracking and linear
optics of accelerator lattices. It supports symplectic tracking, CPU and GPU batches for particle tracking, automatic differentiation and truncated-power-series tracking.

Start with [Getting Started](@ref user_guide). To understand the results and compare with
another code, read the [Physics and Data Conventions](@ref conventions).
AI agents and integration tools should also read the [Agent Guide](@ref agent_guide).

## Features

- Symplectic 6-D tracking in canonical coordinates ``(x,p_x,y,p_y,z,\delta_E)``
  with the exact drift Hamiltonian; 
- Supports multipoles magnets, RF and crab cavities, solenoids, wigglers, correctors,
  beam–beam effect and longitudinal wakes
- Linear optics of coupled and uncoupled lattices, in 4-D and 6-D (in progress)
- Multi-particle tracking on CPU threads or on NVIDIA/Apple GPUs from one
  packed lattice; lazily generated parameter sweeps
- Support time-dependent parameters of the element for ramping study
- Support the Particle Accelerator Lattice Standard (PALS) and a documented MAD-X subset for lattice interchange

## Installation

| you need | version | for |
|---|---|---|
| Julia | 1.12 or newer | everything; tested on 1.12 and 1.13 |
| Enzyme | 0.13.245 or newer (0.13 series) | derivatives only; not installed by default |
| CUDA | 5 or 6; 6 together with Enzyme | NVIDIA GPUs only; not installed by default |
| Metal | 1; not together with Enzyme | Apple GPUs only; not installed by default |

TrackPad and [PolySeries.jl](https://github.com/MSU-Beam-Dynamics/PolySeries.jl), which it needs
for its optics, are not in the General registry yet. Install both from GitHub in one step:

```julia
using Pkg
Pkg.add([PackageSpec(url = "https://github.com/MSU-Beam-Dynamics/PolySeries.jl"),
         PackageSpec(url = "https://github.com/MSU-Beam-Dynamics/TrackPad.jl")])
Pkg.add("StaticArrays")        # the examples write coordinates as an `SVector`
```

For derivatives, also run `Pkg.add("Enzyme")`. Julia picks a version that works with TrackPad and
upgrades an older one, unless you have pinned it.

Optional capabilities are activated by loading their companion package
alongside TrackPad — nothing else to configure:

| capability | load | notes |
|---|---|---|
| derivatives | `using Enzyme` | 0.13.245 or newer |
| NVIDIA GPU | `using CUDA` | `Float32`/`Float64` |
| Apple GPU | `using Metal` | `Float32` only |
| lattice plots | `using CairoMakie` (or another Makie backend) | `plot_lattice!` |

## Quick Start

```julia
using TrackPad
using StaticArrays

# 1 GeV electron beam
beam = Beam(1.0e9)

# Simple FODO lattice
d  = Drift(1.0)
qf = Quadrupole(0.3,  0.7)
qd = Quadrupole(0.3, -0.7)
lat = Lattice(AbstractElement[d, qf, d, qd]; periodic=true)

# Track a single particle from the origin
r0 = SVector(1e-3, 0.0, 0.0, 0.0, 0.0, 0.0)
r1 = linepass(lat, r0, beam)

# Linear optics
tunes = gettune(lat, beam)
println("Qx = ", tunes[1], "  Qy = ", tunes[2])
```

## Contents

```@contents
Pages = [
    "guide.md",
    "conventions.md",
    "elements.md",
    "io.md",
    "gpu.md",
    "performance.md",
    "examples.md",
    "agent-guide.md",
    "api.md",
]
Depth = 2
```
