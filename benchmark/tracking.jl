# Tracking throughput on one device.
#
#     julia --project=.                       -t 8 benchmark/tracking.jl cpu
#     julia --project=test/metal                   benchmark/tracking.jl metal
#     julia --project=test/cuda                    benchmark/tracking.jl cuda
#     julia --project=test/jutrack_reference  -t 8 benchmark/tracking.jl jutrack
#
# `benchmark/run.sh` runs all of them, `benchmark/table.jl` makes a LaTeX table.
#
# A bunch goes through a ring of 288 elements: 24 FODO cells with bends and sextupoles, four
# integration steps per magnet, exact Hamiltonian. The bunch stays on the device; compilation and
# the reset of the bunch are not timed. The `difference` that is printed is that of 1000
# particles after a turn from the element-by-element tracking on one CPU thread in Float64. Settings from the environment:
#
#     TRACKPAD_BENCH_PARTICLES   numbers of particles, "1000000" (GPU: "10000,100000,1000000")
#     TRACKPAD_BENCH_SAMPLES     samples, of which the median is taken, 5
#     TRACKPAD_BENCH_OUTPUT      directory of the results, benchmark/results

using TrackPad
using Statistics, Printf, Dates

const BACKEND = isempty(ARGS) ? "cpu" : ARGS[1]
BACKEND in ("cpu", "metal", "cuda", "jutrack") ||
    error("the argument is cpu, metal, cuda or jutrack, not $BACKEND")
BACKEND == "metal" && @eval using Metal
BACKEND == "cuda" && @eval using CUDA
BACKEND == "jutrack" && @eval import JuTrack

const ON_GPU = BACKEND in ("metal", "cuda")
const PARTICLES = parse.(Int, split(get(ENV, "TRACKPAD_BENCH_PARTICLES",
                                        ON_GPU ? "10000,100000,1000000" : "1000000"), ','))
const SAMPLES = parse(Int, get(ENV, "TRACKPAD_BENCH_SAMPLES", "5"))
const OUTPUT = get(ENV, "TRACKPAD_BENCH_OUTPUT", joinpath(@__DIR__, "results"))
const ENERGY = 3.0e9
const CELLS, STEPS, ANGLE = 24, 4, 2π / 48

function ring()
    q(k) = Quadrupole(0.25, k; num_int_steps=STEPS)
    s(k) = Sextupole(0.1, k; num_int_steps=STEPS)
    b = SBend(1.5, ANGLE; num_int_steps=STEPS)
    cell = AbstractElement[q(0.95), s(5.97), Drift(0.4), b, Drift(0.5), q(-0.95),
                           q(-0.95), s(-10.63), Drift(0.4), b, Drift(0.5), q(0.95)]
    return Lattice(repeat(cell, CELLS); periodic=true)
end

function bunch(::Type{T}, n::Int) where T
    u(i, k) = 2 * mod(i * (0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
                           0.8191725133961645, 0.6710436067037893, 0.5497004779019703)[k], 1) - 1
    scale = (1e-3, 1e-4, 1e-3, 1e-4, 1e-3, 1e-3)
    return T[scale[k] * u(i, k) for i in 1:n, k in 1:6]
end

cpu_name() = Sys.isapple() ? readchomp(`sysctl -n machdep.cpu.brand_string`) : begin
    line = findfirst(startswith("model name"), readlines("/proc/cpuinfo"))
    line === nothing ? "$(Sys.ARCH) CPU" : strip(split(readlines("/proc/cpuinfo")[line], ':')[2])
end

# Seconds per turn: the median over samples of at least a quarter of a second.
function seconds_per_turn(run!, reset!)
    reset!(); run!(1)
    reset!(); once = @elapsed run!(1)
    turns = clamp(ceil(Int, 0.25 / once), 1, 200)
    times = map(1:SAMPLES) do _
        reset!()
        (@elapsed run!(turns)) / turns
    end
    return median(times), minimum(times), turns
end

const RESULTS = NamedTuple[]
function record(device, path, T, threads, n, elements, (t, fastest, turns), difference)
    push!(RESULTS, (; device, path, precision=string(T), threads, particles=n, elements,
                    seconds_per_turn=t, fastest, turns, difference))
    @printf("%-28s %-22s %-7s %3d threads %9d particles  %10.4g s/turn  %8.4g G particle-elements/s  difference %.1e\n",
            device, path, T, threads, n, t, n * elements / t / 1e9, difference)
    flush(stdout)
end

# Largest difference from the reference, relative to the largest value of each coordinate.
function largest_difference(coords, reference)
    all(isfinite, coords) || error("particles were lost")
    return maximum(maximum(abs, coords[:, k] - reference[:, k]) / maximum(abs, reference[:, k]) for k in 1:6)
end

const lat = ring()
const beam = Beam(ENERGY)
const check = bunch(Float64, 1000)
const reference = track!(copy(check), lat, beam)
const threads = Threads.nthreads()

if BACKEND == "cpu"
    device = cpu_name()
    for n in PARTICLES
        start = bunch(Float64, n)
        coords = copy(start)
        difference = largest_difference(track!(copy(check), lat, beam; threaded=true), reference)
        record(device, "element by element", Float64, threads, n, length(lat),
               seconds_per_turn(k -> track!(coords, lat, beam; nturns=k, threaded=true),
                                () -> copyto!(coords, start)), difference)
    end
    for T in (Float64, Float32), n in PARTICLES
        gl = GPULattice(lat, beam; dtype=T)
        start = bunch(T, n)
        coords = copy(start)
        difference = largest_difference(track!(T.(check), gl), reference)
        record(device, "packed lattice", T, threads, n, length(lat),
               seconds_per_turn(k -> track!(coords, gl; nturns=k), () -> copyto!(coords, start)),
               difference)
    end
elseif ON_GPU
    if BACKEND == "metal"
        Metal.functional() || error("no Metal device")
        device, backend, DeviceArray = String(Metal.device().name), MetalBackend(), MtlArray
        precisions = (Float32,)
        finish = Metal.synchronize
    else
        CUDA.functional() || error("no CUDA device")
        device, backend, DeviceArray = CUDA.name(CUDA.device()), CUDABackend(), CuArray
        precisions = (Float64, Float32)
        finish = CUDA.synchronize
    end
    for T in precisions, n in PARTICLES
        gl = gpu_adapt(lat, beam, backend; dtype=T)
        difference = largest_difference(Array(track!(DeviceArray(T.(check)), gl)), reference)
        start = DeviceArray(bunch(T, n))
        coords = copy(start)
        record(device, "packed lattice", T, 0, n, length(lat),
               seconds_per_turn(k -> (track!(coords, gl; nturns=k); finish()),
                                () -> (copyto!(coords, start); finish())), difference)
    end
else
    # JuTrack's own multithreaded tracking. Its energy is kinetic, and its z has the other sign.
    JuTrack.use_exact_Hamiltonian = 1
    q(k) = JuTrack.KQUAD(len=0.25, k1=k, NumIntSteps=STEPS)
    s(k) = JuTrack.KSEXT(len=0.1, k2=k, NumIntSteps=STEPS)
    d(l) = JuTrack.DRIFT(len=l)
    b = JuTrack.SBEND(len=1.5, angle=ANGLE, NumIntSteps=STEPS)
    cell = [q(0.95), s(5.97), d(0.4), b, d(0.5), q(-0.95), q(-0.95), s(-10.63), d(0.4), b, d(0.5), q(0.95)]
    line = JuTrack.AbstractElement{Float64}[repeat(cell, CELLS)...]
    flip(r) = r .* [1 1 1 1 -1 1]
    make(r) = JuTrack.Beam(flip(r), energy=ENERGY - JuTrack.m_e, mass=JuTrack.m_e)
    checked = make(check)
    JuTrack.plinepass!(line, checked)
    # without the path length: JuTrack leaves the velocity slip out of it
    kept = [1, 2, 3, 4, 6, 6]
    against_trackpad = largest_difference(flip(checked.r)[:, kept], reference[:, kept])
    for n in PARTICLES
        start = make(bunch(Float64, n))
        bunch_jt = make(bunch(Float64, n))
        record(cpu_name(), "JuTrack plinepass!", Float64, threads, n, length(line),
               seconds_per_turn(k -> foreach(_ -> JuTrack.plinepass!(line, bunch_jt), 1:k),
                                () -> copyto!(bunch_jt.r, start.r)), against_trackpad)
    end
end

mkpath(OUTPUT)
stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
file = joinpath(OUTPUT, "tracking_$(BACKEND)_$(threads)t_$(gethostname())_$stamp.tsv")
open(file, "w") do io
    println(io, join(keys(RESULTS[1]), '\t'))
    foreach(r -> println(io, join(values(r), '\t')), RESULTS)
end
println("written to ", file)
