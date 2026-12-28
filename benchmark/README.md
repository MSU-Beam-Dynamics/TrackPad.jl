# Tracking benchmark

One turn through a ring of 288 elements (24 FODO cells with bends and sextupoles), on the CPU,
on an Apple GPU, on an NVIDIA GPU, and with JuTrack for comparison.

    benchmark/run.sh

run on a Mac measures its CPU with one thread and with all performance cores, its GPU, JuTrack, and
over `ssh aphpc` the CPU and one GPU of that server. It ends with a LaTeX table, also written to
`benchmark/results/tracking_table.tex`. `benchmark/run.sh metal` runs one part only; the parts are
`cpu`, `metal`, `jutrack` and `cuda`. A part that fails does not stop the others.

The server gets a copy of the last commit in `~/trackpad-benchmark/<commit>`. Uncommitted changes
are not measured there. `BENCH_HOST` names another server; the settings of the measurement are at
the top of `tracking.jl`.

Every run prints the largest difference of 1000 particles from double-precision tracking on one CPU
thread: about 1e-5 is normal in single precision and 1e-12 in double precision.
