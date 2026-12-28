# LaTeX table of the results of `benchmark/tracking.jl` (needs `booktabs`):
#
#     julia benchmark/table.jl [directory of the results]
#
# One row for every device, code, precision and number of threads: the run with the most particles,
# and of several such runs the latest. The speed-up is over the slowest row.

using Printf

directory = isempty(ARGS) ? joinpath(@__DIR__, "results") : ARGS[1]
files = sort(filter(endswith(".tsv"), readdir(directory; join=true)); by=f -> split(f, '_')[end])
isempty(files) && error("no results in $directory")

rows = Dict{NTuple{4,String},Tuple{Int,Float64}}()
for file in files
    lines = split.(readlines(file), '\t')
    column = Dict(name => i for (i, name) in enumerate(lines[1]))
    for l in lines[2:end]
        key = Tuple(String(l[column[c]]) for c in ("device", "path", "precision", "threads"))
        n, t = parse(Int, l[column["particles"]]), parse(Float64, l[column["seconds_per_turn"]])
        (!haskey(rows, key) || n >= rows[key][1]) && (rows[key] = (n, 1e6 * t / n))
    end
end

tex(s) = replace(s, "&" => "\\&", "_" => "\\_", "#" => "\\#", "%" => "\\%")
time_text(t) = t >= 100 ? @sprintf("%.0f", t) : t >= 10 ? @sprintf("%.1f", t) :
               t >= 1 ? @sprintf("%.2f", t) : @sprintf("%.2g", t)
ordered = sort(collect(rows); by=r -> r[2][2], rev=true)
slowest = ordered[1][2][2]

println(raw"""
\begin{table}[htb]
\centering
\caption{Time to track $10^6$ particles for one turn through a ring with 288 elements. Compilation and data transfer to the device are excluded.}
\label{tab:tracking}
\begin{tabular}{llcrrr}
\toprule
\textbf{Device} & \textbf{Code} & \textbf{Precision} & \textbf{Threads} & \textbf{Time (s)} & \textbf{Speed-up} \\
\midrule""")
for ((device, path, precision, threads), (_, t)) in ordered
    code = startswith(path, "JuTrack") ? "JuTrack" :
           path == "packed lattice" ? "TrackPad.jl, packed" : "TrackPad.jl"
    println(join((tex(device), code, precision == "Float64" ? "double" : "single",
                  threads == "0" ? "--" : threads, time_text(t),
                  slowest / t >= 10 ? @sprintf("%.0f", slowest / t) : @sprintf("%.1f", slowest / t)),
                 " & "), " \\\\")
end
println(raw"""
\bottomrule
\end{tabular}
\end{table}""")
