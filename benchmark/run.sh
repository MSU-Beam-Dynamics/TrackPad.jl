#!/bin/bash
# Runs the tracking benchmark and prints the LaTeX table.
#
#     benchmark/run.sh                  # cpu, metal (on a Mac), jutrack, and the server "aphpc"
#     benchmark/run.sh cpu metal        # only these
#     benchmark/run.sh cuda             # only the server
#
# The server gets a copy of the last commit in ~/trackpad-benchmark/<commit>; nothing has to be pushed,
# and other copies of TrackPad there are not touched. It measures its CPU and one GPU, the one with the
# least memory in use. Settings: BENCH_HOST (aphpc), JULIA (julia), BENCH_THREADS (the performance cores).
cd "$(dirname "$0")/.." || exit 1
JULIA=${JULIA:-julia}
HOST=${BENCH_HOST:-aphpc}
RESULTS=$PWD/benchmark/results
mkdir -p "$RESULTS"
if [ "$(uname)" = Darwin ]; then
    CORES=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
    PARTS="cpu metal jutrack cuda"
else
    CORES=$(nproc)
    PARTS="cpu jutrack cuda"
fi
THREADS=${BENCH_THREADS:-$CORES}
[ $# -gt 0 ] && PARTS="$*"
FAILED=""

prepare() { "$JULIA" --project="$1" -e 'using Pkg; Pkg.instantiate()'; }

for part in $PARTS; do
    echo "== $part"
    case $part in
    cpu)
        prepare . &&
        TRACKPAD_BENCH_PARTICLES=100000 "$JULIA" --project=. -t 1 benchmark/tracking.jl cpu &&
        "$JULIA" --project=. -t "$THREADS" benchmark/tracking.jl cpu ;;
    metal)
        prepare test/metal && "$JULIA" --project=test/metal benchmark/tracking.jl metal ;;
    jutrack)
        prepare test/jutrack_reference &&
        TRACKPAD_BENCH_PARTICLES=100000 "$JULIA" --project=test/jutrack_reference -t "$THREADS" \
            benchmark/tracking.jl jutrack ;;
    cuda)
        DIR=trackpad-benchmark/$(git rev-parse --short HEAD)
        git archive --format=tar HEAD | ssh "$HOST" "mkdir -p $DIR && tar -x -C $DIR" &&
        ssh "$HOST" bash -s -- "$DIR" < benchmark/remote.sh &&
        scp -q "$HOST:$DIR/benchmark/results/*.tsv" "$RESULTS/" ;;
    *)
        echo "unknown part $part"; false ;;
    esac || FAILED="$FAILED $part"
done

echo
"$JULIA" benchmark/table.jl "$RESULTS" | tee "$RESULTS/tracking_table.tex"
[ -z "$FAILED" ] || { echo "failed:$FAILED"; exit 1; }
