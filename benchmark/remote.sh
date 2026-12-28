# The part of `benchmark/run.sh` that runs on the server, in the directory given as argument.
cd "$1" || exit 1
if ! command -v julia >/dev/null; then
    for f in ~/.bash_profile ~/.profile ~/.bashrc; do [ -r "$f" ] && . "$f"; done
    PATH=$HOME/.juliaup/bin:$HOME/.local/bin:$PATH
fi
command -v julia || { echo "no julia on the server"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
                           sort -t, -k2 -n | head -1 | cut -d, -f1)
    export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID
fi
echo "GPU $CUDA_VISIBLE_DEVICES, load $(cut -d' ' -f1-3 /proc/loadavg)"
julia --project=test/cuda -e 'using Pkg; Pkg.instantiate()' </dev/null &&
julia --project=test/cuda benchmark/tracking.jl cuda </dev/null &&
julia --project=test/cuda -t "$(($(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)))" benchmark/tracking.jl cpu </dev/null
