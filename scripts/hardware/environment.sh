# Source from the configured repository root with its Python environment active.
export P="$(python -c 'import yaml; print(yaml.safe_load(open("config.yaml"))["paths"]["root"])')"
export T="${T:-$P/scratch/hardware-tools}"
export HF_HOME="$P/cache/hf" HF_HUB_DISABLE_XET=1 XDG_CACHE_HOME="$P/cache"
export HOME="$P/scratch" XDG_CONFIG_HOME="$T/config" TMPDIR="$T/tmp" MPLCONFIGDIR="$T/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$T/lib:$PWD/scripts" VT_ROOT="$T/vt/opt/intel/oneapi/vtune/2026.7"
export LD_LIBRARY_PATH="$T/metrics-discovery/dump/linux64/release/metrics_discovery:$T/metrics-library/dump/linux64/release/metrics_library"
