#!/usr/bin/env bash
# Measure a deploy: fresh uv venv + BUILD_CMD (timed, disk peak sampled), then
# serve the app and time startup/RSS/latency via scripts/measure_serving.py.
# Usage: bash scripts/measure_deploy.sh <label> <out.json>
# Env:   BUILD_CMD  build command run inside the new venv (default: the current
#                   README/render.yaml build command).
set -euo pipefail

LABEL="${1:?usage: measure_deploy.sh <label> <out.json>}"
OUT="$(realpath -m "${2:?usage: measure_deploy.sh <label> <out.json>}")"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_BUILD='pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && python -c "from webapp import ensure_checkpoint; print(ensure_checkpoint())"'
BUILD_CMD="${BUILD_CMD:-$DEFAULT_BUILD}"

WORK="$(mktemp -d)"
sampler=""
cleanup() {
  if [ -n "$sampler" ]; then kill "$sampler" 2>/dev/null || true; fi
  rm -rf "$WORK" "$WORK.peak"
}
trap cleanup EXIT

VENV="$WORK/venv"
uv venv --seed --python 3.12 "$VENV" >/dev/null
mkdir -p "$WORK/pip-cache" "$WORK/hf" "$WORK/tmp" "$WORK/ckpt"

# Everything the build writes lives under $WORK, so du of $WORK is the build disk.
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
export PIP_CACHE_DIR="$WORK/pip-cache" HF_HOME="$WORK/hf" TMPDIR="$WORK/tmp"
export MINIGPT_CHECKPOINT="$WORK/ckpt/shakespeare.pt" # missing -> ensure_checkpoint downloads
unset PYTHONHOME PYTHONPATH

# Background sampler: peak `du -sb` of $WORK every 0.5 s.
echo 0 >"$WORK.peak"
(
  while true; do
    cur=$(du -sb "$WORK" 2>/dev/null | cut -f1 || true)
    peak=$(cat "$WORK.peak")
    if [ -n "$cur" ] && [ "$cur" -gt "$peak" ]; then echo "$cur" >"$WORK.peak"; fi
    sleep 0.5
  done
) &
sampler=$!

cd "$REPO"
start=$(date +%s.%N)
bash -c "$BUILD_CMD"
end=$(date +%s.%N)
kill "$sampler" 2>/dev/null || true
sampler=""
install_seconds=$(awk -v s="$start" -v e="$end" 'BEGIN { printf "%.1f", e - s }')
peak_build=$(cat "$WORK.peak")

size() { du -sb "$1" 2>/dev/null | cut -f1 || echo 0; }
site_packages=$(size "$(echo "$VENV"/lib/python3.*/site-packages)")
pip_cache=$(size "$WORK/pip-cache")
hf_cache=$(size "$WORK/hf")
checkpoint_bytes=$(size "$WORK/ckpt") # persistent storage, reported separately

python scripts/measure_serving.py --out "$WORK/serving.json"

python - "$OUT" "$WORK/serving.json" "$LABEL" "$install_seconds" "$site_packages" \
  "$pip_cache" "$hf_cache" "$peak_build" "$checkpoint_bytes" <<'PY'
import json, sys

out, serving, label, install, site, pipc, hf, peak, ckpt = sys.argv[1:]
s = json.load(open(serving))
result = {
    "label": label,
    "python": s["python"],
    "install_seconds": float(install),
    "site_packages_bytes": int(site),
    "pip_cache_bytes": int(pipc),
    "hf_cache_bytes": int(hf),
    "peak_build_disk_bytes": int(peak),
    "checkpoint_bytes": int(ckpt),
    "startup_seconds": s["startup_seconds"],
    "rss_peak_kb": s["rss_peak_kb"],
    "generate_ms_median": s["generate_ms_median"],
    "greedy_output": s["greedy_output"],
    "torch_installed": s["torch_installed"],
}
with open(out, "w") as fh:
    json.dump(result, fh, indent=2)
    fh.write("\n")
print(json.dumps(result, indent=2))
PY
