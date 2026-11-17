#!/bin/bash
#SBATCH --job-name=dflash-baseline
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --nodelist=tron61
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --time=00:50:00
#SBATCH --output=dflash-baseline-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from remote project root}"
project_dir="$PWD"
install_dir=/scratch0/fpajak-vllm034-Ry21jsII
source_dir="$project_dir/research/dflash-baseline-20261117-v2"
output_dir="$project_dir/research/dflash-baseline-$SLURM_JOB_ID"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TMPDIR="$install_dir/tmp" XDG_CACHE_HOME="$install_dir/cache"
export TRITON_CACHE_DIR="$install_dir/triton" TORCHINDUCTOR_CACHE_DIR="$install_dir/inductor"
export PYTHONPATH="$source_dir"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_BATCH_INVARIANT=1
python_bin="$install_dir/venv/bin/python"
"$python_bin" - "$source_dir" <<'PY'
import hashlib, json, pathlib, sys
root=pathlib.Path(sys.argv[1])
for name, expected in json.loads((root/'source-manifest.json').read_text())['files'].items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Uploaded source changed: '+name)
PY
trap 'status=$?; if [ -d "$output_dir" ]; then printf "%s\n" "$status" > "$output_dir/exit-status.txt"; fi' EXIT
"$python_bin" -m unittest dflash_baseline.test_metrics
"$python_bin" -u -m dflash_baseline.run --project "$project_dir" \
  --preflight "$project_dir/research/full-corpus-preflight-8454304" --output "$output_dir" &
runner_pid=$!
while kill -0 "$runner_pid" 2>/dev/null; do
  nvidia-smi --query-gpu=timestamp,uuid,name,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm --format=csv,noheader >> "$project_dir/dflash-baseline-telemetry-$SLURM_JOB_ID.csv"
  sleep 10
done
wait "$runner_pid"
"$python_bin" -m pip freeze > "$output_dir/packages.txt"
cp "$project_dir/dflash-baseline-telemetry-$SLURM_JOB_ID.csv" "$output_dir/telemetry.csv"
