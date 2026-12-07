#!/bin/bash
# Run all five settings on the test split on one Blanca GPU (blanca-clearlab2).
#
#   module load slurm/blanca
#   sbatch scripts/blanca_job.sh
#   # overrides:  sbatch --export=ALL,LIMIT=100,MODEL=Qwen/Qwen3-8B,BACKEND=hf scripts/blanca_job.sh
#
# Qwen3-14B (bf16) needs a >=40 GB GPU. On smaller / V100 cards use MODEL=Qwen/Qwen3-8B DTYPE=half.

#SBATCH --job-name=memact
#SBATCH --partition=blanca-clearlab2
#SBATCH --qos=blanca-clearlab2
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

# CURC removed the anaconda module after the Dec 2026 maintenance: fall back to the env's bin dir
CONDA_ENV=${CONDA_ENV:-/projects/$USER/software/anaconda/envs/memact}
if module load anaconda 2>/dev/null; then
  conda activate memact
else
  export PATH=$CONDA_ENV/bin:$PATH
fi

# HF_HOME comes from ~/.bashrc (/pl/active/<allocation>/hf_cache). Compute nodes may be offline:
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODEL=${MODEL:-Qwen/Qwen3-14B}
BACKEND=${BACKEND:-vllm}
DTYPE=${DTYPE:-auto}
LIMIT=${LIMIT:-0}
DATA=${DATA:-data/v0/test.jsonl}
OUT=${OUT:-results}
EXTRA_ARGS=${EXTRA_ARGS:-}
METHODS=${METHODS:-"llm_only req_prompt extract_only proposed oracle_constraints"}

echo "HF_HOME=$HF_HOME  MODEL=$MODEL  BACKEND=$BACKEND  LIMIT=$LIMIT"
nvidia-smi
for M in $METHODS; do
  echo "===== $M ====="
  python scripts/run.py --method "$M" --model "$MODEL" --backend "$BACKEND" --dtype "$DTYPE" \
         --data "$DATA" --limit "$LIMIT" --k 10 --repair_budget 2 --out "$OUT" $EXTRA_ARGS
done

python scripts/summarize.py "$OUT"
