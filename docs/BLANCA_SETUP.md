# Running memact on Blanca (`blanca-clearlab2`)

Adapted from my earlier Qwen-v1 setup. The Blanca and Slurm commands are the same. What changes:

- **New conda env `memact`.** The old `qwen` env pins `transformers<4.38`, which cannot load Qwen3, so don't reuse it.
- **Model: `Qwen/Qwen3-14B`**, with `Qwen/Qwen3-8B` as a backup for smaller GPUs. Inference goes through **vLLM**, which is fast and batched. A plain-transformers backend is there as a fallback.
- No `trust_remote_code` and no `.chat()`: Qwen3 uses standard chat templates.

Flow: login node → CPU session (env, downloads) → GPU smoke test → batch job.

---

## Step 1 — Login node (quick config only)

```bash
ssh yizh5931@login.rc.colorado.edu
module load slurm/blanca                     # already in ~/.bashrc if you followed the old guide

# GPU types on our partition. Qwen3-14B needs a >=40 GB card (A100-40/80GB, A40, L40...)
sinfo -p blanca-clearlab2 --Format=NodeList,Gres,GresUsed
sacctmgr show assoc user=$USER format=user,account,qos%60     # should list blanca-clearlab2

echo $HF_HOME                                # should be /pl/active/<allocation>/hf_cache
# if empty:
#   export HF_HOME=/pl/active/<allocation>/hf_cache && mkdir -p $HF_HOME
#   echo 'export HF_HOME=/pl/active/<allocation>/hf_cache' >> ~/.bashrc

# get the code (git works on the login node)
cd /projects/$USER
git clone https://github.com/<github-user>/memact.git
```

## Step 2 — CPU-only interactive session: env + downloads

```bash
sinteractive --partition=blanca-clearlab2 --qos=blanca-clearlab2 \
  --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00
# fallback if the group nodes are busy:
# sinteractive --qos=preemptable --ntasks=1 --cpus-per-task=4 --mem=32G --time=04:00:00
```

### 2a. Environment

```bash
module load anaconda          # if this module is gone (it disappeared after the Dec 2026 maintenance), use the env path directly:
                              #   export PATH=/projects/$USER/software/anaconda/envs/memact/bin:$PATH
conda create -n memact python=3.11 -y
conda activate memact

cd /projects/$USER/memact
pip install -r requirements.txt
python -c "import vllm, torch, transformers; print(vllm.__version__, torch.version.cuda, transformers.__version__)"
# expected: 0.10.1.1  12.6  4.5x
```

**Driver check.** Run `cat /proc/driver/nvidia/version`. The `clearlab2` node has driver 550 (CUDA <= 12.4 natively, 12.x via minor-version compatibility). The latest vLLM ships CUDA 13 wheels that need driver >= 580, hence the pin `vllm==0.10.1.1`. Keep `transformers<5`; vLLM 0.10 is not compatible with transformers 5.

### 2b. Download everything the GPU job will need

Compute nodes may have no internet, and the job runs with `HF_HUB_OFFLINE=1`. Anything not cached here fails later with *"is not a local folder and is not a valid model identifier"*.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-14B")                            # ~30 GB, main model
snapshot_download("Qwen/Qwen3-8B")                             # ~16 GB, backup for smaller GPUs
snapshot_download("sentence-transformers/all-MiniLM-L6-v2")    # retriever (small, but required!)
PY
du -sh $HF_HOME
```

### 2c. CPU check of the pipeline (no model, ~1 second)

```bash
python dataset/generate.py --n 800 --seed 0 --out /tmp/regen && diff -q /tmp/regen/test.jsonl data/v0/test.jsonl && echo "dataset reproducible"
python eval/evaluate.py --data data/v0/test.jsonl --baselines | grep -E '^[a-z]|task_success_rate"'
python scripts/run.py --method proposed --backend mock --k 0 --limit 20 --out /tmp/mock | tail -3
exit
```

## Step 3 — GPU interactive session: smoke test (20 cases)

```bash
sinteractive --partition=blanca-clearlab2 --qos=blanca-clearlab2 \
  --gres=gpu:1 --ntasks=1 --cpus-per-task=4 --mem=48G --time=02:00:00

module load anaconda && conda activate memact     # or: export PATH=/projects/$USER/software/anaconda/envs/memact/bin:$PATH
cd /projects/$USER/memact
export HF_HUB_OFFLINE=1
nvidia-smi                                          # note the GPU model + memory

python scripts/run.py --method llm_only --limit 20 --out results/smoke
python scripts/run.py --method proposed --limit 20 --out results/smoke
```

Which GPU did you get?

| GPU | command flags |
|---|---|
| >= 40 GB, bf16 (A100, A40, L40, H100) | default (`Qwen/Qwen3-14B`) |
| 32 GB V100 | `--model Qwen/Qwen3-8B --dtype half` |
| 24 GB (A10, 3090/4090) | `--model Qwen/Qwen3-8B` |
| 16 GB (T4, P100) | too small; ask for another node |

If both smoke tests print a metrics JSON, everything works. Look at one raw model output to check that the JSON format is being followed:

```bash
head -c 1500 results/smoke/llm_only_Qwen3-14B_k10.log.jsonl
```

## Step 4 — Full run as a batch job

```bash
exit                                   # leave the interactive node
cd /projects/$USER/memact
sbatch scripts/blanca_job.sh           # partition/qos already set to blanca-clearlab2
# 8B on a smaller GPU:  sbatch --export=ALL,MODEL=Qwen/Qwen3-8B,DTYPE=half scripts/blanca_job.sh
squeue -u $USER
tail -f logs/memact-<jobid>.out
```

When it finishes: `results/summary.md` holds all 5 settings, with breakdowns by bucket and by number of constraints. For the Know test:

```bash
python eval/know_metrics.py --data data/v0/test.jsonl --log results/proposed_Qwen3-14B_k10_B2.log.jsonl
```

---

## Troubleshooting

**vLLM fails on the GPU node** (CUDA / driver errors, `no kernel image`): use the transformers backend. It is slower, so run fewer cases:
```bash
pip install accelerate
python scripts/run.py --method llm_only --backend hf --limit 20
sbatch --export=ALL,BACKEND=hf,LIMIT=200 scripts/blanca_job.sh
```
If torch itself doesn't see the GPU (`python -c "import torch; print(torch.cuda.is_available())"` prints False), check the driver with `nvidia-smi`. Then reinstall a torch build that matches it, as in the old guide: `pip install torch --index-url https://download.pytorch.org/whl/cu118`.

**`CUDA out of memory`**: switch to `--model Qwen/Qwen3-8B`, or lower the context with `--max_model_len 6144` (prompts are ~1.5k tokens, so that's safe).

**`is not a local folder and is not a valid model identifier`**: the model isn't in `$HF_HOME`. Redo Step 2b, and check that `echo $HF_HOME` is the same on the GPU node.

**`Repository Not Found ... Invalid username or password`**: a stale HF token is being sent (these repos are public):
```bash
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_TOKEN
huggingface-cli logout 2>/dev/null || true
rm -f "$HF_HOME/token" ~/.cache/huggingface/token
```

**Job pends forever**: `squeue -u $USER -o "%.18i %.9P %.30j %.8T %.10M %.9l %.6D %R"`. A reason of `Resources`/`Priority` means the queue is busy. You can try `--qos=preemptable --partition=blanca`; the job may be requeued, and preemptable jobs are capped at 24 h.

**Modules gone after reconnecting**: `module load slurm/blanca anaconda && conda activate memact`.

**`module load anaconda` fails (unknown module)**: CURC removed it after maintenance. `scripts/blanca_job.sh` falls back to `$CONDA_ENV/bin` automatically (default `/projects/$USER/software/anaconda/envs/memact`); interactively, `export PATH=<env>/bin:$PATH`.

**Model files look tiny (`du` shows a few MB)**: the HF cache stores weights as blobs behind symlinks. Check the real sizes with `ls -lL $HF_HOME/hub/models--Qwen--Qwen3-14B/snapshots/*/`.

**Extra arguments for `run.py` in a batch job**: pass `EXTRA_ARGS`, for example `sbatch --export=ALL,OUT=results/v3_oracleR,METHODS=proposed,EXTRA_ARGS=--oracle_retrieval scripts/blanca_job.sh`.
