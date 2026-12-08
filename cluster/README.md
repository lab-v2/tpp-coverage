# Cluster pipeline: the WIKI300M stratum

The paper's main experiments train models of 5M to 77M parameters. This pipeline trained a larger
Wikipedia stratum on the same protocol, to measure whether the gap between non-collinear (NC) and
collinear (CO) designs holds as model size grows. Training sizes run from 22.8M to 203.4M
parameters and holdout-only sizes from 229.5M to 380.6M.

| Folder | Contents |
|---|---|
| [`queue/`](queue/README.md) | a SLURM task queue in which each node is one training slot |
| [`wiki300m/`](wiki300m/README.md) | the stratum's task generator and the 468 cells that were trained |
| [`audit/`](audit/README.md) | interim CO-versus-NC re-analyses of the stratum's runs |

## Running a sweep

From the repository root. Every script takes its locations and cluster settings from environment
variables or the `sbatch` command line.

```bash
export QUEUE_DIR=/path/to/run DATA_DIR=/path/to/corpora VENV=/path/to/venv
uv run python cluster/wiki300m/generate_tasks.py "$QUEUE_DIR"     # the first 100 cells
mkdir -p slurm_logs
sbatch --partition=<partition> --account=<account> cluster/queue/run_queue.sbatch
JOBID=<job id> SBATCH_ARGS="--partition=<partition> --account=<account>" \
    setsid nohup bash cluster/queue/watchdog.sh >> "$QUEUE_DIR/logs/watchdog.log" 2>&1 < /dev/null &
python cluster/queue/monitor.py --watch 60
```

A resubmitted job resumes where the last one stopped: the queue's state is its `done/`, `claims/`
and `failed/` directories.

## Protocol

- Wikipedia only, the pre-tokenized corpus chunked at 256 tokens.
- 1 epoch, learning rate 3e-4, weight decay 0.1, cosine schedule with 3% warmup, 96 sequences of
  256 tokens per GPU.
- One model per node of 4 GPUs. Another GPU count trains a different model
  ([Known behaviours](../docs/KNOWN_BEHAVIOURS.md#gpu-count-and-the-learning-rate-schedule));
  on GPUs with less memory, `--grad-accum-steps` keeps the per-step batch.
- Training cells use `--skip-val` and holdout cells `--use-train-as-val`, as in the paper's
  generator (`src/tpp_analysis/generate_jobs/generate_jobs.py`), which this stratum leaves
  unchanged.
- For sizes the paper did not train, `--model-size` takes the legacy parameter count
  ([Known behaviours](../docs/KNOWN_BEHAVIOURS.md#model-sizes)).
