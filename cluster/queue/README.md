# Task queue

A file-based queue of training runs on SLURM. Each `.task` file in `$QUEUE_DIR/tasks/` is one run.
A slot claims a task by creating `claims/<task>/` and marks it `done/` or `failed/`.

| File | Role |
|---|---|
| `env.sh` | the locations every script sources (`QUEUE_DIR`, `WORK_DIR`, `DATA_DIR`, `VENV`, `SHARED_DIR`) |
| `run_queue.sbatch` | the job: releases dead claims, then runs one `slot_worker.sh` per node |
| `slot_worker.sh` | claims tasks, trains each with `torchrun`, checks that the metrics landed |
| `watchdog.sh` | retries failed cells (capped), resubmits a job that died, reports stalls |
| `health_check.sh` | a one-shot snapshot with ALERT lines |
| `monitor.py` | queue counts, live heartbeats and loss checks |
| `bench_one_run.sbatch` | one real run at protocol settings, to check a cluster before a sweep |
