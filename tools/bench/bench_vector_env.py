#!/usr/bin/env python
"""Parallel scaling of ORanASMEnv stepping: N independent envs, aggregate env-steps/s.

Modes
  serial  N envs stepped one after another in this process (gymnasium SyncVectorEnv)
  thread  N envs stepped concurrently by a thread pool (GIL build: expect ~no scaling, the
          per-step work is thousands of small numpy calls that hold the GIL)
  async   N envs in N worker processes (gymnasium AsyncVectorEnv, shared-memory observations);
          this is what RLlib's num_env_runners x num_envs_per_env_runner does with processes

    OPENBLAS_NUM_THREADS=1 python tools/bench/bench_vector_env.py --preset fast --workers 1 2 4 6 --mode async

Set OPENBLAS_NUM_THREADS=1 (inherited by the workers): with N processes, multithreaded BLAS only
oversubscribes the cores.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.environ.get("ORAN_ASM_ROOT")
                or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from bench_step import cpu_name  # noqa: E402


def make_env(preset_name, seed):
    import warnings
    warnings.filterwarnings("ignore")
    from oran_asm_sim.config import preset
    from oran_asm_sim.env import ORanASMEnv
    return ORanASMEnv(preset(preset_name, env={"seed": seed}))


def run_vector(mode, n, args):
    import gymnasium as gym
    fns = [functools.partial(make_env, args.preset, args.seed + i) for i in range(n)]
    if mode == "async":
        venv = gym.vector.AsyncVectorEnv(fns, shared_memory=True, context="fork")
    else:
        venv = gym.vector.SyncVectorEnv(fns)
    venv.reset(seed=[args.seed + i for i in range(n)])
    venv.action_space.seed(args.seed)
    acts = [venv.action_space.sample() for _ in range(args.warmup + args.steps)]
    for a in acts[: args.warmup]:
        venv.step(a)
    t = time.perf_counter()
    for a in acts[args.warmup:]:
        venv.step(a)
    dt = time.perf_counter() - t
    venv.close()
    return n * args.steps / dt


def run_threads(n, args):
    envs = [make_env(args.preset, args.seed + i) for i in range(n)]
    for i, e in enumerate(envs):
        e.reset(seed=args.seed + i)
        e.action_space.seed(args.seed + i)
    acts = [[e.action_space.sample() for _ in range(args.warmup + args.steps)] for e in envs]

    def roll(i, lo, hi):
        e = envs[i]
        for a in acts[i][lo:hi]:
            e.step(a)

    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda i: roll(i, 0, args.warmup), range(n)))
        t = time.perf_counter()
        list(ex.map(lambda i: roll(i, args.warmup, args.warmup + args.steps), range(n)))
        dt = time.perf_counter() - t
    return n * args.steps / dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6])
    ap.add_argument("--mode", choices=("serial", "thread", "async"), nargs="+", default=["serial", "async"])
    args = ap.parse_args()
    print(f"# preset={args.preset} seed={args.seed} cpu={cpu_name()} n_cpu={os.cpu_count()} "
          f"numpy={np.__version__} blas_threads={os.environ.get('OPENBLAS_NUM_THREADS', 'default')}")
    print("mode    workers  env-steps/s  speedup-vs-1  efficiency")
    for mode in args.mode:
        base = None
        for n in args.workers:
            sps = run_threads(n, args) if mode == "thread" else run_vector(mode, n, args)
            base = base or sps / n
            print(f"{mode:7s} {n:7d}  {sps:11.1f}  {sps / base:12.2f}  {sps / base / n:9.2f}")


if __name__ == "__main__":
    main()
