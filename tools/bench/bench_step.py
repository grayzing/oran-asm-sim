#!/usr/bin/env python
"""Benchmark ORANSystemSimulator.step() and ORanASMEnv.step() on a fixed preset and seed.

Prints the preset, seed, library versions, CPU, steps/s, ms/step (median of repeats) and the
per-stage breakdown from the simulator's stage clock (``sim.stage_times``), so later runs can be
compared line by line. Run from the repo root:

    python tools/bench/bench_step.py --preset fast --steps 60 --repeats 5
    python tools/bench/bench_step.py --preset dtla_19site --steps 20 --repeats 5 --json out.json

Use ``OPENBLAS_NUM_THREADS=1`` (or OMP_NUM_THREADS=1) for comparable single-core numbers; the
per-step arrays are far too small for multithreaded BLAS to help.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

# ORAN_ASM_ROOT=<dir containing oran_asm_sim/> benchmarks another copy (e.g. a `git archive` of main)
sys.path.insert(0, os.environ.get("ORAN_ASM_ROOT")
                or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import oran_asm_sim  # noqa: E402
from oran_asm_sim.config import preset  # noqa: E402
from oran_asm_sim.simulator import ORANSystemSimulator  # noqa: E402

STAGES = ("actions", "mobility", "large_scale", "association", "traffic", "interference",
          "fading_link", "scheduling", "energy_qos", "kpis")


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def header(args) -> dict:
    info = dict(preset=args.preset, seed=args.seed, slicing=args.slicing, policy=args.policy,
                python=platform.python_version(), numpy=np.__version__, cpu=cpu_name(),
                n_cpu=os.cpu_count(), package=os.path.dirname(oran_asm_sim.__file__),
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "default")))
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    return info


def make_cfg(args):
    over = {}
    if args.slicing:
        over["slicing"] = {"enabled": True}
    return preset(args.preset, **over)


def actions_for(sim, n, seed, policy):
    rng = np.random.default_rng(seed + 12345)
    if policy == "on":
        return [np.zeros(sim.S, int) for _ in range(n)]
    if policy == "sticky":   # RL-like: each sector changes its command with prob. 0.1 per step
        a = np.zeros(sim.S, int)
        out = []
        for _ in range(n):
            ch = rng.random(sim.S) < 0.1
            a = np.where(ch, rng.integers(0, 4, sim.S), a)
            out.append(a.copy())
        return out
    return [rng.integers(0, 4, sim.S) for _ in range(n)]


def bench_sim(args, info):
    t0 = time.perf_counter()
    sim = ORANSystemSimulator(make_cfg(args), seed=args.seed)
    t_init = time.perf_counter() - t0
    info.update(S=sim.S, U=sim.U, B=sim.B, n_mini=sim.cfg.env.n_mini, init_s=t_init)
    acts = actions_for(sim, args.steps, args.seed, args.policy)
    for a in acts[: args.warmup]:
        sim.step(a)
    per_rep, stage_rep = [], []
    for _ in range(args.repeats):
        sim.reset(args.seed)
        sim.stage_times = {}
        t = time.perf_counter()
        for a in acts:
            sim.step(a)
        per_rep.append((time.perf_counter() - t) / len(acts))
        stage_rep.append({k: v / len(acts) for k, v in sim.stage_times.items()})
        sim.stage_times = None
    ms = 1e3 * float(np.median(per_rep))
    stages = {k: 1e3 * float(np.median([r.get(k, 0.0) for r in stage_rep])) for k in STAGES}
    return dict(ms_per_step=ms, steps_per_s=1e3 / ms, ms_min=1e3 * min(per_rep), ms_max=1e3 * max(per_rep),
                stages_ms=stages)


def bench_env(args):
    from oran_asm_sim.env import ORanASMEnv
    over = {"env": {"seed": args.seed}}
    if args.slicing:
        over["slicing"] = {"enabled": True}
    env = ORanASMEnv(preset(args.preset, **over))
    env.action_space.seed(args.seed + 999)
    acts = [env.action_space.sample() for _ in range(args.steps)]
    per_rep = []
    for _ in range(args.repeats):
        env.reset(seed=args.seed)
        t = time.perf_counter()
        for a in acts:
            env.step(a)
        per_rep.append((time.perf_counter() - t) / len(acts))
    ms = 1e3 * float(np.median(per_rep))
    return dict(ms_per_step=ms, steps_per_s=1e3 / ms)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40, help="timed steps per repeat")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5, help="untimed steps before the first repeat")
    ap.add_argument("--policy", choices=("random", "sticky", "on"), default="random")
    ap.add_argument("--slicing", action="store_true", help="enable RAN slicing (URLLC/mMTC paths)")
    ap.add_argument("--no-env", action="store_true", help="skip the ORanASMEnv (obs + reward) benchmark")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args()

    info = header(args)
    res = dict(info=info, sim=bench_sim(args, info))
    if not args.no_env:
        res["env"] = bench_env(args)

    print("# " + "  ".join(f"{k}={v}" for k, v in info.items() if k not in ("init_s",)))
    print(f"# init+warmup {info['init_s']:.2f} s, {args.repeats} repeats x {args.steps} steps (median)")
    s = res["sim"]
    print(f"sim.step : {s['ms_per_step']:8.2f} ms/step  {s['steps_per_s']:7.2f} steps/s  "
          f"(min {s['ms_min']:.2f}, max {s['ms_max']:.2f})")
    if "env" in res:
        e = res["env"]
        print(f"env.step : {e['ms_per_step']:8.2f} ms/step  {e['steps_per_s']:7.2f} steps/s  (incl. obs/reward)")
    tot = sum(s["stages_ms"].values())
    print("stage            ms/step   share")
    for k, v in sorted(s["stages_ms"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<14s} {v:7.3f}  {100 * v / max(tot, 1e-12):5.1f} %")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
