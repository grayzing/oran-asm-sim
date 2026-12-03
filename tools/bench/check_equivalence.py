#!/usr/bin/env python
"""Bit-exact regression check of ORANSystemSimulator.step() outputs.

Record a reference on the code you trust, then compare after an optimisation:

    python tools/bench/check_equivalence.py record ref.pkl
    python tools/bench/check_equivalence.py compare ref.pkl

Every case runs a fixed preset / seed / action sequence and stores every value of every
``step()`` output dict plus the simulator state (backlog, serving cell, PF averages, sleep
state, RNG state). ``compare`` reports the first step and key where anything differs
(``np.array_equal`` with NaN == NaN, i.e. bit-for-bit for floats).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from oran_asm_sim.config import preset  # noqa: E402
from oran_asm_sim.simulator import ORANSystemSimulator  # noqa: E402

# name -> (preset, overrides, seed, n_steps)
CASES = {
    "fast": ("fast", {}, 0, 40),
    "fast_seed7": ("fast", {}, 7, 40),
    "fast_slicing": ("fast", {"slicing": {"enabled": True}}, 3, 40),
    "fast_ifad": ("fast", {"radio": {"interference_fading": True}}, 1, 20),
    "fast_stoch_los": ("fast", {"radio": {"los_model": "stochastic"}, "env": {"ls_updates_per_step": 5}}, 2, 20),
    "nohetnet": ("fast", {"hetnet": {"enabled": False}}, 4, 20),
    "dtla_19site": ("dtla_19site", {}, 0, 15),
}


def run_case(name, extra_cases=None):
    pre, over, seed, n = (extra_cases or CASES)[name]
    sim = ORANSystemSimulator(preset(pre, **over), seed=seed)
    rng = np.random.default_rng(seed + 12345)
    out = []
    for i in range(n):
        # mix of all-on steps and random sleep commands (exercises hand-offs and wake-ups)
        a = np.zeros(sim.S, int) if i % 4 == 0 else rng.integers(0, 4, sim.S)
        m = sim.step(a)
        rec = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in m.items()}
        rec["_backlog"] = sim.backlog.copy()
        rec["_serving"] = sim.serving.copy()
        rec["_pf_avg"] = sim.pf_avg.copy()
        rec["_state"] = sim.state.copy()
        rec["_wb_sinr"] = sim.wb_sinr_db.copy()
        rec["_rng"] = repr(sim.rng.bit_generator.state)
        out.append(rec)
    return out


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc":
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("record", "compare"))
    ap.add_argument("path")
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    args = ap.parse_args()
    if args.mode == "record":
        ref = {c: run_case(c) for c in args.cases}
        with open(args.path, "wb") as f:
            pickle.dump(ref, f)
        print(f"recorded {len(ref)} cases -> {args.path}")
        return
    with open(args.path, "rb") as f:
        ref = pickle.load(f)
    ok_all = True
    for c in args.cases:
        if c not in ref:
            print(f"{c:16s} SKIP (not in reference)")
            continue
        new = run_case(c)
        bad = None
        for i, (r, n) in enumerate(zip(ref[c], new)):
            for k in r:
                if k not in n or not same(r[k], n[k]):
                    bad = (i, k)
                    break
            if bad:
                break
        if bad:
            ok_all = False
            i, k = bad
            print(f"{c:16s} DIFFERS at step {i}, key {k!r}")
        else:
            print(f"{c:16s} bit-exact over {len(ref[c])} steps")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
