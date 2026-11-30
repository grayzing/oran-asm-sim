"""Convert a VDN / GNN-VDN checkpoint from the old 5-command action model (no ASM, opportunistic
SM1..SM3, SM4) to the current 4-command one (ACTIVE, SM1, SM2, SM3).

    python tools/convert_checkpoint.py results/gnn_vdn/gnn_vdn/checkpoint            # -> ..._sm123
    python tools/convert_checkpoint.py OLD_CKPT NEW_CKPT
    python tools/convert_checkpoint.py results/vdn/checkpoint --in-place

Accepts a full Algorithm checkpoint (``algo.save_to_path``) or a single RLModule directory
(``.../learner_group/learner/rl_module/oru_policy``). The output loads with
``RLModule.from_checkpoint`` and ``Algorithm.from_checkpoint`` under the current code.

What changes
------------
* Action: ``MultiDiscrete([5] * H)`` -> ``MultiDiscrete([4] * H)``. The SM4 row of every Q-head is
  dropped. With dueling heads the value stream absorbs the change of the advantage mean, so the
  Q-values of commands 0..3 are exactly those of the old network.
* Observation: the ``cmd4`` one-hot column of every sector is dropped (only present with
  ``oru_state_features=True``):
    - GNN-VDN (:class:`ORanASMGraphEnv`): ``obs_layout.oru_dim`` 32 -> 29 (29 -> 26 without the
      utilisation feature); the matching input columns of the DeepSet ``rho`` layer are removed.
    - VDN (:class:`ORanASMMultiAgentEnv`, pooled): 25 -> 24 features per sector; the matching
      input columns of the first ``fc`` layer are removed.
  The cell-state one-hot keeps its 4 slots (on / deactivating / SM4 -> asleep / activating).
* The Adam moments of the changed parameters are sliced the same way, so training can resume.

Caveat: this fixes shapes, not semantics. Commands 1..3 used to mean "opportunistic SMk inside an
active cell" and now mean "hand all UEs off and sleep in SMk", so the converted network is a warm
start for further training, not a policy for the new action model.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import pickle
import shutil
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oran_asm_sim.graph_env import ObsLayout  # noqa: E402

OLD_L, NEW_L, DROP_CMD = 5, 4, 4          # old / new number of commands, dropped command (SM4)
OLD_EXTRAS, NEW_EXTRAS = 9, 8             # per-sector state + command one-hots (old / new)
POOLED_BASE = 16                          # pooled KPIs (12) + |set|, demand, throughput sums (3) + EE (1)
LAYOUT_FIELDS = {f.name for f in dataclasses.fields(ObsLayout)}


# --------------------------------------------------------------------------- spec
class Spec:
    """Which indices to drop, derived from the old module's constructor args."""

    def __init__(self, module_cls, obs_space, act_space, model_config):
        nvec = np.asarray(act_space.nvec)
        if not (isinstance(act_space, gym.spaces.MultiDiscrete) and nvec.ndim == 1 and np.all(nvec == OLD_L)):
            if isinstance(act_space, gym.spaces.MultiDiscrete) and np.all(nvec == NEW_L):
                raise SystemExit("checkpoint already uses the 4-command action space; nothing to do")
            raise SystemExit(f"unsupported action space {act_space}")
        self.H = int(nvec.size)
        self.old_obs_dim = int(obs_space.shape[0])
        self.graph = model_config.get("obs_layout") is not None
        H = self.H
        if self.graph:
            lay = ObsLayout.of(model_config["obs_layout"])
            self.old_layout = lay
            base = lay.oru_dim - OLD_EXTRAS * H
            if base not in (2, 2 + H) and lay.oru_dim not in (2, 2 + H):
                raise SystemExit(f"unexpected oru_dim {lay.oru_dim} for {H} sectors")
            if base in (2, 2 + H):          # state features present: drop cmd4 of each sector
                cmd0 = base + 4 * H
                self.oru_drop = np.array([cmd0 + OLD_L * s + DROP_CMD for s in range(H)])
            else:
                self.oru_drop = np.zeros(0, int)
            self.new_layout = dataclasses.replace(lay, oru_dim=lay.oru_dim - self.oru_drop.size)
            # flat observation: [own L | own_shared L? | nbr_idx M | nbr M * L], L = local block
            L = lay.local_dim
            loc = lay.max_ues * lay.ue_dim + lay.max_ues + self.oru_drop
            n_local = 1 + int(lay.has_shared_copy)
            starts = [i * L for i in range(n_local)]
            nbr0 = n_local * L + lay.max_neighbors
            starts += [nbr0 + m * L for m in range(lay.max_neighbors)]
            self.obs_drop = np.concatenate([s + loc for s in starts]).astype(int)
            if self.old_obs_dim != lay.obs_dim:
                raise SystemExit(f"obs space {self.old_obs_dim} does not match obs_layout {lay.obs_dim}")
        else:
            D = self.old_obs_dim // H
            if self.old_obs_dim % H or D not in (POOLED_BASE, POOLED_BASE + OLD_EXTRAS):
                raise SystemExit(f"unsupported pooled observation size {self.old_obs_dim} for {H} sectors")
            self.obs_drop = (np.array([D * s + POOLED_BASE + 4 + DROP_CMD for s in range(H)])
                             if D == POOLED_BASE + OLD_EXTRAS else np.zeros(0, int))
        self.new_obs_dim = self.old_obs_dim - self.obs_drop.size
        self.module_cls = module_cls

    # weights ---------------------------------------------------------------
    def first_layer_key(self, prefix):
        return f"{prefix}enc.rho.0.weight" if self.graph else f"{prefix}fc.0.weight"

    def first_layer_drop(self, enc_dim):
        return enc_dim + self.oru_drop if self.graph else self.obs_drop

    def heads_prefix(self, prefix):
        return f"{prefix}q." if self.graph else prefix


# --------------------------------------------------------------------------- helpers
def _np(x):
    """(numpy view of x, function converting a numpy array back to x's type)."""
    if hasattr(x, "detach"):                      # torch tensor
        import torch
        return x.detach().cpu().numpy(), lambda a: torch.as_tensor(a, dtype=x.dtype)
    return np.asarray(x), lambda a: a


def _drop_heads(a, H):
    """[H * 5, ...] -> [H * 4, ...] without the SM4 entry of each head."""
    a = a.reshape(H, OLD_L, *a.shape[1:])
    return np.delete(a, DROP_CMD, axis=1).reshape(H * NEW_L, *a.shape[2:])


def convert_weights(sd, spec: Spec, moments=False):
    """Convert a flat state dict (``net.*`` / ``_target_net.*`` keys) in place. With ``moments``
    (Adam exp_avg / exp_avg_sq) no dueling correction is applied. Returns the changed keys."""
    changed = []
    for prefix in ("net.", "_target_net."):
        if not any(k.startswith(prefix) for k in sd):
            continue
        k1 = spec.first_layer_key(prefix)
        if spec.obs_drop.size:
            w, back = _np(sd[k1])
            enc_dim = w.shape[0] if spec.graph else 0
            sd[k1] = back(np.delete(w, spec.first_layer_drop(enc_dim), axis=1))
            changed.append(k1)
        hp = spec.heads_prefix(prefix)
        aw, back_w = _np(sd[hp + "adv.weight"])
        ab, back_b = _np(sd[hp + "adv.bias"])
        if hp + "val.weight" in sd and not moments:
            # Q = V + A - mean(A): keep Q(0..3) by moving the change of mean(A) into V
            Aw, Ab = aw.reshape(spec.H, OLD_L, -1), ab.reshape(spec.H, OLD_L)
            keep = [a for a in range(OLD_L) if a != DROP_CMD]
            dw = Aw[:, keep].mean(1) - Aw.mean(1)
            db = Ab[:, keep].mean(1) - Ab.mean(1)
            vw, bvw = _np(sd[hp + "val.weight"])
            vb, bvb = _np(sd[hp + "val.bias"])
            sd[hp + "val.weight"] = bvw(vw + dw)
            sd[hp + "val.bias"] = bvb(vb + db)
            changed += [hp + "val.weight", hp + "val.bias"]
        sd[hp + "adv.weight"] = back_w(_drop_heads(aw, spec.H))
        sd[hp + "adv.bias"] = back_b(_drop_heads(ab, spec.H))
        changed += [hp + "adv.weight", hp + "adv.bias"]
    return changed


def convert_optimizer(opt_state, net_keys, spec: Spec):
    """Slice Adam moments; parameter i of the optimizer is the i-th ``net.*`` parameter."""
    st = opt_state["state"]
    if len(st) != len(net_keys):
        raise SystemExit(f"optimizer has {len(st)} parameters, module {len(net_keys)}; cannot map them")
    for name in ("exp_avg", "exp_avg_sq"):
        sd = {k: st[i][name] for i, k in enumerate(net_keys) if name in st[i]}
        convert_weights(sd, spec, moments=True)
        for i, k in enumerate(net_keys):
            if k in sd:
                st[i][name] = sd[k]


class SpecRewriter:
    """Rewrites spaces / obs_layout in arbitrary pickled objects (configs, module specs)."""

    def __init__(self, spec: Spec):
        self.spec, self.n, self.memo = spec, 0, {}

    def box(self, b):
        self.n += 1
        return gym.spaces.Box(np.delete(b.low, self.spec.obs_drop), np.delete(b.high, self.spec.obs_drop),
                              dtype=b.dtype)

    def __call__(self, x, depth=0):
        if id(x) in self.memo:
            return self.memo[id(x)]
        s = self.spec
        out = x
        if isinstance(x, gym.spaces.Box) and x.shape == (s.old_obs_dim,):
            out = self.box(x)
        elif isinstance(x, gym.spaces.MultiDiscrete) and np.all(np.asarray(x.nvec) == OLD_L) \
                and np.asarray(x.nvec).size == s.H:
            self.n += 1
            out = gym.spaces.MultiDiscrete([NEW_L] * s.H)
        elif isinstance(x, ObsLayout) and s.graph and x == s.old_layout:
            self.n += 1
            out = s.new_layout
        elif isinstance(x, dict):
            if s.graph and set(x) == LAYOUT_FIELDS and ObsLayout(**x) == s.old_layout:
                self.n += 1
                out = s.new_layout.to_dict()
            else:
                self.memo[id(x)] = x
                for k in list(x):
                    x[k] = self(x[k], depth + 1)
        elif isinstance(x, list):
            self.memo[id(x)] = x
            for i, v in enumerate(x):
                x[i] = self(v, depth + 1)
        elif isinstance(x, tuple) and not hasattr(x, "_fields"):
            out = tuple(self(v, depth + 1) for v in x)
        elif depth < 40 and hasattr(x, "__dict__") and not isinstance(x, type) \
                and type(x).__module__.split(".")[0] in ("ray", "oran_asm_sim"):
            self.memo[id(x)] = x
            for k, v in list(vars(x).items()):
                x.__dict__[k] = self(v, depth + 1)
        self.memo[id(x)] = out
        return out


# --------------------------------------------------------------------------- driver
def _load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def _dump(obj, p):
    with open(p, "wb") as f:
        pickle.dump(obj, f)


def find_module_dir(root):
    from oran_asm_sim.vdn.module import DRQNModule
    hits = []
    for d, _, files in os.walk(root):
        if "class_and_ctor_args.pkl" in files and "module_state.pkl" in files:
            ca = _load(os.path.join(d, "class_and_ctor_args.pkl"))
            if isinstance(ca.get("class"), type) and issubclass(ca["class"], DRQNModule):
                hits.append((d, ca))
    if not hits:
        raise SystemExit(f"no DRQN / GraphDRQN RLModule found under {root}")
    return hits


def convert(root):
    hits = find_module_dir(root)
    d0, ca0 = hits[0]
    kw = ca0["ctor_args_and_kwargs"][1]
    spec = Spec(ca0["class"], kw["observation_space"], kw["action_space"], kw["model_config"])
    print(f"{ca0['class'].__name__}: {spec.H} heads x {OLD_L} -> {NEW_L} commands, "
          f"obs {spec.old_obs_dim} -> {spec.new_obs_dim}"
          + (f", oru_dim {spec.old_layout.oru_dim} -> {spec.new_layout.oru_dim}" if spec.graph else ""))

    net_keys = None
    for d, _ in hits:
        p = os.path.join(d, "module_state.pkl")
        sd = _load(p)
        changed = convert_weights(sd, spec)
        _dump(sd, p)
        net_keys = [k for k in sd if k.startswith("net.")]
        print(f"  weights   {os.path.relpath(p, root)}: {len(changed)} tensors")

    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            if f == "class_and_ctor_args.pkl" or f == "algorithm_state.pkl":
                obj = _load(p)
                rw = SpecRewriter(spec)
                obj = rw(obj)
                if rw.n:
                    _dump(obj, p)
                    print(f"  specs     {os.path.relpath(p, root)}: {rw.n} replaced")
            elif f == "state.pkl":
                obj = _load(p)
                opt = obj.get("optimizer") if isinstance(obj, dict) else None
                if opt:
                    for name, o in opt.items():
                        convert_optimizer(o["state"], net_keys, spec)
                        print(f"  optimizer {os.path.relpath(p, root)}: {name}")
                    _dump(obj, p)
    return spec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="Algorithm checkpoint dir or RLModule dir (old 5-command format)")
    ap.add_argument("dst", nargs="?", help="output dir (default: <src>_sm123)")
    ap.add_argument("--in-place", action="store_true", help="overwrite src")
    a = ap.parse_args()
    src = os.path.abspath(a.src).rstrip("/")
    dst = src if a.in_place else os.path.abspath(a.dst or src + "_sm123")
    if not a.in_place and os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    work = dst + ".converting"                    # convert a copy; src is only replaced on success
    shutil.copytree(src, work)
    try:
        convert(work)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    if a.in_place:
        shutil.rmtree(src)
    os.rename(work, dst)
    print("written:", dst)
    print("note: commands 1..3 changed meaning (opportunistic SMk -> hand off + sleep in SMk); "
          "treat the converted network as a warm start.")


if __name__ == "__main__":
    main()
